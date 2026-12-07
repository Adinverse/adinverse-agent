import hashlib
import io as _io
import json
import os
import tempfile
import unittest
import zipfile
from argparse import Namespace
from pathlib import Path
from unittest import mock

from adinverse_agent import capabilities, paths, server, setup, tiers

SMI = "NVIDIA RTX 4080, 16376, 15000\n"


def make_zip(name="llama-server"):
    b = _io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("build/bin/" + name, "#!/bin/sh\n")
    return b.getvalue()


class FakeIo(setup.Io):
    def __init__(self, smi=SMI, version="Linux version 6 generic", cwd="/home/u/repo", payload=b"model-bytes",
                 asset="llama-b1-bin-ubuntu-cuda-12.4-x64.zip"):
        self.said, self.fetched, self.smoked, self.payload = [], [], 0, payload
        self.smi_out, self._version, self._cwd = smi, version, cwd
        self.zip, self.asset = make_zip(), asset

    def smi(self, args):
        if self.smi_out is None:
            raise OSError("nvidia-smi not found")
        return self.smi_out

    def http_json(self, url):
        return {"tag_name": "b1", "assets": [
            {"name": "llama-b1-bin-ubuntu-x64.zip", "browser_download_url": "http://x/cpu.zip"},
            {"name": self.asset, "browser_download_url": "http://x/cuda.zip"}]}

    def fetch(self, url, offset):
        self.fetched.append(url)
        data = self.zip if url.endswith(".zip") else self.payload
        return 0, iter([data[:5], data[5:]])

    def smoke(self):
        self.smoked += 1
        return "ready"

    def say(self, m):
        self.said.append(m)

    def proc_version(self):
        return self._version

    def cwd(self):
        return Path(self._cwd)


def pinned(model_sha="", size=0, repo="org/repo"):
    t = tiers.load()
    m = t["t16"].model._replace(hf_repo=repo, sha256=model_sha, size_bytes=size)
    return {**t, "t16": t["t16"]._replace(model=m)}


class SetupBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = mock.patch.dict(os.environ, {"ADIN_HOME": self.tmp.name, "ADIN_TIER": "",
                                                "ADIN_MODEL": "", "ADIN_LLAMA_SERVER": "",
                                                "ADIN_CTX": "", "ADIN_PROFILE": "",
                                                "ADIN_SERVER_ARGS": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.home = Path(self.tmp.name)
        legacy = mock.patch.object(setup, "LEGACY_MODELS", self.home / "legacy-models")
        legacy.start()
        self.addCleanup(legacy.stop)


class TestSetup(SetupBase):
    def test_no_gpu_exits_4(self):
        r = setup.run(io=FakeIo(smi=None))
        self.assertEqual(r.code, 4)
        self.assertIn("no NVIDIA GPU", r.message)

    def test_below_smallest_tier(self):
        r = setup.run(io=FakeIo(smi="Tiny, 4096, 4000\n"))
        self.assertEqual(r.code, 4)

    def test_wsl_mnt_warning(self):
        io = FakeIo(version="Linux version 5 microsoft-standard-WSL2", cwd="/mnt/c/repo")
        setup.run(dry_run=True, io=io)
        self.assertTrue(any("/mnt/" in m and "warning" in m for m in io.said))
        io = FakeIo(version="Linux version 5 microsoft-standard-WSL2", cwd="/home/u/repo")
        setup.run(dry_run=True, io=io)
        self.assertFalse(any("warning" in m for m in io.said))
        io = FakeIo(cwd="/mnt/c/repo")
        setup.run(dry_run=True, io=io)
        self.assertFalse(any("warning" in m for m in io.said))

    def test_dry_run_touches_nothing(self):
        io = FakeIo()
        r = setup.run(dry_run=True, io=io)
        self.assertEqual(r.code, 0)
        self.assertEqual(io.fetched, [])
        self.assertEqual(io.smoked, 0)
        self.assertEqual(list(self.home.iterdir()), [])

    def test_unpinned_tier_message(self):
        r = setup.run("t12", io=FakeIo())
        self.assertEqual(r.code, 4)
        self.assertEqual(r.message, "no model pinned for tier t12 yet; set ADIN_MODEL to a GGUF path "
                                    "or wait for the pinned model")

    def test_picks_tier_from_vram(self):
        r = setup.run(dry_run=True, io=FakeIo(smi="G, 12288, 12000\n"))
        self.assertEqual(r.code, 4)
        self.assertIn("tier t12", r.message)

    def test_full_run_writes_setup_json_and_server_reads_it(self):
        data = b"model-bytes"
        sha = hashlib.sha256(data).hexdigest()
        io = FakeIo(payload=data)
        with mock.patch.object(tiers, "load", return_value=pinned(sha, len(data))):
            r = setup.run(io=io)
        self.assertEqual(r.code, 0, r.message)
        self.assertEqual(io.smoked, 1)
        info = json.loads((self.home / "setup.json").read_text())
        self.assertEqual(info["tier"], "t16")
        self.assertEqual(info["ctx"], 49152)
        self.assertEqual(Path(info["model"]).read_bytes(), data)
        self.assertTrue(os.access(info["llama_server"], os.X_OK))
        self.assertFalse(list((self.home / "models").rglob("*.part")))
        self.assertTrue(any("cuda" in u for u in io.fetched))
        self.assertFalse(any("cpu" in u for u in io.fetched))
        # server defaults follow setup.json
        cmd = server.build_cmd()
        self.assertEqual(cmd[0], info["llama_server"])
        self.assertEqual(cmd[cmd.index("-m") + 1], info["model"])
        self.assertEqual(cmd[cmd.index("-c") + 1], "49152")
        self.assertEqual(tiers.active_tier(), "t16")

    def test_env_beats_setup_json(self):
        (self.home / "setup.json").write_text(json.dumps(
            {"tier": "t12", "ctx": 32768, "model": "/m/a.gguf", "llama_server": "/l/ls", "server_flags": ["-np", "1"]}))
        cmd = server.build_cmd()
        self.assertEqual(cmd[cmd.index("-m") + 1], "/m/a.gguf")
        self.assertEqual(cmd[cmd.index("-c") + 1], "32768")
        with mock.patch.dict(os.environ, {"ADIN_MODEL": "/m/b.gguf", "ADIN_CTX": "20000",
                                          "ADIN_LLAMA_SERVER": "/l/other", "ADIN_TIER": "t8"}):
            cmd = server.build_cmd()
            self.assertEqual(cmd[0], "/l/other")
            self.assertEqual(cmd[cmd.index("-m") + 1], "/m/b.gguf")
            self.assertEqual(cmd[cmd.index("-c") + 1], "20000")
            self.assertEqual(tiers.active_tier(), "t8")

    def test_env_llama_server_and_model_skip_downloads(self):
        llama = self.home / "ls"
        llama.write_text("#!/bin/sh\n")
        llama.chmod(0o755)
        model = self.home / "m.gguf"
        model.write_bytes(b"x")
        io = FakeIo()
        with mock.patch.dict(os.environ, {"ADIN_LLAMA_SERVER": str(llama), "ADIN_MODEL": str(model)}):
            r = setup.run("t12", io=io)
        self.assertEqual(r.code, 0, r.message)
        self.assertEqual(io.fetched, [])
        self.assertEqual(json.loads((self.home / "setup.json").read_text())["model"], str(model))

    def test_no_cuda_asset(self):
        io = FakeIo(asset="llama-b1-bin-ubuntu-vulkan-x64.zip")
        with mock.patch.object(tiers, "load", return_value=pinned()):
            r = setup.run(io=io)
        self.assertEqual(r.code, 2)
        self.assertIn("CUDA", r.message)


class TestModelChoice(SetupBase):
    def test_pinned_default_is_qwen38_and_alternative_selectable(self):
        t = tiers.load()["t16"]
        self.assertEqual((t.model.name, t.model.size_bytes, t.model.file),
                         ("qwen3.8-27b", 13146393504, "Qwen3.8-27B-UD-Q3_K_XL.gguf"))
        self.assertEqual(t.model.hf_repo, "unsloth/Qwen3.8-27B-GGUF")
        self.assertEqual(tiers.pick_model(t, "qwen3.6-27b").file, "Qwen3.6-27B-Q3_K_M.gguf")
        self.assertIsNone(tiers.pick_model(t, "nope"))
        self.assertEqual(setup.run("t16", True, FakeIo(), "nope").code, 4)

    def test_alternative_uses_file_on_disk(self):
        f = self.home / "legacy-models/qwen3.6-27b/Qwen3.6-27B-Q3_K_M.gguf"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
        r = setup.run("t16", False, FakeIo(), "qwen3.6-27b")
        self.assertEqual(r.code, 0, r.message)
        self.assertEqual(r.info["model"], str(f))


class TestDownload(SetupBase):
    def test_sha256_mismatch_fails_and_removes_temp(self):
        io = FakeIo(payload=b"model-bytes")
        dest = self.home / "models/x/m.gguf"
        with self.assertRaises(setup.SetupError) as cm:
            setup._download(io, "http://x/m.gguf", dest, 0, "0" * 64)
        self.assertIn("sha256 mismatch", str(cm.exception))
        self.assertFalse(dest.exists())
        self.assertFalse(dest.with_name("m.gguf.part").exists())

    def test_size_mismatch_fails(self):
        with self.assertRaises(setup.SetupError):
            setup._download(FakeIo(payload=b"abc"), "http://x/m.gguf", self.home / "m.gguf", 999, "")
        self.assertFalse((self.home / "m.gguf").exists())

    def test_resume_appends_to_partial(self):
        dest = self.home / "m.gguf"
        dest.with_name("m.gguf.part").write_bytes(b"model")
        calls = []

        class R(FakeIo):
            def fetch(s, url, offset):
                calls.append(offset)
                return offset, iter([b"-bytes"])
        setup._download(R(), "http://x/m.gguf", dest, 11, hashlib.sha256(b"model-bytes").hexdigest())
        self.assertEqual(calls, [5])
        self.assertEqual(dest.read_bytes(), b"model-bytes")


class TestCapabilitiesTier(SetupBase):
    def test_shows_tier_roles(self):
        (self.home / "setup.json").write_text(json.dumps({"tier": "t8"}))
        info = capabilities.tier_info()
        self.assertEqual(info["name"], "t8")
        self.assertEqual(info["roles_on"], ["unit-test", "code"])
        self.assertEqual(info["roles_off"], ["convention-review", "code-review", "flow-review"])
        d = {"can": [], "cannot": [], "limits": capabilities.limits(), "track_record": {},
             "status": {"server": "down", "gpu_lock_held": False, "queued": 0, "autostart": True}, "repo": None,
             "tier": info}
        text = capabilities.render_text(d)
        self.assertIn("tier: t8; roles on: unit-test, code; off: convention-review, code-review, flow-review", text)
        self.assertEqual(json.loads(capabilities.render_json(d))["tier"]["name"], "t8")
        self.assertIn("no ticket bench yet", text)

    def test_bench_green_rates_shown(self):
        f = self.home / "results-t16.json"
        f.write_text(json.dumps({"tier": "t16", "roles": {"code": {"set": "s", "n": 5, "green": 4, "green_rate": 0.8,
                                                                   "median_minutes": 2.5, "flagged": False}}}))
        self.assertEqual(capabilities.bench_roles("t16", self.home)["code"]["green"], 4)
        self.assertIsNone(capabilities.bench_roles("t8", self.home))
        d = {"can": [], "cannot": [], "limits": capabilities.limits(), "track_record": {},
             "status": {"server": "down", "gpu_lock_held": False, "queued": 0, "autostart": True}, "repo": None,
             "tier": {"name": "t16", "roles_on": ["code"], "roles_off": [],
                      "bench": capabilities.bench_roles("t16", self.home)}}
        self.assertIn("ticket bench code: 4/5 green (80%), ~2.5 min", capabilities.render_text(d))


class TestCli(SetupBase):
    def test_main_exit_code_and_json(self):
        out = _io.StringIO()
        with mock.patch("sys.stdout", out):
            code = setup.main(Namespace(tier="", dry_run=True, json=True), FakeIo(smi=None))
        self.assertEqual(code, 4)
        self.assertFalse(json.loads(out.getvalue())["ok"])

    def test_parser_accepts_setup(self):
        from adinverse_agent import cli
        a = cli.build_parser().parse_args(["setup", "--tier", "t8", "--dry-run", "--json"])
        self.assertEqual((a.cmd, a.tier, a.dry_run, a.json), ("setup", "t8", True, True))


if __name__ == "__main__":
    unittest.main()
