"""`adin setup [--tier tX] [--dry-run] [--json]`: GPU, tier, llama-server, model, smoke test.

Every network, subprocess and server call goes through `Io`, so tests replace it and never touch the network or the GPU.
Exit codes: 0 ok, 2 download or smoke failure, 4 no NVIDIA GPU or bad arguments or tier without a pinned model.
"""
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from . import paths, tiers

LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
HF_URL = "https://huggingface.co/{repo}/resolve/main/{file}"
CHUNK = 1 << 20
LEGACY_MODELS = Path("~/models").expanduser()  # where the pre-setup profile looked for the model


class SetupError(Exception):
    def __init__(self, msg: str, code: int = 2):
        super().__init__(msg)
        self.code = code


def _smi(args: list[str]) -> str:
    r = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=15)
    if r.returncode != 0:
        raise OSError(r.stderr.strip() or "nvidia-smi failed")
    return r.stdout


def _http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "adin"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _fetch(url: str, offset: int) -> tuple[int, Iterator[bytes]]:
    """(start offset actually served, chunks). Asks for a range; a server that ignores it restarts at 0."""
    headers = {"User-Agent": "adin"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    r = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    start = offset if offset and r.status == 206 else 0

    def chunks():
        with r:
            while b := r.read(CHUNK):
                yield b
    return start, chunks()


def _smoke() -> str:
    """Start the server, ask one tiny question, stop it. Returns the model's answer."""
    from . import client, server
    server.ensure_up()
    try:
        body = json.dumps({"messages": [{"role": "user", "content": "Reply with the single word: ready"}],
                           "max_tokens": 16, "temperature": 0}).encode()
        req = urllib.request.Request(client.URL, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["choices"][0]["message"].get("content", "").strip()
    finally:
        server.stop_now()


@dataclass
class Io:
    smi: Callable[[list], str] = _smi
    http_json: Callable[[str], dict] = _http_json
    fetch: Callable[[str, int], tuple] = _fetch
    smoke: Callable[[], str] = _smoke
    say: Callable[[str], None] = lambda m: print(m, file=sys.stderr, flush=True)
    proc_version: Callable[[], str] = lambda: Path("/proc/version").read_text() if Path("/proc/version").exists() else ""
    cwd: Callable[[], Path] = Path.cwd


@dataclass
class Result:
    ok: bool = False
    code: int = 0
    message: str = ""
    info: dict = field(default_factory=dict)


def detect_gpu(io: Io) -> dict:
    try:
        out = io.smi(["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
        name, total, free = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return {"name": name, "total_mb": int(total), "free_mb": int(free)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        raise SetupError("no NVIDIA GPU found (nvidia-smi missing or failed). On WSL2 install the NVIDIA Windows "
                         "driver; adin needs an NVIDIA card.", 4) from None


def is_wsl(io: Io) -> bool:
    return "microsoft" in io.proc_version().lower()


def wsl_warning(io: Io) -> str:
    if is_wsl(io) and str(io.cwd().resolve()).startswith("/mnt/"):
        return (f"WSL2: {io.cwd()} is on the Windows file system (/mnt/). Move the repo into the WSL home "
                "(~/...): file access under /mnt/ is slow and breaks pnpm and vitest timing.")
    return ""


def _llama_asset(release: dict) -> tuple[str, str]:
    """(name, url) of the Linux x64 CUDA zip; the newest CUDA version wins. Raises when the release has none."""
    best = None
    for a in release.get("assets", []):
        n = a.get("name", "").lower()
        if n.endswith(".zip") and "ubuntu" in n and "x64" in n and "cuda" in n:
            ver = tuple(int(x) for x in re.findall(r"cuda-?(\d+)\.?(\d*)", n)[0] if x) if re.search(r"cuda-?\d", n) else ()
            if best is None or ver > best[0]:
                best = (ver, a["name"], a["browser_download_url"])
    if best is None:
        raise SetupError(f"release {release.get('tag_name', '?')} of ggml-org/llama.cpp has no Linux x64 CUDA build; "
                         "build llama.cpp yourself and set ADIN_LLAMA_SERVER", 2)
    return best[1], best[2]


def _download(io: Io, url: str, dest: Path, size: int = 0, sha256: str = "") -> None:
    """Resume-safe download to dest. Verifies size and sha256 when given; a mismatch deletes the temp file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    offset = tmp.stat().st_size if tmp.exists() else 0
    start, chunks = io.fetch(url, offset)
    with open(tmp, "ab" if start else "wb") as f:
        if start:
            f.truncate(start)
        for c in chunks:
            f.write(c)
    got = tmp.stat().st_size
    if size and got != size:
        if got > size:
            tmp.unlink()
        raise SetupError(f"{dest.name}: size {got} != expected {size}" + ("" if got > size else " (run setup again to resume)"))
    if sha256:
        h = hashlib.sha256()
        with open(tmp, "rb") as f:
            while b := f.read(CHUNK):
                h.update(b)
        if h.hexdigest().lower() != sha256.lower():
            tmp.unlink()
            raise SetupError(f"{dest.name}: sha256 mismatch (got {h.hexdigest()}); partial file removed")
    os.replace(tmp, dest)


def _install_llama(io: Io, root: Path) -> str:
    asset, url = _llama_asset(io.http_json(LLAMA_RELEASES_API))
    root.mkdir(parents=True, exist_ok=True)
    zpath = root / asset
    io.say(f"downloading {asset}")
    _download(io, url, zpath)
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if m.startswith("/") or ".." in Path(m).parts:
                raise SetupError(f"unsafe path in {asset}: {m}")
        z.extractall(root)
    zpath.unlink()
    found = sorted(root.rglob("llama-server"))
    if not found:
        raise SetupError(f"{asset} has no llama-server binary")
    for p in root.rglob("*"):
        if p.is_file() and (p.name.startswith("llama-") or p.name.endswith(".sh")) and "." not in p.name:
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(found[0])


def _model_dir(m: tiers.Model) -> Path:
    return paths.home() / "models" / m.name


def plan_lines(tier: tiers.Tier, m: tiers.Model, gpu: dict, llama: str, model_path: Path) -> list[str]:
    return [f"gpu: {gpu['name']}, {gpu['total_mb']} MiB total, {gpu['free_mb']} MiB free",
            f"tier: {tier.name} (ctx {tier.ctx}, roles: {', '.join(tier.roles_on)})",
            f"llama-server: {llama}", f"model: {m.name} -> {model_path}"]


def unpinned_message(name: str) -> str:
    return (f"no model pinned for tier {name} yet; set ADIN_MODEL to a GGUF path "
            "or wait for the pinned model")


def run(tier_arg: str = "", dry_run: bool = False, io: Io | None = None, model_arg: str = "") -> Result:
    io = io or Io()
    say = io.say
    try:
        gpu = detect_gpu(io)
        say(f"gpu: {gpu['name']}, {gpu['total_mb']} MiB total, {gpu['free_mb']} MiB free")
        if (w := wsl_warning(io)):
            say("warning: " + w)
        known = tiers.load()
        name = tier_arg or tiers.pick_tier(gpu["total_mb"])
        if name is None:
            raise SetupError(f"{gpu['total_mb']} MiB VRAM is below the smallest tier (8000 MiB)", 4)
        if name not in known:
            raise SetupError(f"unknown tier {name!r} ({' | '.join(known)})", 4)
        tier = known[name]
        say(f"tier: {name}")
        model = tiers.pick_model(tier, model_arg)
        if model is None:
            raise SetupError(f"tier {name} has no model {model_arg!r} ("
                             f"{' | '.join(m.name for m in (tier.model, *tier.alternatives) if m.name)})", 4)
        env_model = paths.env("MODEL")
        if not env_model and not model.pinned:
            raise SetupError(unpinned_message(name), 4)
        env_llama = paths.env("LLAMA_SERVER")
        llama_ok = bool(env_llama) and Path(env_llama).is_file() and os.access(env_llama, os.X_OK)
        llama_root = paths.home() / "llama.cpp"
        model_path = Path(env_model) if env_model else _model_dir(model) / model.file
        legacy = LEGACY_MODELS / model.name / model.file
        if dry_run:
            for ln in plan_lines(tier, model, gpu, env_llama if llama_ok else f"download latest Linux CUDA build into {llama_root}",
                                 model_path):
                say(ln)
            if not env_model and not model.hf_repo and not model_path.is_file() and not legacy.is_file():
                say(f"note: no download source pinned for {model.name}; put the file at {model_path}")
            say("dry run: nothing downloaded or started")
            return Result(True, 0, "dry run", {"tier": name, "gpu": gpu, "model": str(model_path)})
        llama = env_llama if llama_ok else _install_llama(io, llama_root)
        if not model_path.is_file():
            if not env_model and legacy.is_file():
                model_path = legacy
            elif env_model:
                raise SetupError(f"ADIN_MODEL does not exist: {env_model}", 4)
            elif not model.hf_repo:
                raise SetupError(f"no download source pinned for {model.name}; put {model.file} at {model_path} "
                                 "or set ADIN_MODEL", 4)
            else:
                say(f"downloading {model.file}")
                _download(io, HF_URL.format(repo=model.hf_repo, file=model.file), model_path,
                          model.size_bytes, model.sha256)
        info = {"tier": name, "gpu": gpu, "llama_server": llama, "model": str(model_path), "ctx": tier.ctx,
                "model_name": model.name, "server_flags": list(model.server_flags)}
        paths.setup_file().write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        say(f"wrote {paths.setup_file()}")
        answer = io.smoke()
        say(f"smoke test: server answered {answer!r}")
        return Result(True, 0, f"setup done: tier {name}, smoke answer {answer!r}", info)
    except SetupError as e:
        return Result(False, e.code, str(e))
    except Exception as e:  # noqa: BLE001 — server down, network, disk: one message, exit 2
        return Result(False, 2, f"setup failed: {e}")


def main(a, io: Io | None = None) -> int:
    res = run(a.tier or "", a.dry_run, io, getattr(a, "model", "") or "")
    if a.json:
        print(json.dumps({"ok": res.ok, "message": res.message, **res.info}, indent=2))
    elif res.message:
        print(res.message if res.ok else f"adin setup: {res.message}")
    return res.code
