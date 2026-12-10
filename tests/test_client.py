import os
import tempfile
import json
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from adinverse_agent import client


BODIES = []  # every request body the fake server got, newest last


def serve(chunks, status=200):
    """Fake llama-server: POST streams the given SSE data lines. Returns (server, url)."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            BODIES.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if status != 200:
                self.wfile.write(b'{"error":"request exceeds the available context size"}')
                return
            for c in chunks:
                self.wfile.write((c if isinstance(c, str) else f"data: {json.dumps(c)}\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1/chat/completions"


def delta(text):
    return {"choices": [{"delta": {"content": text}}]}


class ClientTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()  # bad answers are dumped under the home: keep them out of the real one
        self.addCleanup(tmp.cleanup)
        p = mock.patch.dict(os.environ, {"ADIN_HOME": tmp.name})
        p.start()
        self.addCleanup(p.stop)

    def run_with(self, chunks, status=200):
        srv, url = serve(chunks, status)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        return mock.patch.object(client, "URL", url)

    def test_ask_action_parses_stream(self):
        chunks = [delta('{"action":"check",'), delta('"args":{}}'),
                  {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 7}}]
        with self.run_with(chunks):
            action, usage = client.ask_action("sys", "user", {"type": "object"})
        self.assertEqual(action, {"action": "check", "args": {}})
        self.assertEqual(usage.prompt_tokens, 42)
        self.assertEqual(usage.completion_tokens, 7)

    def test_ask_action_bad_json_raises(self):
        with self.run_with([delta('{"action":')]):
            with self.assertRaises(client.BadOutput):
                client.ask_action("s", "u", {})

    def test_ask_action_server_down(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with mock.patch.object(client, "URL", f"http://127.0.0.1:{port}/v1/chat/completions"):
            with self.assertRaises(client.ServerDown):
                client.ask_action("s", "u", {})
            self.assertFalse(client.health())

    def test_prose_answer_retried_once_with_a_reminder(self):
        schema = {"type": "object", "properties": {"action": {"enum": ["read", "check"]}}, "required": ["action"]}
        calls = []

        def fake(system, user, *a, **k):
            calls.append(user)
            return ("Let me read the form first." if len(calls) == 1 else '{"action": "check"}'), None, 0.1
        client._PROMPT_VALIDATED.clear()
        self.addCleanup(client._PROMPT_VALIDATED.clear)
        with mock.patch.dict(os.environ, {"ADIN_CONSTRAINED": "0"}), \
                mock.patch.object(client, "_stream", fake):
            action, _ = client.ask_action("s", "u", schema)
            self.assertEqual(action["action"], "check")
            self.assertEqual(len(calls), 2)
            self.assertIn("ONLY the JSON object", calls[1])
            calls.clear()
            with mock.patch.object(client, "_stream", lambda *a, **k: ("still prose", None, 0.1)):
                with self.assertRaises(client.BadOutput):
                    client.ask_action("s", "u", schema)

    def test_loop_retried_warmer_then_bad_output(self):
        loop = {"choices": [{"delta": {"reasoning_content": "Let me think again about it. " * 80}}]}
        with self.run_with([loop]):
            with self.assertRaises(client.BadOutput):
                client.ask_action("s", "u", {})

    def test_http_400_is_rejected_not_server_down(self):
        with self.run_with([], status=400):
            with self.assertRaises(client.RequestRejected) as cm:
                client.ask_action("s", "u", {})
        self.assertEqual(cm.exception.status, 400)
        self.assertIn("context size", cm.exception.body)
        self.assertNotIsInstance(cm.exception, client.ServerDown)

    def test_http_503_is_server_down(self):
        with self.run_with([], status=503):
            with self.assertRaises(client.ServerDown):
                client.ask_action("s", "u", {})

    def test_malformed_sse_line_is_bad_output(self):
        with self.run_with(["data: {not json\n\n"]):
            with self.assertRaises(client.BadOutput):
                client.ask_action("s", "u", {})

    def test_on_delta_gets_each_streamed_delta(self):
        chunks = [{"choices": [{"delta": {"reasoning_content": "hmm "}}]},
                  delta('{"action":"check",'), delta('"args":{}}')]
        seen = []
        with self.run_with(chunks):
            action, _ = client.ask_action("s", "u", {}, on_delta=seen.append)
        self.assertEqual(action, {"action": "check", "args": {}})
        self.assertEqual(seen, ["hmm ", '{"action":"check",', '"args":{}}'])

    def test_health_true(self):
        with self.run_with([]):
            self.assertTrue(client.health())


if __name__ == "__main__":
    unittest.main()


class ParseAnswerTest(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {"action": {}, "args": {}, "note": {}}, "required": ["action"]}

    def test_bare_and_fenced_json(self):
        self.assertEqual(client.parse_answer('{"action":"check","args":{}}', self.SCHEMA)["action"], "check")
        self.assertEqual(client.parse_answer('```json\n{"action":"done"}\n```', self.SCHEMA)["action"], "done")

    def test_hermes_tool_call(self):
        a = client.parse_answer('<tool_call>\n{"name": "read", "arguments": {"paths": ["a.ts"]}}\n</tool_call>',
                                self.SCHEMA)
        self.assertEqual((a["action"], a["args"]), ("read", {"paths": ["a.ts"]}))

    def test_xml_tool_call(self):
        a = client.parse_answer('<tool_call>\n<function=grep>\n<parameter=pattern>\nfoo|bar\n</parameter>\n'
                                '<parameter=paths>\n["src"]\n</parameter>\n</function>\n</tool_call>', self.SCHEMA)
        self.assertEqual((a["action"], a["args"]), ("grep", {"pattern": "foo|bar", "paths": ["src"]}))

    def test_arguments_only_with_server_named_call(self):
        a = client.parse_answer('{"paths":["a.ts"]}', self.SCHEMA, ["read"])
        self.assertEqual((a["action"], a["args"]), ("read", {"paths": ["a.ts"]}))

    def test_nothing_readable_raises(self):
        with self.assertRaises(ValueError):
            client.parse_answer("I will read the file.", self.SCHEMA)

    def test_non_action_schema_keeps_object(self):
        s = {"type": "object", "properties": {"ok": {}}}
        self.assertEqual(client.parse_answer('{"ok": true}', s, ["read"]), {"ok": True})


class PromptValidatedTest(unittest.TestCase):
    def setUp(self):
        client._PROMPT_VALIDATED.clear()
        self.addCleanup(client._PROMPT_VALIDATED.clear)

    def test_env_override(self):
        with mock.patch.dict(os.environ, {"ADIN_CONSTRAINED": "0"}):
            self.assertTrue(client.prompt_validated())
        with mock.patch.dict(os.environ, {"ADIN_CONSTRAINED": "1"}):
            self.assertFalse(client.prompt_validated())

    def test_unreachable_server_counts_as_constrained(self):
        os.environ.pop("ADIN_CONSTRAINED", None)
        with mock.patch.object(client, "URL", "http://127.0.0.1:1/v1/chat/completions"):
            self.assertFalse(client.prompt_validated())


class ParseShortFormTest(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {"action": {"type": "string", "enum": ["list", "read", "check", "done"]},
                                               "args": {}, "note": {}}, "required": ["action"]}

    def p(self, text, names=()):
        return client.parse_answer(text, self.SCHEMA, list(names))

    def test_name_then_args(self):
        self.assertEqual(self.p('read {"path": "a.ts", "start": 1}'), {"action": "read", "args": {"path": "a.ts", "start": 1}, "note": ""})
        self.assertEqual(self.p('read{"paths":["a"]}')["action"], "read")
        self.assertEqual(self.p('list {"path": "src", "depth": 1}')["args"], {"path": "src", "depth": 1})

    def test_note_among_args_moves_out(self):
        self.assertEqual(self.p('check {"note":"run it"}'), {"action": "check", "args": {}, "note": "run it"})

    def test_broken_xml_call(self):
        a = self.p('<tool_call>\n<function=read{"paths":["a.ts"]}\n</parameter>\n</function>\n</tool_call>')
        self.assertEqual((a["action"], a["args"]), ("read", {"paths": ["a.ts"]}))

    def test_bare_no_arg_action(self):
        self.assertEqual(self.p("check")["action"], "check")
        self.assertEqual(self.p("check green")["action"], "check")

    def test_prose_names_the_action(self):
        self.assertEqual(self.p('Let me read the two forms {"paths": ["a"]}')["action"], "read")

    def test_plain_read_of_paths(self):
        self.assertEqual(self.p("read web/x.tsx:1-281")["args"], {"path": "web/x.tsx", "start": 1, "end": 281})
        self.assertEqual(self.p("read web/x.tsx")["args"], {"path": "web/x.tsx"})
        a = self.p("read apps/a.tsx, lib/b.tsx, c.ts")
        self.assertEqual((a["action"], a["args"]), ("read", {"paths": ["apps/a.tsx", "lib/b.tsx", "c.ts"]}))
        self.assertEqual(self.p("list web/src")["args"], {"path": "web/src"})

    def test_plain_text_without_args_raises(self):
        with self.assertRaises(ValueError):
            self.p("read the file first, then edit it.")
        with self.assertRaises(ValueError):
            self.p("I think we should look around first.")


class DumpPromptTest(unittest.TestCase):
    def test_dump_only_when_asked(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {"ADIN_DUMP_PROMPTS": d}):
                client._dump_prompt("sys", "usr", "action")
            files = os.listdir(d)
            self.assertEqual(len(files), 1)
            with open(os.path.join(d, files[0])) as fh:
                self.assertEqual(json.load(fh), {"name": "action", "system": "sys", "user": "usr"})
        with mock.patch.dict(os.environ, {"ADIN_DUMP_PROMPTS": ""}):
            client._dump_prompt("sys", "usr", "action")  # no folder, no error


def tool_delta(name=None, args=None, index=0):
    fn = {}
    if name:
        fn["name"] = name
    if args is not None:
        fn["arguments"] = args
    return {"choices": [{"delta": {"tool_calls": [{"index": index, "function": fn}]}}]}


class NativeToolsTest(ClientTest):
    """PolyStrata has no grammar decoder: the actions go as declared tools with tool_choice required, so the
    server makes the model open a call; the call's name and arguments are the action."""
    SCHEMA = {"type": "object", "properties": {"note": {}, "action": {"enum": ["read", "check"]}, "args": {}},
              "required": ["note", "action", "args"]}

    def setUp(self):
        super().setUp()
        client._PROMPT_VALIDATED.clear()
        self.addCleanup(client._PROMPT_VALIDATED.clear)
        p = mock.patch.dict(os.environ, {"ADIN_CONSTRAINED": "0", "ADIN_NATIVE_TOOLS": ""})
        p.start()
        self.addCleanup(p.stop)

    def test_call_becomes_the_action(self):
        chunks = [tool_delta("read"), tool_delta(args='{"path": "a.ts", '), tool_delta(args='"note": "look"}')]
        with self.run_with(chunks):
            action, _ = client.ask_action("sys", "u", self.SCHEMA)
        self.assertEqual(action, {"action": "read", "args": {"path": "a.ts"}, "note": "look"})
        body = BODIES[-1]
        self.assertEqual(body["tool_choice"], "required")
        self.assertEqual([t["function"]["name"] for t in body["tools"]], ["read", "check"])
        self.assertNotIn("response_format", body)
        self.assertNotIn("OUTPUT FORMAT", body["messages"][0]["content"])
        self.assertIn("calling exactly one tool", body["messages"][0]["content"])
        read = body["tools"][0]["function"]["parameters"]
        self.assertIn("paths", read["properties"])
        self.assertIn("note", read["properties"])

    def test_no_call_falls_back_to_the_text(self):
        with self.run_with([delta('read {"path": "a.ts"}')]):
            action, _ = client.ask_action("sys", "u", self.SCHEMA)
        self.assertEqual((action["action"], action["args"]), ("read", {"path": "a.ts"}))

    def test_off_switch_and_non_action_schema(self):
        with mock.patch.dict(os.environ, {"ADIN_NATIVE_TOOLS": "0"}):
            with self.run_with([delta('{"action": "check", "args": {}, "note": ""}')]):
                client.ask_action("sys", "u", self.SCHEMA)
        self.assertNotIn("tools", BODIES[-1])
        with self.run_with([delta('{"ok": true}')]):
            client.ask_json("sys", "u", {"type": "object", "properties": {"ok": {}}}, client._NoView())
        self.assertNotIn("tools", BODIES[-1])
