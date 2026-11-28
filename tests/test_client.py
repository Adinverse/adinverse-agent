import json
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from adinverse_agent import client


def serve(chunks, status=200):
    """Fake llama-server: POST streams the given SSE data lines. Returns (server, url)."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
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
