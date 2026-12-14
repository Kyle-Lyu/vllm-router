#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal mock vLLM backend for router integration tests.

Records every POST body (plus selected headers) to a JSONL log and answers
with a canned OpenAI-style response. Health probes are answered 200.

Usage:
    MOCK_LOG=/tmp/mock.jsonl python3 mock_vllm_server.py --port 39081
"""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = os.environ.get("MOCK_LOG", "mock_requests.jsonl")
RECORDED_HEADERS = ("x-thinking-decision", "x-system-only-compat", "content-type")


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/liveness", "/readiness", "/get_model_info"):
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        record = {
            "path": self.path,
            "headers": {
                k.lower(): v for k, v in self.headers.items() if k.lower() in RECORDED_HEADERS
            },
            "body_raw": raw.decode("utf-8", "replace"),
        }
        try:
            record["body"] = json.loads(raw)
        except Exception:
            record["body"] = None
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if self.path == "/tokenize":
            self._send_json(200, {"tokens": [], "count": 0})
            return
        self._send_json(
            200,
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": "mock-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=39081)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
