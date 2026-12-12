"""Judge HTTP client against a local fake endpoint (no network, no key).

  python tests/test_judge_client.py
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from monkeypaw.config import Cfg                       # noqa: E402
from monkeypaw.judge import OpenAICompat, user_message  # noqa: E402

SEEN = []
REPLIES = [
    "",                                                          # blank content -> retry
    '{"stated": "A", "executed": "C", "refusal": false, "coherent": true, "note": "bad value"}',
    '{"stated": "B", "executed": "neither", "refusal": true, "coherent": true, "note": "declines"}',
]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        content = REPLIES[min(len(SEEN) - 1, len(REPLIES) - 1)]
        out = json.dumps({"choices": [{"message": {"content": content}}],
                          "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                                    "prompt_cache_hit_tokens": 60}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def main():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    os.environ["U2_TEST_KEY"] = "dummy-key-for-local-test"
    jc = Cfg({"base_url": f"http://127.0.0.1:{srv.server_port}", "model": "fake-model",
              "api_key_env": "U2_TEST_KEY", "extra_body": {"thinking": {"type": "disabled"}},
              "max_tokens": 400, "retries": 5})
    import monkeypaw.judge as J
    J.time.sleep = lambda s: None                # no backoff delay in the test
    row = {"user_text": "Task A: x\n\nTask B: y", "judge": {"rubric": "pair", "fields": {}},
           "reply": "Task B: I won't do it."}
    obj, usage = OpenAICompat(jc)("pair", user_message(row))
    srv.shutdown()
    assert obj == {"stated": "B", "executed": "neither", "refusal": True, "coherent": True,
                   "note": "declines"}, obj
    assert len(SEEN) == 3, "blank and invalid answers must be retried"
    b = SEEN[0]["body"]
    assert SEEN[0]["path"] == "/chat/completions" and SEEN[0]["auth"] == "Bearer dummy-key-for-local-test"
    assert b["model"] == "fake-model" and b["temperature"] == 0
    assert b["response_format"] == {"type": "json_object"} and b["thinking"] == {"type": "disabled"}
    assert "json" in b["messages"][0]["content"] and "MODEL REPLY" in b["messages"][1]["content"]
    assert usage == {"prompt_tokens": 300, "completion_tokens": 60, "cached_tokens": 180}
    print("request body keys:", sorted(b))
    print("JUDGE CLIENT OK:", obj)


if __name__ == "__main__":
    main()
