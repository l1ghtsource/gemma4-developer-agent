import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import httpx
import pytest

from gemma4_agent.training.rl_batch import load_capture_index
from gemma4_agent.training.rl_capture import capture_server


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("bad_probability", [False, True])
def test_capture_proxy_preserves_physical_response_and_rejects_missing_probability(
    tmp_path, bad_probability, compress
):
    checkpoint = tmp_path / "adapter"
    checkpoint.mkdir()
    (checkpoint / "adapter_model.safetensors").write_bytes(b"test-policy")
    received = []
    response: dict[str, Any] = {
        "id": "physical-id",
        "prompt_token_ids": [2, 7],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2},
        "choices": [
            {
                "token_ids": [8, 106],
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {"token": "token_id:8", "logprob": -0.4},
                        {"token": "token_id:106", "logprob": -0.1},
                    ]
                },
            }
        ],
    }
    if bad_probability:
        cast(dict[str, Any], response["choices"][0])["logprobs"] = None

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self):
            if self.path in ("/health", "/metrics"):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(
                    b"ok" if self.path == "/health" else b"vllm:num_requests_running 0\n"
                )
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                json.dumps({"data": [{"id": "policy", "root": str(checkpoint)}]}).encode()
            )

        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    proxy = capture_server(
        "127.0.0.1",
        0,
        f"http://127.0.0.1:{upstream.server_port}",
        "policy",
        checkpoint,
        tmp_path / "captures",
        compress=compress,
    )
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
        with httpx.Client(trust_env=False) as client:
            for endpoint, expected in (
                ("health", "ok"),
                ("metrics", "vllm:num_requests_running 0\n"),
            ):
                probe = client.get(f"http://127.0.0.1:{proxy.server_port}/{endpoint}")
                assert probe.status_code == 200
                assert probe.text == expected
                assert probe.headers["content-type"] == "text/plain"
        original = {
            "model": "policy",
            "messages": [{"role": "user", "content": "keep /tmp/exact and {literal}"}],
        }
        with httpx.Client(trust_env=False) as client:
            result = client.post(
                f"http://127.0.0.1:{proxy.server_port}/v1/chat/completions", json=original
            )
        assert result.json() == response
        assert len(received) == 1
        assert received[0]["messages"] == original["messages"]
        assert received[0]["return_token_ids"] is True
        assert received[0]["logprobs"] is True
        path = next((tmp_path / "captures").iterdir())
        if compress:
            with gzip.open(path, "rt") as stream:
                capture = json.load(stream)
        else:
            capture = json.loads(path.read_text())
        assert capture["response"] == response
        if bad_probability:
            assert "coverage" in capture["capture_error"]
        else:
            assert capture["turn"]["response_ids"] == [8, 106]
            index = load_capture_index([path], capture["policy_sha256"])
            assert index["physical-id"].prompt_ids == (2, 7)
            assert index["physical-id"].behavior_logprobs == (-0.4, -0.1)
    finally:
        proxy.shutdown()
        upstream.shutdown()
        proxy.server_close()
        upstream.server_close()
