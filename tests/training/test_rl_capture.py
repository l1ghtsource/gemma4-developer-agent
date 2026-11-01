import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import httpx
import pytest

from gemma4_agent.training.rl_capture import capture_server


@pytest.mark.parametrize("bad_probability", [False, True])
def test_capture_proxy_preserves_physical_response_and_rejects_missing_probability(
    tmp_path, bad_probability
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
    )
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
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
        capture = json.loads(next((tmp_path / "captures").glob("*.json")).read_text())
        assert capture["response"] == response
        if bad_probability:
            assert "coverage" in capture["capture_error"]
        else:
            assert capture["turn"]["response_ids"] == [8, 106]
    finally:
        proxy.shutdown()
        upstream.shutdown()
        proxy.server_close()
        upstream.server_close()
