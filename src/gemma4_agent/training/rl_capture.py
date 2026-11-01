import gzip
import json
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.training.rl_rollout import capture_request, decode_capture


def verify_served_policy(url: str, model: str, checkpoint: Path) -> str:
    import hashlib

    with httpx.Client(timeout=30, trust_env=False) as client:
        response = client.get(url.rstrip("/") + "/v1/models")
        response.raise_for_status()
    matches = [x for x in response.json()["data"] if x["id"] == model]
    if len(matches) != 1 or Path(matches[0]["root"]).resolve() != checkpoint.resolve():
        raise ValueError("Serving model root differs from the declared checkpoint")
    return hashlib.sha256((checkpoint / "adapter_model.safetensors").read_bytes()).hexdigest()


def capture_server(
    host: str,
    port: int,
    upstream: str,
    model: str,
    checkpoint: Path,
    output: Path,
    compress: bool = False,
) -> ThreadingHTTPServer:
    policy = verify_served_policy(upstream, model, checkpoint)
    output.mkdir(parents=True, exist_ok=False)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path not in ("/v1/models", "/health", "/metrics"):
                self.send_error(404)
                return
            with httpx.Client(timeout=30, trust_env=False) as client:
                response = client.get(upstream.rstrip("/") + self.path)
            self.send_response(response.status_code)
            self.send_header(
                "Content-Type", response.headers.get("content-type", "application/json")
            )
            self.end_headers()
            self.wfile.write(response.content)

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            record: dict[str, Any] = {"schema": "exact_rl_capture_v1", "policy_sha256": policy}
            status, body = 502, b""
            try:
                request_text = self.rfile.read(int(self.headers["Content-Length"])).decode()
                record["raw_request_text"] = request_text
                request = json.loads(request_text)
                record["original_request"] = request
                if request.get("model") not in (model, f"openai/{model}"):
                    raise ValueError("Unexpected rollout model")
                sent = capture_request(request)
                record["request"] = sent
                with httpx.Client(timeout=3600, trust_env=False) as client:
                    response = client.post(upstream.rstrip("/") + self.path, json=sent)
                status, body = response.status_code, response.content
                record["status_code"] = status
                record["raw_response_text"] = response.text
                record["response"] = response.json()
                response.raise_for_status()
                turn = decode_capture(sent, record["response"], policy, "processed_logprobs")
                record["turn"] = turn.to_dict()
            except Exception as error:
                record["capture_error"] = f"{type(error).__name__}: {error}"
                if not body:
                    body = json.dumps({"error": record["capture_error"]}).encode()
            finally:
                # Malformed numeric values must not erase a physical response/cost.
                try:
                    json.dumps(record, allow_nan=False)
                except ValueError:
                    record.pop("response", None)
                    record.pop("request", None)
                    record.pop("original_request", None)
                identity = uuid.uuid4().hex
                if compress:
                    with gzip.open(output / f"{identity}.json.gz", "xt") as stream:
                        json.dump(record, stream, separators=(",", ":"), allow_nan=False)
                else:
                    with (output / f"{identity}.json").open("x") as stream:
                        json.dump(record, stream, allow_nan=False)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
