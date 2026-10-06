import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx


def validate_sampling(payload: dict[str, Any], seed: int) -> None:
    expected = {"seed": seed, "temperature": 0.2, "top_p": 0.95, "max_tokens": 16384}
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"Effective HTTP {key} differs: {payload.get(key)!r} != {value!r}")
    if payload.get("chat_template_kwargs", {}).get("enable_thinking") is not True:
        raise ValueError("Effective HTTP thinking is not enabled")
    if payload.get("thinking_token_budget") != 4096:
        raise ValueError("Effective HTTP thinking budget differs")


class RequestAudit:
    """Forward identical HTTP bytes while recording effective sampling outside the solver."""

    def __init__(self, port: int, upstream: str) -> None:
        self.upstream = upstream.rstrip("/")
        self.log: Path | None = None
        self.seed: int | None = None
        self.require_sample = True
        self.requests = 0
        self.errors: list[str] = []
        self.lock = threading.Lock()
        audit = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                self.forward()

            def do_GET(self) -> None:
                self.forward()

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def forward(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                payload = json.loads(body) if body else None
                error = None
                if self.path.endswith("/chat/completions") and payload is not None:
                    try:
                        if audit.seed is None:
                            raise ValueError("HTTP audit has no active observation")
                        if audit.require_sample:
                            validate_sampling(payload, audit.seed)
                        elif payload.get("seed") != audit.seed:
                            raise ValueError("Effective HTTP seed differs")
                    except ValueError as exc:
                        error = str(exc)
                    with audit.lock:
                        audit.requests += 1
                        if error:
                            audit.errors.append(error)
                        if audit.log:
                            with audit.log.open("a") as stream:
                                stream.write(
                                    json.dumps(
                                        {
                                            "time": time.time(),
                                            "request": payload,
                                            "sampling_error": error,
                                        }
                                    )
                                    + "\n"
                                )
                    if error:
                        response = json.dumps({"error": {"message": error}}).encode()
                        self.send_response(400)
                        self.send_header("Content-Length", str(len(response)))
                        self.end_headers()
                        self.wfile.write(response)
                        return
                headers = {
                    "Content-Type": self.headers.get("Content-Type", "application/json"),
                    "Authorization": "Bearer EMPTY",
                }
                with (
                    httpx.Client(timeout=1900, trust_env=False) as client,
                    client.stream(
                        self.command, audit.upstream + self.path, content=body, headers=headers
                    ) as response,
                ):
                    self.send_response(response.status_code)
                    self.send_header("Content-Type", response.headers.get("content-type", ""))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in response.iter_bytes():
                        self.wfile.write(chunk)
                        self.wfile.flush()
                self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def activate(self, log: Path, seed: int, *, require_sample: bool = True) -> None:
        self.log, self.seed, self.require_sample = log, seed, require_sample
        self.requests, self.errors = 0, []

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
