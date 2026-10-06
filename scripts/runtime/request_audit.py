import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.evaluation.sampling import validate_sampling as validate_sampling


class RequestAudit:
    """Forward identical HTTP bytes while recording effective sampling outside the solver."""

    def __init__(self, port: int, upstream: str, *, compaction_prefix: str | None = None) -> None:
        self.upstream = upstream.rstrip("/")
        self.compaction_prefix = compaction_prefix
        self.log: Path | None = None
        self.seed: int | None = None
        self.sampling: dict[str, Any] | None = None
        self.active = False
        self.require_sample = True
        self.requests = 0
        self.requests_by_kind: dict[str, int] = {}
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
                request_kind = "unchecked"
                if self.path.endswith("/chat/completions") and payload is not None:
                    try:
                        if not audit.active:
                            raise ValueError("HTTP audit has no active observation")
                        if audit.require_sample:
                            request_kind = validate_sampling(
                                payload,
                                audit.seed,
                                compaction_prefix=audit.compaction_prefix,
                                sampling=audit.sampling,
                            )
                        elif payload.get("seed") != audit.seed:
                            raise ValueError("Effective HTTP seed differs")
                    except ValueError as exc:
                        error = str(exc)
                    with audit.lock:
                        audit.requests += 1
                        audit.requests_by_kind[request_kind] = (
                            audit.requests_by_kind.get(request_kind, 0) + 1
                        )
                        if error:
                            audit.errors.append(error)
                        if audit.log:
                            with audit.log.open("a") as stream:
                                stream.write(
                                    json.dumps(
                                        {
                                            "time": time.time(),
                                            "request": payload,
                                            "request_kind": request_kind,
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

    def activate(
        self,
        log: Path,
        seed: int | None,
        *,
        require_sample: bool = True,
        sampling: dict[str, Any] | None = None,
    ) -> None:
        self.log, self.seed, self.require_sample = log, seed, require_sample
        self.sampling = sampling
        self.active = True
        self.requests, self.errors = 0, []
        self.requests_by_kind = {}

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
