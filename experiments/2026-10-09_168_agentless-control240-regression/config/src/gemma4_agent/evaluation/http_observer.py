import json
import time
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.evaluation.sampling import validate_sampling


class HttpObserver:
    """Audit the actual asynchronous SDK connection without a forwarding HTTP server."""

    def __init__(
        self,
        output: Path,
        sampling: dict[str, Any],
        compaction_prefix: str,
        stage_sampling: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.output = output
        self.sampling = sampling
        self.compaction_prefix = compaction_prefix
        self.errors: list[str] = []
        self.requests = 0
        self.stage_sampling = stage_sampling or {}

    async def request(self, request: httpx.Request) -> None:
        if not request.url.path.endswith("/chat/completions"):
            return
        payload = json.loads(request.content)
        error = None
        kind = "unchecked"
        role = None
        for name, policy in {"main": self.sampling, **self.stage_sampling}.items():
            try:
                kind = validate_sampling(
                    payload, None, sampling=policy, compaction_prefix=self.compaction_prefix
                )
                role = name
                error = None
                break
            except ValueError as exc:
                error = str(exc)
        if error:
            self.errors.append(error)
        self.requests += 1
        request.extensions["audit_started"] = time.perf_counter()
        request.extensions["audit_number"] = self.requests
        with (self.output / "http_requests.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "time": time.time(),
                        "request": payload,
                        "request_kind": kind,
                        "sampling_role": role,
                        "sampling_error": error,
                        "request_number": self.requests,
                    }
                )
                + "\n"
            )
        if error:
            raise ValueError(error)

    async def response(self, response: httpx.Response) -> None:
        if "audit_started" not in response.request.extensions:
            return
        body = await response.aread()
        try:
            result: dict[str, Any] = json.loads(body)
            if not isinstance(result, dict):
                result = {"error": "Non-object model response"}
        except ValueError:
            result = {"error": "Non-JSON model response"}
        with (self.output / "http_responses.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "time": time.time(),
                        "request_number": response.request.extensions["audit_number"],
                        "status": response.status_code,
                        "wall_s": time.perf_counter()
                        - response.request.extensions["audit_started"],
                        "usage": result.get("usage"),
                        "choices": result.get("choices"),
                        "finish_reasons": [
                            c.get("finish_reason") for c in result.get("choices", [])
                        ],
                        "error": result.get("error"),
                    }
                )
                + "\n"
            )

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=1900,
            trust_env=False,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
            event_hooks={"request": [self.request], "response": [self.response]},
        )
