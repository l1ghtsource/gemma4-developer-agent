import copy
import hashlib
import json
import threading
from collections import Counter
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.harnesses.native_context import fit_history

PROVIDER_BUDGET_POLICY = {
    "name": "provider-budget-v1",
    "context_tokens": 32768,
    "framing_reserve_tokens": 128,
    "changes": "Exact provider token counting and output-only clamping; native messages, tools, sampling, reasoning and compaction remain",
}
PROVIDER_WINDOW_POLICY: dict[str, Any] = {
    "name": "provider-window-v2",
    "context_tokens": 32768,
    "output_tokens": 8192,
    "prompt_margin_tokens": 128,
    "observation_chars": 6000,
    "older_observation_chars": 1200,
    "changes": "Shorten native tool-result previews, then evict oldest complete action groups in the API view; preserve all initial system messages, the complete first user issue and the latest action group. Original tools, sampling, reasoning and full native session stay unchanged.",
}


def fit_provider_window(
    request: dict[str, Any], count: Callable[[dict[str, Any]], int]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit an API view while retaining the original native transcript and tool-call pairing."""
    recorded: dict[str, int] = {}

    def count_messages(messages: list[dict[str, Any]]) -> int:
        payload = {**request, "messages": messages}
        value = count(payload)
        recorded[request_digest(payload)] = value
        return value

    messages = request["messages"]
    first_user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
    if first_user is None:
        raise ValueError("Provider window requires the original user issue")
    policy = {**PROVIDER_WINDOW_POLICY, "preserved_initial_messages": first_user + 1}
    view, event = fit_history(copy.deepcopy(messages), count_messages, policy)
    return {**request, "messages": view}, {**event, "token_counts": recorded}


class ProviderContextOverflow(ValueError):
    """Expose the provider's native context error so upstream recovery can handle it."""


def request_digest(request: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def fit_provider_output(
    request: dict[str, Any], prompt_tokens: int, policy: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bound only completion allowance; oversized input is never silently truncated."""
    if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool) or prompt_tokens < 1:
        raise ValueError("Provider tokenizer returned an invalid prompt token count")
    ceiling = policy["context_tokens"]
    reserve = policy["framing_reserve_tokens"]
    remaining = ceiling - reserve - prompt_tokens
    if remaining < 1:
        raise ProviderContextOverflow(
            f"Native prompt requires {prompt_tokens} tokens within {ceiling} context "
            f"with {reserve} framing tokens reserved"
        )
    fields = [key for key in ("max_tokens", "max_completion_tokens") if key in request]
    if len(fields) > 1:
        raise ValueError("Native provider request has ambiguous output allowances")
    field = fields[0] if fields else "max_tokens"
    original = request.get(field)
    if original is not None and (
        not isinstance(original, int) or isinstance(original, bool) or original < 1
    ):
        raise ValueError("Native provider output allowance is not a positive integer")
    effective = min(original, remaining) if original is not None else remaining
    forwarded = {**request, field: effective}
    return forwarded, {
        "native_request_sha256": request_digest(request),
        "forwarded_request_sha256": request_digest(forwarded),
        "output_field": field,
        "native_output_tokens": original,
        "effective_output_tokens": effective,
        "prompt_tokens": prompt_tokens,
        "reserved_context_tokens": prompt_tokens + effective + reserve,
        "changed": original != effective,
    }


def verify_provider_budget_audit(
    output: Path,
    payloads: list[dict[str, Any]],
    window_policy: dict[str, Any] | None = None,
) -> None:
    """Require actual HTTP requests to differ from native input only in output allowance."""
    originals = [
        json.loads(line) for line in (output / "provider_requests.jsonl").read_text().splitlines()
    ]
    events = [
        json.loads(line)
        for line in (output / "provider_budget_events.jsonl").read_text().splitlines()
    ]
    if not originals or len(originals) != len(events):
        raise ValueError("Missing original provider requests or budget events")
    expected: Counter[str] = Counter()
    for original, event in zip(originals, events, strict=True):
        request = original.pop("request")
        if original != event or event["native_request_sha256"] != request_digest(request):
            raise ValueError("Native provider request differs from its budget event")
        if not event["forwarded"]:
            if not event.get("error"):
                raise ValueError("Rejected provider request has no recorded reason")
            continue
        view = request
        if window_policy is not None:
            if window_policy != PROVIDER_WINDOW_POLICY:
                raise ValueError("Unknown frozen provider window policy")
            counts = event["window"]["token_counts"]
            view, observed = fit_provider_window(
                request, lambda item, counts=counts: counts[request_digest(item)]
            )
            if observed != event["window"]:
                raise ValueError("Provider window differs from the deterministic native API view")
        forwarded, measured = fit_provider_output(
            view, event["prompt_tokens"], PROVIDER_BUDGET_POLICY
        )
        measured["native_request_sha256"] = request_digest(request)
        measured["changed"] = forwarded != request
        if any(event.get(key) != value for key, value in measured.items()):
            raise ValueError("Provider budget event differs from output-only adaptation")
        expected[request_digest(forwarded)] += 1
    if not expected or expected != Counter(request_digest(payload) for payload in payloads):
        raise ValueError("Provider budget events do not match actual model HTTP requests")


class ProviderBudgetBridge:
    """Adapt provider output before the byte-preserving research HTTP auditor."""

    def __init__(
        self,
        api_base: str,
        output: Path,
        policy: dict[str, Any],
        window_policy: dict[str, Any] | None = None,
    ) -> None:
        if policy != PROVIDER_BUDGET_POLICY:
            raise ValueError("Unknown native provider budget policy")
        self.api_base = api_base.rstrip("/")
        self.output = output
        self.policy = policy
        if window_policy not in (None, PROVIDER_WINDOW_POLICY):
            raise ValueError("Unknown frozen provider window policy")
        self.window_policy = window_policy
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._response_number = 0
        self._client = httpx.Client(timeout=1900, trust_env=False)
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                bridge.forward(self)

            def do_GET(self) -> None:
                bridge.forward(self)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = ("127.0.0.1", self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        if self._thread.is_alive():
            self._server.shutdown()
            self._thread.join(timeout=2)
        self._server.server_close()
        self._client.close()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            events = list(self._events)
        return {
            "queries": len(events),
            "clamped_queries": sum(bool(event.get("changed")) for event in events),
            "rejected_queries": sum(not event["forwarded"] for event in events),
            "max_reserved_context_tokens": max(
                (event.get("reserved_context_tokens", 0) for event in events), default=0
            ),
            "max_native_prompt_tokens": max(
                (event.get("prompt_tokens", 0) for event in events), default=0
            ),
        }

    def prepare(self, raw: bytes) -> bytes:
        request = json.loads(raw)
        if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
            raise ValueError("Native provider request must contain chat messages")
        event: dict[str, Any] = {
            "native_request_sha256": request_digest(request),
            "forwarded": False,
        }
        try:

            def count_tokens(item: dict[str, Any]) -> int:
                payload = {
                    key: item[key]
                    for key in ("model", "messages", "tools", "chat_template_kwargs")
                    if key in item
                }
                payload["add_generation_prompt"] = True
                response = self._client.post(
                    self.api_base.removesuffix("/v1") + "/tokenize", json=payload, timeout=60
                )
                response.raise_for_status()
                return response.json()["count"]

            view = request
            if self.window_policy is not None:
                view, window = fit_provider_window(request, count_tokens)
                event["window"] = window
            count = count_tokens(view)
            event["prompt_tokens"] = count
            forwarded, measured = fit_provider_output(view, count, self.policy)
            measured["native_request_sha256"] = request_digest(request)
            measured["changed"] = forwarded != request
            event.update(measured, forwarded=True)
            return json.dumps(forwarded).encode() if measured["changed"] else raw
        except ProviderContextOverflow as error:
            event.update(error=str(error), error_code="context_length_exceeded")
            raise
        except (ValueError, KeyError, httpx.HTTPError) as error:
            event["error"] = str(error)
            raise ValueError("Native provider token budget failed: " + str(error)) from error
        finally:
            with self._lock:
                self._events.append(event)
                with (self.output / "provider_requests.jsonl").open("a") as stream:
                    stream.write(json.dumps({"request": request, **event}) + "\n")
                with (self.output / "provider_budget_events.jsonl").open("a") as stream:
                    stream.write(json.dumps(event) + "\n")

    def forward(self, handler: BaseHTTPRequestHandler) -> None:
        headers_sent = False
        try:
            if handler.command == "POST" and handler.path == "/v1/chat/completions":
                raw = handler.rfile.read(int(handler.headers.get("Content-Length", "0")))
                content = self.prepare(raw)
            elif handler.command == "GET" and handler.path == "/v1/models":
                content = None
            else:
                raise ValueError("Unsupported native model endpoint")
            with self._client.stream(
                handler.command,
                self.api_base.removesuffix("/v1") + handler.path,
                content=content,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer EMPTY",
                    "Accept-Encoding": "identity",
                },
            ) as response:
                handler.send_response(response.status_code)
                handler.send_header("Content-Type", response.headers.get("Content-Type", ""))
                handler.send_header("Connection", "close")
                handler.end_headers()
                headers_sent = True
                handler.close_connection = True
                with self._lock:
                    number = self._response_number
                    self._response_number += 1
                directory = self.output / "provider-responses"
                directory.mkdir(exist_ok=True)
                capture = directory / f"response-{number:05d}.bin"
                digest = hashlib.sha256()
                complete = False
                try:
                    with capture.open("wb") as stream:
                        for chunk in response.iter_raw():
                            stream.write(chunk)
                            digest.update(chunk)
                            handler.wfile.write(chunk)
                            handler.wfile.flush()
                    complete = True
                finally:
                    capture.with_suffix(".json").write_text(
                        json.dumps(
                            {
                                "forwarded_request_sha256": request_digest(json.loads(content))
                                if content is not None
                                else None,
                                "endpoint": handler.path,
                                "status_code": response.status_code,
                                "content_type": response.headers.get("Content-Type"),
                                "body_sha256": digest.hexdigest(),
                                "complete": complete,
                            },
                            indent=2,
                        )
                        + "\n"
                    )
        except (ValueError, httpx.HTTPError) as error:
            if headers_sent:
                handler.close_connection = True
                return
            body = json.dumps(
                {
                    "error": {
                        "message": str(error),
                        "type": "BadRequestError",
                        "code": "context_length_exceeded"
                        if isinstance(error, ProviderContextOverflow)
                        else "native_provider_error",
                    }
                }
            ).encode()
            handler.send_response(400)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.close_connection = True
            handler.wfile.write(body)
