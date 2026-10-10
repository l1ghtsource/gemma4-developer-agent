import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest


def write_audit(directory: Path, exchanges: list[dict[str, Any]]) -> None:
    """Write HttpObserver-shaped logs: one request line and one response line per exchange."""
    directory.mkdir(parents=True, exist_ok=True)
    request_lines = []
    response_lines = []
    for number, exchange in enumerate(exchanges, start=1):
        request_lines.append(
            json.dumps(
                {"request": exchange["request"], "request_kind": exchange.get("kind", "agent")}
            )
        )
        usage = exchange.get("usage", {"prompt_tokens": 100 * number, "completion_tokens": 10})
        response_lines.append(
            json.dumps(
                {
                    "request_number": number,
                    "choices": [{"message": exchange["message"]}],
                    "usage": usage,
                }
            )
        )
    (directory / "http_requests.jsonl").write_text("\n".join(request_lines) + "\n")
    (directory / "http_responses.jsonl").write_text("\n".join(response_lines) + "\n")


@pytest.fixture
def audit() -> Callable[[Path, list[dict[str, Any]]], None]:
    return write_audit
