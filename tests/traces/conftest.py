import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.tasks import TaskRecord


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


TEST_PATCH = (
    "diff --git a/tests/test_fields.py b/tests/test_fields.py\n"
    "--- a/tests/test_fields.py\n"
    "+++ b/tests/test_fields.py\n"
    "@@ -1,1 +1,3 @@\n"
    "+def test_flags_none():\n"
    "+    assert True\n"
)
GOLD_PATCH = (
    "diff --git a/wtforms/fields/core.py b/wtforms/fields/core.py\n"
    "--- a/wtforms/fields/core.py\n"
    "+++ b/wtforms/fields/core.py\n"
    "@@ -1,1 +1,1 @@\n"
    "-x = False\n"
    "+x = None\n"
)


def build_task(**overrides: Any) -> TaskRecord:
    values: dict[str, Any] = {
        "instance_id": "wtforms__wtforms-614",
        "repo": "wtforms/wtforms",
        "base_commit": "848d28d67e45cda7a06c4c8ed2768e6a8cb1c016",
        "problem_statement": "Flags should return None for missing attributes.",
        "patch": GOLD_PATCH,
        "test_patch": TEST_PATCH,
        "created_at": "2020-05-31 15:27:12",
        "image_name": "docker.io/swerebenchv2/wtforms-wtforms:614-848d28d",
        "test_cmd": "pytest -rA tests/test_fields.py",
        "fail_to_pass": ("tests/test_fields.py::test_flags_none",),
        "pass_to_pass": ("tests/test_fields.py::test_other",),
        "license": "BSD-3-Clause",
        "interface": "",
    }
    values.update(overrides)
    return TaskRecord(**values)


@pytest.fixture
def make_task() -> Callable[..., TaskRecord]:
    return build_task
