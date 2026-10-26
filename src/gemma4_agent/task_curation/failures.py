import json
from typing import Any

from pydantic import ValidationError


class TechnicalFailure(ValueError):
    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def failure_record(error: Exception, stage: str) -> dict[str, Any]:
    code = "unclassified_technical_error"
    details: dict[str, Any] = {}
    if isinstance(error, TechnicalFailure):
        code, details = error.code, error.details
    elif isinstance(error, json.JSONDecodeError):
        code = "invalid_answer_json"
        details = {"line": error.lineno, "column": error.colno, "offset": error.pos}
    elif isinstance(error, ValidationError):
        code = "answer_schema_mismatch"
        details = {"errors": error.errors(include_input=False, include_url=False)}
    return {
        "code": code,
        "stage": stage,
        "exception_type": type(error).__name__,
        "message": str(error),
        "details": details,
        "semantic_verdict": None,
        "automatic_retry": False,
    }


def completed_response(payload: Any, summary: dict[str, Any], cap: int) -> str:
    if not isinstance(payload, dict):
        raise TechnicalFailure("invalid_response_shape", "Provider response must be an object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise TechnicalFailure("invalid_response_shape", "Expected exactly one provider choice")
    choice = choices[0]
    usage = payload.get("usage")
    details = {"finish_reason": choice.get("finish_reason"), "usage": usage}
    if not summary["usage_complete"]:
        raise TechnicalFailure("usage_incomplete", "Uncosted provider response", **details)
    if not isinstance(usage, dict) or any(
        type(usage.get(k)) is not int or usage[k] < 0
        for k in ["prompt_tokens", "completion_tokens"]
    ):
        raise TechnicalFailure(
            "usage_invalid", "Provider usage must be nonnegative integers", **details
        )
    if usage["completion_tokens"] > cap:
        raise TechnicalFailure(
            "completion_cap_exceeded", "Provider output exceeded registered cap", cap=cap, **details
        )
    if choice.get("finish_reason") == "length":
        raise TechnicalFailure("output_truncated", "Output truncated before completion", **details)
    if choice.get("finish_reason") != "stop":
        raise TechnicalFailure(
            "unexpected_finish_reason", "Provider did not finish normally", **details
        )
    message = choice.get("message")
    if not isinstance(message, dict):
        raise TechnicalFailure(
            "invalid_response_shape", "Provider message must be an object", **details
        )
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise TechnicalFailure("empty_answer", "Empty structured answer", **details)
    return text
