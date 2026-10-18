import hashlib
import json
import math
from copy import deepcopy
from typing import Any

from gemma4_agent.trajectories.budgets import check_limits, training_encoding
from gemma4_agent.trajectories.codex_demonstrations import (
    RATIONALE_PROFILE,
    demonstration_view,
    prepare_demonstration_review,
)
from gemma4_agent.trajectories.contracts import StudentLimits

PROJECTION_PROFILE = "observable_action_rationale_to_thought_v1"
GEMMA_REVISION = "e3dacad5f03b852209f5ce18e44094fc80120037"
GEMMA_ASSET_SHA256 = {
    "chat_template.jinja": "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413",
    "tokenizer_config.json": "a284d1243b62be31faa9c13e1c28cece940c4abaa7bd9ad87b94f61b40687200",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "config.json": "b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2",
    "generation_config.json": "70110aa886fa7ee25ce47346d102dd29ca5f967500490b4362fc72068e1db70a",
}


def _json_sha256(value: Any) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def project_observable_demonstration(journal: dict[str, Any]) -> dict[str, Any]:
    """Copy observable pre-action commentary into a declared target channel, never native thought."""
    view = demonstration_view(journal)
    if journal["rationale_profile"] != RATIONALE_PROFILE:
        raise ValueError("Only the original observable action-rationale profile can be projected")
    projected = deepcopy(view.messages)
    transformations = []
    for index, (original, message) in enumerate(zip(view.messages, projected, strict=True)):
        if original["role"] != "assistant" or not original.get("tool_calls"):
            continue
        if "reasoning_content" in original or "reasoning" in original:
            raise ValueError(
                "Observable projection cannot replace or infer original native reasoning"
            )
        rationale = original["content"]
        message["reasoning_content"] = rationale
        message["content"] = ""
        transformations.append(
            {
                "message_index": index,
                "source_field": "content",
                "target_field": "reasoning_content",
                "source_origin": "original_observable_assistant_content_before_sdk_action",
                "source_message_sha256": _json_sha256(original),
                "projected_message_sha256": _json_sha256(message),
                "original_text_utf8_sha256": hashlib.sha256(rationale.encode()).hexdigest(),
                "native_reasoning": False,
            }
        )
    source_payload = {"messages": view.messages, "tools": journal["tools"]}
    projected_payload = {"messages": projected, "tools": deepcopy(journal["tools"])}
    return {
        "schema_version": "codex_observable_gemma_projection_v1",
        "projection_profile": PROJECTION_PROFILE,
        "source_rationale_profile": RATIONALE_PROFILE,
        "task_id": journal["task_id"],
        "journal_sha256": _json_sha256(journal),
        "digest_scope": "Canonical JSON content; original capture-file byte hashes remain separate",
        "source_payload_sha256": _json_sha256(source_payload),
        "projected_payload_sha256": _json_sha256(projected_payload),
        "transformation_sha256": _json_sha256(
            {"profile": PROJECTION_PROFILE, "transformations": transformations}
        ),
        "transformations": transformations,
        **projected_payload,
        "complete": view.finished,
        "selected_tool_actions": view.actions,
        "native_reasoning_captured": False,
        "native_reasoning_quota_satisfied": False,
        "source_authenticated": False,
        "accepted": False,
        "training_qualified": False,
        "sft_export_allowed": False,
        "later_promotion_allowed": False,
        "tokenizer_binding": {
            "revision": GEMMA_REVISION,
            "file_sha256": dict(GEMMA_ASSET_SHA256),
            "scope": "Declared node-compatible local profile; tokenizer is supplied by its owner",
            "loaded_tokenizer_verified": False,
        },
    }


def _require_tokenizer_binding(
    tokenizer: Any, *, revision: str, asset_sha256: dict[str, str]
) -> dict[str, Any]:
    if revision != GEMMA_REVISION or asset_sha256 != GEMMA_ASSET_SHA256:
        raise ValueError(
            "Observable encoding requires the exact declared Gemma revision and assets"
        )
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str):
        raise ValueError("Injected Gemma tokenizer lacks its original template string")
    measured_template = hashlib.sha256(template.encode()).hexdigest()
    if measured_template != GEMMA_ASSET_SHA256["chat_template.jinja"]:
        raise ValueError("Injected Gemma template differs from the pinned local profile")
    return {
        "revision": revision,
        "file_sha256": dict(asset_sha256),
        "loaded_template_utf8_sha256": measured_template,
        "loaded_template_verified": True,
        "declared_asset_hashes_match": True,
        "loaded_tokenizer_verified": False,
        "verification_scope": "Loaded template measured; other asset hashes supplied by the owner",
        "tokenizer_origin_authenticated": False,
    }


def _encoding_errors(encoding: dict[str, Any]) -> list[str]:
    identifiers = encoding["input_ids"]
    labels = encoding["labels"]
    mask = encoding["loss_mask"]
    if len(identifiers) != len(labels) or len(labels) != len(mask):
        return ["encoding_length_mismatch"]
    errors = []
    if any(type(identifier) is not int or identifier < 0 for identifier in identifiers):
        errors.append("invalid_token_id")
    if any(type(selected) is not int or selected not in (0, 1) for selected in mask):
        errors.append("nonbinary_loss_mask")
    if labels != [
        identifier if selected else -100
        for identifier, selected in zip(identifiers, mask, strict=True)
    ]:
        errors.append("labels_do_not_match_mask")
    if not mask or sum(mask) != encoding["assistant_target_tokens"] or not sum(mask):
        errors.append("assistant_target_count_mismatch")
    if mask and mask[0]:
        errors.append("unpredictable_first_token_target")
    if identifiers[-2:] != [106, 107]:
        errors.append("final_tokens_not_106_107")
    if mask[-2:] != [1, 1] or labels[-2:] != [106, 107]:
        errors.append("final_stop_not_supervised")
    return errors


def prepare_observable_encoding_review(
    journal: dict[str, Any],
    tokenizer: Any,
    limits: StudentLimits,
    tool_seconds: float,
    *,
    tokenizer_revision: str,
    tokenizer_asset_sha256: dict[str, str],
) -> dict[str, Any]:
    """Measure an explicit provisional serialization; never qualify commentary as native reasoning."""
    if (
        type(tool_seconds) not in (int, float)
        or not math.isfinite(tool_seconds)
        or tool_seconds < 0
    ):
        raise ValueError("Tool seconds must be actual finite nonnegative SDK execution time")
    original_review = prepare_demonstration_review(journal)
    projected = project_observable_demonstration(journal)
    binding = _require_tokenizer_binding(
        tokenizer, revision=tokenizer_revision, asset_sha256=tokenizer_asset_sha256
    )
    encoding = training_encoding(tokenizer, projected["messages"], projected["tools"])
    budget = check_limits(
        tokenizer, projected["messages"], projected["tools"], limits, tool_seconds
    )
    errors = _encoding_errors(encoding)
    if not budget["passed"]:
        errors.extend("student_budget:" + error for error in budget["errors"])
    return {
        **projected,
        "schema_version": "codex_observable_encoding_review_v1",
        "tokenizer_binding": binding,
        "original_message_loss_mask": original_review["message_loss_mask"],
        "encoding": encoding,
        "encoding_sha256": _json_sha256(encoding),
        "budget": budget,
        "student_limits": limits.model_dump(),
        "required_external_checks": list(original_review["required_external_checks"]),
        "technical_passed": not errors,
        "technical_errors": errors,
        "observation_masks_independently_verified": False,
        "mask_scope": "Existing training_encoding prefix spans; independent observation audit remains required",
        "provider_usage_known": False,
        "real_l4_qualified": False,
        "native_reasoning_captured": False,
        "native_reasoning_quota_satisfied": False,
        "accepted": False,
        "training_qualified": False,
        "sft_export_allowed": False,
        "later_promotion_allowed": False,
    }
