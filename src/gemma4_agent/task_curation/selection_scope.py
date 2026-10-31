from typing import Any


def validate_selection_scope(registration: dict[str, Any], protocol: str, count: int) -> None:
    mode = registration.get("selection_mode")
    if mode is not None:
        if (
            mode != "originals_only_full_corpus"
            or registration.get("human_authorized_full_corpus") is not True
            or protocol != "repository_review_v3"
            or registration.get("repair_rounds") != 0
            or registration.get("reference_review_enabled") is not False
        ):
            raise ValueError(
                "Full selection requires explicit human-authorized original-only review"
            )
        return
    if protocol != "quoted_thinking_v1" and count > 50:
        raise ValueError("An unregistered full selection is restricted to a pilot of at most 50")
