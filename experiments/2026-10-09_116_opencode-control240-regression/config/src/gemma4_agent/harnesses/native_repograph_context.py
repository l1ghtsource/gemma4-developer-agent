import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPOGRAPH_CONTEXT_POLICY: dict[str, Any] = {
    "name": "repograph-context-v1",
    "skeleton_tokens": 7000,
    "long_string_chars": 256,
    "scope": "Compact oversized localization skeleton literals, then annotations and defaults; original prompt strings, identifiers, graph, ten-sample recipe and output allowances remain",
}


def install_repograph_skeletons(
    fl: Any, request: dict[str, Any], output: Path, count: Callable[[str], int]
) -> dict[str, Any]:
    """Keep small native skeletons unchanged and compact oversized disposable views."""
    if request.get("repograph_context_policy") != REPOGRAPH_CONTEXT_POLICY:
        raise ValueError("Unknown frozen RepoGraph localization policy")
    from gemma4_agent.harnesses.native_agentless_context import compact_skeleton_source

    original: Callable[..., str] = fl.get_skeleton
    stats: dict[str, Any] = {"policy": REPOGRAPH_CONTEXT_POLICY, "views": []}

    def skeleton(code: str, *args: Any, **kwargs: Any) -> str:
        view = original(code, *args, **kwargs)
        before = count(view)
        if before <= REPOGRAPH_CONTEXT_POLICY["skeleton_tokens"]:
            return view
        for signatures_only in (False, True):
            compact = compact_skeleton_source(
                code, REPOGRAPH_CONTEXT_POLICY["long_string_chars"], signatures_only=signatures_only
            )
            view = original(compact, *args, **kwargs)
            after = count(view)
            if after <= REPOGRAPH_CONTEXT_POLICY["skeleton_tokens"]:
                stats["views"].append(
                    {
                        "original_tokens": before,
                        "adapted_tokens": after,
                        "signatures_only": signatures_only,
                        "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
                        "view_sha256": hashlib.sha256(view.encode()).hexdigest(),
                    }
                )
                (output / "localization_views.json").write_text(json.dumps(stats, indent=2) + "\n")
                return view
        raise ValueError("RepoGraph skeleton identifiers exceed the declared localization budget")

    fl.get_skeleton = skeleton
    (output / "localization_views.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
