import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gemma4_agent.harnesses.native_repograph_context import (
    REPOGRAPH_CONTEXT_POLICY,
    install_repograph_skeletons,
)


def test_import_keeps_the_native_provider_dependency_selection_deferred() -> None:
    code = "import sys; import gemma4_agent.harnesses.native_repograph_context; assert 'httpx' not in sys.modules"
    subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"PYTHONPATH": str(Path(__file__).parents[2] / "src")},
        check=True,
        capture_output=True,
        text=True,
    )


def test_localization_compacts_long_defaults_without_losing_identifiers(tmp_path: Path) -> None:
    code = (
        "def endpoint(value: Annotated[str, "
        + repr("x" * 10000)
        + "] = 'abc') -> str:\n    return value\n"
    )
    native = SimpleNamespace(get_skeleton=lambda text: text)
    stats = install_repograph_skeletons(
        native, {"repograph_context_policy": REPOGRAPH_CONTEXT_POLICY}, tmp_path, len
    )
    view = native.get_skeleton(code)
    assert len(view) <= REPOGRAPH_CONTEXT_POLICY["skeleton_tokens"]
    function = ast.parse(view).body[0]
    assert isinstance(function, ast.FunctionDef)
    assert function.name == "endpoint"
    assert function.args.args[0].arg == "value"
    assert stats["views"][0]["original_tokens"] > stats["views"][0]["adapted_tokens"]
    assert code.endswith("return value\n")
    small = "def short(value): ...\n"
    assert native.get_skeleton(small) == small
    assert len(stats["views"]) == 1


def test_oversized_identifiers_fail_without_silent_truncation(tmp_path: Path) -> None:
    native = SimpleNamespace(get_skeleton=lambda text: text)
    install_repograph_skeletons(
        native, {"repograph_context_policy": REPOGRAPH_CONTEXT_POLICY}, tmp_path, len
    )
    code = "def name(" + ",".join("identifier" + str(i) for i in range(1000)) + "): ...\n"
    with pytest.raises(ValueError, match="identifiers exceed"):
        native.get_skeleton(code)
