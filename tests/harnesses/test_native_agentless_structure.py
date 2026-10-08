import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.harnesses.native_agentless_context import declaration_view
from gemma4_agent.harnesses.native_agentless_structure import (
    include_async_definitions,
    recover_locations,
)
from scripts import ROOT


@pytest.fixture
def native_parser() -> Any:
    path = ROOT / "data/harness_sources/agentless/get_repo_structure/get_repo_structure.py"
    if not path.is_file():
        pytest.skip("Optional pinned Agentless source is not downloaded")
    tree = ast.parse(path.read_text())
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_python_file"
    )
    namespace: dict[str, Any] = {"ast": ast}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["parse_python_file"]


@pytest.mark.parametrize("from_file", [False, True])
def test_async_definitions_reach_original_location_consumer(
    native_parser: Any, tmp_path: Path, from_file: bool
) -> None:
    source = (
        "def sync():\n    return 1\n"
        "async def solve():\n    return 2\n"
        "class Client:\n"
        "    def close(self):\n        return 3\n"
        "    async def fetch(self):\n        return 4\n"
    )
    path = tmp_path / "source.py"
    path.write_text(source)
    original = native_parser(str(path))
    classes, functions, lines = include_async_definitions(native_parser)(
        str(path), None if from_file else source
    )
    assert lines == source.splitlines()
    assert functions[0] == original[1][0]
    assert classes[0]["methods"][0] == original[0][0]["methods"][0]
    assert [f["name"] for f in functions] == ["sync", "solve"]
    assert functions[1]["start_line"] == 3
    assert functions[1]["text"] == ["async def solve():", "    return 2"]
    assert [m["name"] for m in classes[0]["methods"]] == ["close", "fetch"]
    assert classes[0]["methods"][1]["start_line"] == 8
    assert all(f["name"] != "fetch" for f in functions)


@pytest.fixture
def consumer() -> SimpleNamespace:
    functions = [
        {"file": "pkg/async.py", "name": "solve"},
        {"file": "pkg/first.py", "name": "shared"},
        {"file": "pkg/second.py", "name": "shared"},
    ]

    def locations(locs: list[str], structure: dict, name: str, **kwargs: Any) -> tuple[list, list]:
        names = {f["name"] for f in functions if f["file"] == name}
        found = any(location.split(": ")[-1] in names for location in locs)
        return ([(1, 2)], [(1, 2)]) if found else ([], [])

    return SimpleNamespace(
        get_full_file_paths_and_classes_and_functions=lambda structure: (
            [(name, ["base source"]) for name in {f["file"] for f in functions}],
            [],
            functions,
        ),
        transfer_arb_locs_to_locs=locations,
    )


def test_unique_symbol_recovery_and_coarse_fallback_do_not_guess_ambiguous_names(
    consumer: SimpleNamespace,
) -> None:
    row = {
        "found_files": ["pkg/wrong.py"],
        "found_related_locs": {"pkg/wrong.py": ["function: solve\nfunction: shared"]},
        "found_edit_locs": [{}, {"pkg/async.py": ["function: solve"]}],
    }
    result, event = recover_locations(row, {}, consumer, fine=True)
    expected = {"pkg/async.py": ["function: solve"]}
    assert result["found_related_locs"] == expected
    assert result["found_edit_locs"] == [expected, expected]
    assert result["found_files"][0] == "pkg/async.py"
    assert event["coarse_fallback_samples"] == 1
    assert row["found_edit_locs"][0] == {}
    assert all("shared" not in str(item) for item in event["relocations"])


def test_unusable_coarse_and_fine_locations_remain_empty(consumer: SimpleNamespace) -> None:
    row = {
        "found_files": ["pkg/wrong.py"],
        "found_related_locs": {"pkg/wrong.py": ["function: shared"]},
        "found_edit_locs": [{"pkg/wrong.py": ["function: invented"]}],
    }
    result, event = recover_locations(row, {}, consumer, fine=True)
    assert result["found_related_locs"] == {}
    assert result["found_edit_locs"] == [{}]
    assert event == {"relocations": [], "coarse_fallback_samples": 0}


def test_declaration_view_keeps_original_numbers_and_explains_omitted_bodies() -> None:
    view = "### pkg/file.py\n" + "\n".join(
        f"{line}|" + ("async def solve():" if line == 300 else "    statement = 1")
        for line in range(1, 1001)
    )
    compact = declaration_view(view, 2)
    assert "300|async def solve():" in compact
    assert "299|    statement = 1" in compact
    assert "500|" not in compact
    assert "original line numbers retained" in compact
    assert len(compact) < len(view) // 5
