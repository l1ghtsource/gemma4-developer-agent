import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.evaluation.gemma4_parser import (
    apply_parser_overlay,
    build_parser_overlay,
    patch_parser,
)

FIXTURE = Path(__file__).parent / "fixtures/gemma4_parser_legacy.txt"


@pytest.fixture
def parsers() -> tuple[dict[str, Any], dict[str, Any]]:
    source = FIXTURE.read_text()
    original: dict[str, Any] = {"__name__": "legacy"}
    patched: dict[str, Any] = {"__name__": "patched"}
    exec(source, original)
    exec(patch_parser(source), patched)
    return original, patched


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ("count:42,flag:true,empty:null", {"count": 42, "flag": True, "empty": None}),
        ('text:<|"|>a]b,[c<|"|>', {"text": "a]b,[c"}),
        ("items:[1,2,{ok:false}],ratio:1.5", {"items": [1, 2, {"ok": False}], "ratio": 1.5}),
        ('nested:{path:<|"|>a,b<|"|>},items:[[]]', {"nested": {"path": "a,b"}, "items": [[]]}),
    ],
)
def test_valid_argument_conversion_preserves_legacy_behavior(
    parsers: tuple[dict[str, Any], dict[str, Any]], arguments: str, expected: object
) -> None:
    for parser in parsers:
        assert parser["_parse_gemma4_args"](arguments) == expected


@pytest.mark.parametrize(
    ("function", "arguments", "expected"),
    [
        ("_parse_gemma4_array", "42,]trailing", [42]),
        ("_parse_gemma4_args", ":[t:[]", {"": ["t:["]}),
        (
            "_parse_gemma4_array",
            '[<|"|>a]b<|"|>,<|"|>c<|"|>],<|"|>tail<|"|>',
            [["a]b", "c"], "tail"],
        ),
    ],
)
def test_malformed_and_delimited_arrays_finish_in_bounded_time(
    tmp_path: Path, function: str, arguments: str, expected: object
) -> None:
    source = tmp_path / "parser.py"
    source.write_text(patch_parser(FIXTURE.read_text()))
    code = (
        "import json,runpy,sys; namespace=runpy.run_path(sys.argv[1]); "
        "print(json.dumps(namespace[sys.argv[2]](sys.argv[3])))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(source), function, arguments],
        timeout=2,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == expected


@pytest.fixture
def installed_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    package = tmp_path / ".venv-eval/lib/python3.12/site-packages/vllm/tool_parsers"
    package.mkdir(parents=True)
    for path in (package, package.parent):
        (path / "__init__.py").write_text("")
    (package / "gemma4_tool_parser.py").write_bytes(FIXTURE.read_bytes())
    monkeypatch.setattr(
        "gemma4_agent.evaluation.gemma4_parser.LEGACY_SHA256",
        hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
    )
    return tmp_path


def test_overlay_changes_only_child_import_and_keeps_installed_source(
    installed_parser: Path,
) -> None:
    overlay, record = build_parser_overlay(installed_parser, installed_parser / "overlay")
    environment = dict(
        os.environ, PYTHONPATH=str(installed_parser / ".venv-eval/lib/python3.12/site-packages")
    )
    before = dict(environment)
    server = SimpleNamespace(build_env=lambda: environment)
    apply_parser_overlay(server, overlay)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from vllm.tool_parsers import gemma4_tool_parser as p; print(p.__file__); print(p._parse_gemma4_array('42,]trailing'))",
        ],
        env=server.build_env(),
        timeout=2,
        check=True,
        text=True,
        capture_output=True,
    )
    assert result.stdout.splitlines() == [str(overlay / "gemma4_tool_parser.py"), "[42]"]
    assert environment == before
    installed = (
        installed_parser
        / ".venv-eval/lib/python3.12/site-packages/vllm/tool_parsers/gemma4_tool_parser.py"
    )
    assert installed.read_bytes() == FIXTURE.read_bytes()
    assert (
        record["patched_sha256"]
        == hashlib.sha256((overlay / "gemma4_tool_parser.py").read_bytes()).hexdigest()
    )


def test_unrecognized_installed_parser_cannot_be_patched(installed_parser: Path) -> None:
    installed = (
        installed_parser
        / ".venv-eval/lib/python3.12/site-packages/vllm/tool_parsers/gemma4_tool_parser.py"
    )
    installed.write_text("changed parser")
    with pytest.raises(ValueError, match="audited source"):
        build_parser_overlay(installed_parser, installed_parser / "overlay")
