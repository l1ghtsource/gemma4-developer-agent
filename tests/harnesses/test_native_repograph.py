import ast
import hashlib
import json
import logging
import os
import pickle
import runpy
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.harnesses.native_repograph import (
    GRAPH_SOURCE_SHA256,
    collect_repograph_outputs,
    prepare_repograph_agentless_source,
    prepare_repograph_source,
)
from scripts import ROOT


@pytest.fixture
def upstream() -> Path:
    source = ROOT / "data/harness_sources/repograph"
    if not (source / "repograph/utils.py").is_file():
        pytest.skip("The pinned optional RepoGraph source is not downloaded")
    return source


@pytest.fixture
def prepared(upstream: Path, tmp_path: Path) -> dict[str, Any]:
    target = tmp_path / "adapted"
    prepare_repograph_source(upstream, target)
    return runpy.run_path(str(target / "utils.py"))


@pytest.mark.parametrize("same_package_name", [False, True])
def test_relative_paths_and_async_lookup(
    prepared: dict[str, Any], tmp_path: Path, same_package_name: bool
) -> None:
    repository = tmp_path / "repo"
    package = repository / ("repo" if same_package_name else "package")
    package.mkdir(parents=True)
    (repository / "root.py").write_text("async def root_call():\n    return 1\n")
    (package / "module.py").write_text(
        "class Client:\n    async def fetch(self):\n        return 1\n"
        "\nasync def helper():\n    return 2\n"
    )
    structure = prepared["create_structure"](str(repository))
    assert structure["root.py"]["functions"][0]["name"] == "root_call"
    parsed = structure[package.name]["module.py"]
    assert parsed["classes"][0]["methods"][0]["name"] == "fetch"
    assert [item["name"] for item in parsed["functions"]] == ["helper"]


def test_changed_source_does_not_publish_bridge(upstream: Path, tmp_path: Path) -> None:
    source = tmp_path / "source"
    shutil.copytree(upstream / "repograph", source / "repograph")
    (source / "repograph/utils.py").write_text("import os\n")
    target = tmp_path / "adapted"
    with pytest.raises(ValueError, match="differs from the pinned source"):
        prepare_repograph_source(source, target)
    assert not target.exists()
    assert (
        hashlib.sha256((upstream / "repograph/utils.py").read_bytes()).hexdigest()
        == (GRAPH_SOURCE_SHA256["utils.py"])
    )


@pytest.mark.parametrize(
    ("source_text", "classes"),
    [
        ("def helper(value):\n    return value\n\ndef caller():\n    return helper(1)\n", set()),
        (
            "async def helper():\n    return 1\n\nclass Client:\n"
            "    async def fetch(self):\n        return await helper()\n",
            {"Client"},
        ),
        (
            "def helper(value):\n    return value\n\ndef caller():\n"
            '    return helper("class label")\n\nclass Client:\n'
            "    def fetch(self):\n        return 1\n",
            {"Client"},
        ),
        ("def case_True():\n    return True\n\ndef case_False():\n    return False\n", set()),
    ],
)
def test_original_graph_cli_capture_contract(
    upstream: Path, tmp_path: Path, source_text: str, classes: set[str]
) -> None:
    project = ROOT / "runtime/native/repograph"
    if not (project / ".venv/bin/python").is_file():
        pytest.skip("The optional locked Python3.12 graph environment is not installed")
    builder = tmp_path / "builder"
    prepare_repograph_source(upstream, builder)
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "module.py").write_text(source_text)
    output = tmp_path / "raw"
    output.mkdir()
    process = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(project),
            "--locked",
            "--offline",
            "python",
            str(builder / "construct_graph.py"),
            str(repository),
        ],
        cwd=output,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr
    consumer = tmp_path / "consumer"
    collect_repograph_outputs(output, consumer, "fixture")
    tags = json.loads((consumer / "tags_fixture.json").read_text())
    assert {tag["name"] for tag in tags if tag["category"] == "class"} == classes
    assert all(tag["category"] == "function" for tag in tags if tag["name"] == "helper")


@pytest.fixture
def raw_graph(tmp_path: Path) -> Path:
    root = tmp_path / "raw"
    root.mkdir()
    (root / "graph.pkl").write_bytes(b"owned-native-graph-output")
    tags = [
        {
            "fname": "/workspace/module.py",
            "rel_fname": "module.py",
            "line": [1, 2],
            "name": "helper",
            "kind": kind,
            "category": "function",
            "info": "def helper():\n    return 1",
        }
        for kind in ["def", "ref"]
    ]
    (root / "tags.json").write_text("".join(json.dumps(tag) + "\n" for tag in tags))
    return root


def test_native_records_reach_json_consumer(raw_graph: Path, tmp_path: Path) -> None:
    target = tmp_path / "consumer"
    proof = collect_repograph_outputs(raw_graph, target, "project_123")
    assert (target / "project_123.pkl").read_bytes() == (raw_graph / "graph.pkl").read_bytes()
    assert json.loads((target / "tags_project_123.json").read_text()) == [
        json.loads(line) for line in (raw_graph / "tags.json").read_text().splitlines()
    ]
    assert proof["n_tags"] == 2
    with pytest.raises(FileExistsError):
        collect_repograph_outputs(raw_graph, target, "project_123")


@pytest.mark.parametrize("instance_id", ["../escape", "a/b", "", ".hidden"])
def test_invalid_instance_id_does_not_publish(
    raw_graph: Path, tmp_path: Path, instance_id: str
) -> None:
    target = tmp_path / "consumer"
    with pytest.raises(ValueError, match="Invalid"):
        collect_repograph_outputs(raw_graph, target, instance_id)
    assert not target.exists()


def test_incomplete_tags_do_not_publish(raw_graph: Path, tmp_path: Path) -> None:
    (raw_graph / "tags.json").write_text('{"name":"helper"}\n')
    target = tmp_path / "consumer"
    with pytest.raises(ValueError, match="complete tag schema"):
        collect_repograph_outputs(raw_graph, target, "project_123")
    assert not target.exists()


@pytest.fixture
def consumer_source(upstream: Path, tmp_path: Path) -> Path:
    target = tmp_path / "consumer-source"
    prepare_repograph_agentless_source(upstream, target)
    return target


def load_native_functions(path: Path, names: set[str], namespace: dict[str, Any]) -> dict[str, Any]:
    tree = ast.parse(path.read_text())
    functions: list[ast.stmt] = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions if isinstance(node, ast.FunctionDef)} == names
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("module", ["fl/localize.py", "repair/repair.py"])
@pytest.mark.parametrize("line", [[5, 5], 6, -1])
def test_original_consumer_reference_scope(
    consumer_source: Path, module: str, line: list[int] | int
) -> None:
    namespace = load_native_functions(
        consumer_source / "agentless" / module, {"retrieve_graph"}, {"deepcopy": deepcopy}
    )
    caller = {
        "name": "caller",
        "start_line": 6,
        "end_line": 7,
        "text": ["def caller():", "    helper()"],
    }
    structure = {"module.py": {"functions": [caller], "classes": []}}
    tag = {"name": "helper", "kind": "ref", "rel_fname": "module.py", "line": line}
    found = namespace["retrieve_graph"](None, [tag], "helper", structure)
    assert found == ([] if line == -1 else [(caller, "module.py")])
    assert structure["module.py"]["functions"] == [caller]


def test_consumer_ast_matches_native_paths_and_async(consumer_source: Path, tmp_path: Path) -> None:
    namespace = load_native_functions(
        consumer_source / "agentless/get_repo_structure/get_repo_structure.py",
        {"parse_python_file", "create_structure"},
        {"ast": ast, "os": os},
    )
    repo = tmp_path / "base"
    repo.mkdir()
    (repo / "module.py").write_text("async def helper():\n    return 1\n")
    structure = namespace["create_structure"](str(repo))
    assert set(structure) == {"module.py"}
    assert structure["module.py"]["functions"][0]["name"] == "helper"


def test_single_task_is_not_skipped_by_original_resume_offset(
    upstream: Path, consumer_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    graph = tmp_path / "repo_structures/graph"
    graph.mkdir(parents=True)
    iid = "fixture_1"
    (graph / f"{iid}.pkl").write_bytes(pickle.dumps(None))
    (graph / f"tags_{iid}.json").write_text("[]")
    task = {"instance_id": iid, "problem_statement": "Fix helper", "structure": {}}
    (graph.parent / f"{iid}.json").write_text(json.dumps(task))

    class FileLocalizer:
        def __init__(self, *args: Any) -> None:
            pass

        def localize(self, *, mock: bool) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
            return [], {}, {}

    args = SimpleNamespace(
        start_file=None,
        target_id=None,
        file_level=True,
        related_level=False,
        fine_grain_line_level=False,
        mock=False,
        output_file=str(tmp_path / "locations.jsonl"),
    )
    namespace = {
        "load_dataset": lambda *args, **kwargs: [task],
        "PROJECT_FILE_LOC": "./repo_structures",
        "os": os,
        "json": json,
        "pickle": pickle,
        "logging": logging,
        "load_json": lambda path: json.loads(Path(path).read_text()),
        "filter_none_python": lambda structure: None,
        "filter_out_test_files": lambda structure: None,
        "LLMFL": FileLocalizer,
    }
    original = load_native_functions(
        upstream / "agentless/fl/localize.py", {"localize"}, namespace.copy()
    )
    original["localize"](args)
    assert not Path(args.output_file).exists()
    adapted = load_native_functions(
        consumer_source / "agentless/fl/localize.py", {"localize"}, namespace.copy()
    )
    adapted["localize"](args)
    assert json.loads(Path(args.output_file).read_text())["instance_id"] == iid


def test_agent_recipe_and_prompts_remain_pinned(consumer_source: Path, upstream: Path) -> None:
    for name in ["agentless/fl/FL.py", "run_repograph_agentless.sh"]:
        assert (consumer_source / name).read_bytes() == (upstream / name).read_bytes()
    manifest = json.loads((consumer_source / "compatibility.json").read_text())
    assert "constant True" in manifest["limitations"]
    assert "10 repair samples" in manifest["recipe"]
