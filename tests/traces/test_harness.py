import inspect
import os
import shutil
import sys
import types
from pathlib import Path

import pytest
import yaml

from gemma4_agent.traces.harness import (
    BOUNDED,
    UNBOUNDED,
    Phase1Result,
    adapter_manifest,
    declared_model,
    register_models,
    registered_names,
    run_phase1,
    write_submission,
)
from scripts import ROOT

TEACHER_PACKAGE = ROOT / "experiments/2026-10-10_331_baseline-control360-cv2/config/submission"


def make_package(root: Path) -> Path:
    package = root / "package"
    (package / "configs").mkdir(parents=True)
    (package / "prompts").mkdir()
    (package / "agent.yaml").write_text("name: swe_agent\n")
    (package / "prompts/system.md").write_text("Fix the issue.\n")
    (package / "eval_config.yaml").write_text("evaluation:\n  max_time_minutes: 6.0\n")
    (package / "configs/sampling.yaml").write_text(
        "temperature: 0.2\ntop_p: 0.95\nmax_output_tokens: 8192\n"
    )
    return package


def test_profiles_match_the_spec() -> None:
    assert (BOUNDED.max_time_minutes, BOUNDED.max_tool_calls, BOUNDED.max_turns) == (6.0, 40, 60)
    assert (BOUNDED.timeout_seconds, BOUNDED.temperature) == (60, 0.2)
    assert (UNBOUNDED.max_time_minutes, UNBOUNDED.max_tool_calls, UNBOUNDED.max_turns) == (
        30.0,
        150,
        200,
    )
    assert (UNBOUNDED.timeout_seconds, UNBOUNDED.temperature) == (300, 0.6)


def test_write_submission_changes_only_budget_and_temperature(tmp_path: Path) -> None:
    source = make_package(tmp_path)
    target = tmp_path / "unbounded"
    write_submission(source, target, UNBOUNDED)
    assert yaml.safe_load((target / "eval_config.yaml").read_text()) == {
        "evaluation": {
            "max_time_minutes": 30.0,
            "max_tool_calls": 150,
            "max_turns": 200,
            "timeout_seconds": 300,
        }
    }
    sampling = yaml.safe_load((target / "configs/sampling.yaml").read_text())
    assert sampling == {"temperature": 0.6, "top_p": 0.95, "max_output_tokens": 8192}
    assert (target / "prompts/system.md").read_text() == "Fix the issue.\n"
    assert "temperature: 0.2" in (source / "configs/sampling.yaml").read_text()


def test_command_seconds_excludes_model_time() -> None:
    result = Phase1Result("", None, 3, 4, 100.0, 70.0, True, ((1, 1),), ())
    assert result.command_seconds == 30.0


class FakeRegistry:
    def __init__(self) -> None:
        self.models: dict[str, str] = {}

    def register(self, name: str, model: str) -> None:
        self.models[name] = model


def test_the_base_model_and_every_adapter_are_registered() -> None:
    registry = FakeRegistry()
    register_models(registry, ["compact-v1"], lambda name: "openai/" + name)
    assert registry.models == {
        "gemma-4-31b-it-qat-w4a16-ct": "openai/gemma-4-31b-it-qat-w4a16-ct",
        "compact-v1": "openai/compact-v1",
    }


def test_the_declared_model_is_read_from_the_agent_file(tmp_path: Path) -> None:
    assert declared_model(TEACHER_PACKAGE) == "gemma-4-31b-it-qat-w4a16-ct"
    package = tmp_path / "package"
    shutil.copytree(TEACHER_PACKAGE, package)
    agent = package / "agent.yaml"
    agent.write_text(
        agent.read_text().replace("model: gemma-4-31b-it-qat-w4a16-ct", "model: qwen3.8-27b")
    )
    assert declared_model(package) == "qwen3.8-27b"


def test_a_package_without_a_model_line_declares_none(tmp_path: Path) -> None:
    assert declared_model(make_package(tmp_path)) is None


def test_only_a_top_level_model_line_is_a_declaration(tmp_path: Path) -> None:
    package = make_package(tmp_path)
    (package / "agent.yaml").write_text(
        "agent_class: SequentialAgent\nsub_agents:\n  - config_path: a.yaml\n"
        "    model: qwen3.8-27b\n  model: other\n"
    )
    assert declared_model(package) is None


def test_a_teacher_package_registers_its_declared_model_next_to_the_base_model() -> None:
    registry = FakeRegistry()
    names = registered_names(["compact-v1"], "qwen3.8-27b")
    register_models(registry, names, lambda name: "openai/" + name)
    assert registry.models == {
        "gemma-4-31b-it-qat-w4a16-ct": "openai/gemma-4-31b-it-qat-w4a16-ct",
        "compact-v1": "openai/compact-v1",
        "qwen3.8-27b": "openai/qwen3.8-27b",
    }


def test_a_package_without_a_declared_model_registers_only_its_adapters() -> None:
    assert registered_names(["compact-v1"], None) == ["compact-v1"]
    assert registered_names([], None) == []


@pytest.mark.parametrize("declared", ["gemma-4-31b-it-qat-w4a16-ct", "compact-v1"])
def test_a_declared_model_that_is_already_registered_is_not_added_again(declared: str) -> None:
    assert registered_names(["compact-v1"], declared) == ["compact-v1"]


def test_adapters_are_discovered_with_the_official_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []

    def discover(path: str, adapter_extensions: object = None) -> object:
        calls.append((path, adapter_extensions))
        return types.SimpleNamespace(adapters={"compact-v1": object()})

    monkeypatch.setitem(
        sys.modules, "adk_submission", types.SimpleNamespace(discover_adapters=discover)
    )
    monkeypatch.setitem(
        sys.modules,
        "swegemma.config",
        types.SimpleNamespace(ALLOWED_ADAPTER_EXTENSIONS=frozenset({".safetensors"})),
    )
    manifest = adapter_manifest(tmp_path)
    assert sorted(manifest.adapters) == ["compact-v1"]
    assert calls == [(str(tmp_path), frozenset({".safetensors"}))]


def test_write_submission_keeps_the_adapters(tmp_path: Path) -> None:
    source = tmp_path / "package"
    (source / "configs").mkdir(parents=True)
    (source / "configs/sampling.yaml").write_text("temperature: 0.2\n")
    (source / "adapters/compact-v1").mkdir(parents=True)
    (source / "adapters/compact-v1/adapter_config.json").write_text("{}")
    write_submission(source, tmp_path / "out", BOUNDED)
    assert (tmp_path / "out/adapters/compact-v1/adapter_config.json").is_file()


def make_package_with_adapter(root: Path) -> Path:
    package = make_package(root)
    adapter = package / "adapters/compact-v1"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    return package


def inode(path: Path) -> int:
    return path.stat().st_ino


def test_write_submission_links_the_adapter_weights_and_copies_the_rest(tmp_path: Path) -> None:
    source = make_package_with_adapter(tmp_path)
    target = tmp_path / "out"
    write_submission(source, target, UNBOUNDED)
    weights = "adapters/compact-v1/adapter_model.safetensors"
    assert inode(target / weights) == inode(source / weights)
    assert (target / weights).read_bytes() == b"weights"
    for name in ["adapters/compact-v1/adapter_config.json", "agent.yaml", "prompts/system.md"]:
        assert inode(target / name) != inode(source / name)
    assert "max_time_minutes: 30.0" in (target / "eval_config.yaml").read_text()
    assert "max_time_minutes: 6.0" in (source / "eval_config.yaml").read_text()


def test_write_submission_links_only_safetensors_under_adapters(tmp_path: Path) -> None:
    source = make_package_with_adapter(tmp_path)
    (source / "prompts/notes.safetensors").write_bytes(b"not an adapter")
    (source / "adapters/compact-v1/README.txt").write_text("notes")
    target = tmp_path / "out"
    write_submission(source, target, BOUNDED)
    for name in ["prompts/notes.safetensors", "adapters/compact-v1/README.txt"]:
        assert inode(target / name) != inode(source / name)


def test_write_submission_copies_the_weights_when_linking_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(source: str, target: str) -> None:
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "link", refuse)
    source = make_package_with_adapter(tmp_path)
    target = tmp_path / "out"
    write_submission(source, target, BOUNDED)
    weights = "adapters/compact-v1/adapter_model.safetensors"
    assert (target / weights).read_bytes() == b"weights"
    assert inode(target / weights) != inode(source / weights)


def test_a_run_has_no_hint_unless_one_is_given() -> None:
    hint = inspect.signature(run_phase1).parameters["hint"]
    assert hint.default == ""
    assert hint.kind is inspect.Parameter.KEYWORD_ONLY
