import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.harnesses import native_campaign
from gemma4_agent.harnesses.native_openhands import (
    openhands_llm_config,
    original_result,
    release_owned_runtime,
    relocated_python_path,
    restore_task_environment,
)
from gemma4_agent.harnesses.native_transport import NativeTransportError


def test_task_dependencies_and_editable_imports_follow_the_active_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import site

    snapshot = tmp_path / "image-sites/0"
    snapshot.mkdir(parents=True)
    (snapshot / "visible_dependency.py").write_text("value = 'prepared dependency'\n")
    (snapshot / "project.pth").write_text("/workspace/src\n/workspace-other\n")
    (snapshot / "__editable__project.py").write_text(
        "MAPPING = {'project': '/workspace/src/project'}"
    )
    active = tmp_path / "active-repository"
    package = active / "src/project"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("value = 'active edit'\n")
    restored = tmp_path / "restored-site"
    restored.mkdir()
    (restored / "stale.py").write_text("value = 'leftover from another native attempt'\n")
    original_remove = __import__("shutil").rmtree

    def remove_child(path: Any) -> None:
        assert Path(path) != restored, "A Docker volume root cannot be removed"
        original_remove(path)

    monkeypatch.setattr("gemma4_agent.harnesses.native_openhands.shutil.rmtree", remove_child)
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(restored)])

    restore_task_environment([(str(snapshot), str(restored))], str(active))
    assert not (restored / "stale.py").exists()
    assert (snapshot / "project.pth").read_text() == "/workspace/src\n/workspace-other\n"
    assert (restored / "project.pth").read_text() == f"{active}/src\n/workspace-other\n"
    assert str(active / "src/project") in (restored / "__editable__project.py").read_text()
    environment = os.environ | {
        "PYTHONPATH": relocated_python_path(f"/workspace:/workspace/src:{restored}", str(active))
    }
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import project,visible_dependency; print(project.value,visible_dependency.value)",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "active edit prepared dependency"


@pytest.mark.parametrize(
    "resources",
    [
        {"image": "unrelated-image", "workspaces": []},
        {
            "image": "g4-native-openhands-" + "a" * 32,
            "workspaces": [{"container": "unrelated-container", "transport_dir": "/tmp/g4oh-x"}],
        },
    ],
)
def test_cleanup_rejects_unowned_resource_names_before_any_docker_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resources: dict[str, Any]
) -> None:
    (tmp_path / "runtime_resources.json").write_text(json.dumps(resources))

    def unexpected(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Cleanup must not invoke Docker for an unowned resource")

    monkeypatch.setattr(subprocess, "run", unexpected)
    with pytest.raises(NativeTransportError, match="unexpected"):
        release_owned_runtime(tmp_path)


def test_cleanup_rejects_a_container_that_no_longer_matches_its_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = "g4-oh-task-" + "a" * 32
    (tmp_path / "runtime_resources.json").write_text(
        json.dumps(
            {
                "image": "g4-native-openhands-" + "b" * 32,
                "workspaces": [{"container": container, "transport_dir": "/tmp/g4oh-missing"}],
            }
        )
    )
    calls = []

    def inspect(command: list[str], **kwargs: Any) -> Any:
        calls.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            json.dumps([{"Config": {"Image": "different-image"}, "Mounts": []}]),
            "",
        )

    monkeypatch.setattr(subprocess, "run", inspect)
    with pytest.raises(NativeTransportError, match="does not own"):
        release_owned_runtime(tmp_path)
    assert calls == [["docker", "inspect", container]]


@pytest.mark.parametrize("error", ["Error: No such object", "Error: no such container"])
def test_cleanup_is_repeatable_after_a_workspace_has_already_been_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    container = "g4-oh-task-" + "a" * 32
    image = "g4-native-openhands-" + "b" * 32
    (tmp_path / "runtime_resources.json").write_text(
        json.dumps(
            {
                "image": image,
                "workspaces": [{"container": container, "transport_dir": "/tmp/g4oh-missing"}],
            }
        )
    )
    calls = []

    def missing(command: list[str], **kwargs: Any) -> Any:
        calls.append(command)
        return subprocess.CompletedProcess(command, 1, "", error)

    monkeypatch.setattr(subprocess, "run", missing)
    release_owned_runtime(tmp_path)
    release_owned_runtime(tmp_path)
    assert calls == [["docker", "inspect", container], ["docker", "image", "rm", image]] * 2


@pytest.mark.parametrize(
    ("patch", "error"),
    [("selected patch", None), ("native recovered patch", "native error"), ("", "native error")],
)
def test_original_aggregate_choice_and_error_patch_survive(patch: str, error: str | None) -> None:
    result = original_result(
        {"test_result": {"git_patch": patch}, "error": error},
        [
            {
                "test_result": {"git_patch": "different rejected patch"},
                "metrics": None,
                "history": None,
            }
        ],
    )
    assert result["patch"] == patch
    assert result["error"] == error
    assert result["input_tokens"] is None
    assert result["output_tokens"] is None


def test_cost_counts_all_critic_attempts_instead_of_selected_patch_only() -> None:
    attempts = [
        {
            "metrics": {
                "accumulated_token_usage": {"prompt_tokens": 10, "completion_tokens": 4},
                "token_usages": [{}, {}],
            },
            "history": [{"kind": "ActionEvent"}],
        },
        {
            "metrics": {
                "accumulated_token_usage": {"prompt_tokens": 30, "completion_tokens": 7},
                "token_usages": [{}],
            },
            "history": [{"kind": "MessageEvent"}, {"kind": "ActionEvent"}],
        },
    ]
    result = original_result({"test_result": {"git_patch": "selected"}}, attempts)
    assert result["input_tokens"] == 40
    assert result["output_tokens"] == 11
    assert result["n_model_calls"] == 3
    assert result["n_tool_calls"] == 2
    assert result["native_critic_attempts"] == 2


def test_model_connection_sets_context_without_extra_generation_or_task_limits() -> None:
    config = openhands_llm_config("openai/local-gemma", Path("/frozen/tokenizer.json"))
    assert config == {
        "model": "openai/local-gemma",
        "base_url": "http://127.0.0.1:39127/v1",
        "api_key": "EMPTY",
        "max_input_tokens": 32768,
        "custom_tokenizer": "/frozen/tokenizer.json",
    }


@pytest.mark.parametrize("model_matches", [True, False])
def test_openhands_probe_requires_gemma_for_all_native_model_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_matches: bool
) -> None:
    directory = tmp_path / "attempt"
    native = directory / "native"
    native.mkdir(parents=True)
    (native / "trajectory.json").write_text("[]")
    (native / "result.json").write_text(
        json.dumps(
            {
                "native_recipe_complete": True,
                "native_critic_attempts": 1,
                "public_skills_count": 68,
                "native_workspace_attempts": 1,
                "error": None,
                "native_classes": {"agent": "openhands.sdk.Agent"},
                "prompt_sha256": {"default.j2": "pinned"},
            }
        )
    )
    (directory / "http_requests.jsonl").write_text(
        json.dumps({"request": {"model": str(native_campaign.MODEL)}})
        + "\n"
        + json.dumps(
            {"request": {"model": str(native_campaign.MODEL) if model_matches else "other"}}
        )
        + "\n"
    )
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "upstream": {"tree_sha256": "source"},
                "native_connector": {},
                "source_hashes": {},
            }
        )
    )

    def populate(run: Path, method: str, **kwargs: Any) -> None:
        assert method == "openhands"
        (run / "splits").mkdir()
        (run / "splits/eval_ids.txt").write_text("example\n")

    monkeypatch.setattr(native_campaign, "create_diagnostic", lambda kind: tmp_path)
    monkeypatch.setattr(native_campaign, "populate_native", populate)
    monkeypatch.setattr(native_campaign, "execute_native", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        native_campaign,
        "observations",
        lambda *args, **kwargs: [
            {
                "log_path": "attempt/native/trajectory.json",
                "evaluator_result_path": "attempt/result.json",
                "http_request_count": 2,
                "n_tool_calls": 3,
            }
        ],
    )
    if model_matches:
        native_campaign.native_probe("openhands", port=1, audit_port=2)
        assert json.loads((tmp_path / "proof.json").read_text())["status"] == "passed"
    else:
        with pytest.raises(ValueError, match="Every OpenHands model request"):
            native_campaign.native_probe("openhands", port=1, audit_port=2)
        assert not (tmp_path / "proof.json").exists()
