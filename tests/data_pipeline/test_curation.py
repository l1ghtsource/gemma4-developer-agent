import io
import json
import math
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasketch import MinHash

from gemma4_agent.data_pipeline import dedup, verification
from gemma4_agent.data_pipeline.curation import deduplicate, prepare_verification
from gemma4_agent.data_pipeline.models import (
    Candidate,
    PipelineConfig,
    Repository,
    StageResult,
    sha256,
    write_json,
)


@pytest.mark.parametrize("threshold", [0.01, 0.5, 0.85, 0.99, 1.0])
def test_index_recalls_minimum_matching_minhash_boundary(
    candidate: Candidate, monkeypatch: pytest.MonkeyPatch, threshold: float
) -> None:
    left, right = MinHash(num_perm=128), MinHash(num_perm=128)
    bands = 129 - math.ceil(128 * threshold)
    for band in range(bands - 1):
        right.hashvalues[band * 128 // bands] = 1
    monkeypatch.setattr(dedup, "signature", lambda text: right if text.endswith("!") else left)
    other = candidate.model_copy(
        update={
            "task_id": "other__repo-2",
            "repo": "other/repo",
            "family": "other",
            "patch_sha256": "other",
            "test_patch_sha256": "other",
            "base_commit": "other",
            "issue_numbers": [3],
            "issue_urls": ["other"],
            "problem_statement": candidate.problem_statement.removesuffix(".") + "!",
        }
    )
    assert dedup.duplicate_edges([candidate, other], threshold) == [
        {"left": candidate.task_id, "right": other.task_id, "reason": "problem_similarity"}
    ]


def source_corpus(tmp_path: Path, candidate: Candidate) -> tuple[Path, PipelineConfig]:
    source = tmp_path / "source"
    config = PipelineConfig(
        blocked_owners=[],
        repositories=[
            Repository(
                repo=candidate.repo, family=candidate.family, pool="external_dev", domain="test"
            )
        ],
    )
    write_json(source / "config.json", config.model_dump(mode="json"))
    directory = source / "candidates" / candidate.task_id
    directory.mkdir(parents=True)
    for name, key in [
        ("snapshot.tgz", "snapshot_sha256"),
        ("patch.diff", "patch_sha256"),
        ("test_patch.diff", "test_patch_sha256"),
    ]:
        (directory / name).write_bytes(name.encode())
        setattr(candidate, key, sha256(name))
    write_json(directory / "candidate.json", candidate.model_dump(mode="json"))
    write_json(directory / "issue_sources.json", [])
    return source, config


def test_curation_preserves_source_and_rejects_changed_assets(
    tmp_path: Path, candidate: Candidate
) -> None:
    source, config = source_corpus(tmp_path, candidate)
    curated, output = tmp_path / "curated", tmp_path / "verification"
    assert deduplicate(source, curated)["unique_candidates"] == 1
    assert prepare_verification(source, output, config, curated)["prepared"] == 1
    original = source / "candidates" / candidate.task_id
    prepared = output / "candidates" / candidate.task_id
    assert (original / "snapshot.tgz").stat().st_ino == (prepared / "snapshot.tgz").stat().st_ino
    (prepared / "patch.diff").write_text("changed")
    assert (original / "patch.diff").read_text() == "patch.diff"
    with pytest.raises(ValueError, match="Prepared verification asset changed"):
        prepare_verification(source, output, config, curated)
    (original / "candidate.json").write_text("{}")
    with pytest.raises(ValueError, match="validation errors"):
        deduplicate(source, curated)


def test_curation_denies_heldout_path_before_reading(tmp_path: Path, candidate: Candidate) -> None:
    source, _ = source_corpus(tmp_path, candidate)
    path = source / "candidates/heldout__repo-1/candidate.json"
    path.parent.mkdir()
    path.write_text("DO NOT READ")
    with pytest.raises(ValueError, match="development whitelist"):
        deduplicate(source, tmp_path / "curated")


def test_build_keeps_dependency_markers_as_arguments_and_proxy_out_of_argv(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, config = source_corpus(tmp_path, candidate)
    dependency = "colorama==0.4.6; python_version < '3.13'"
    profile = config.repositories[0].model_copy(update={"install": [dependency]})
    calls = []

    def build(args: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(args)
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        assert environment["HTTPS_PROXY"] == "http://127.0.0.1:3128"
        return SimpleNamespace(returncode=0, stdout="built", stderr="")

    monkeypatch.setattr(verification.subprocess, "run", build)
    monkeypatch.setattr(
        verification, "docker", lambda *args: '[{"Id":"image"}]' if args[0] == "image" else "lock"
    )
    monkeypatch.setenv("GEMMA4_BUILD_HOST_PROXY", "1")
    monkeypatch.setenv("HTTP_PROXY", "http://user:secret@example.test")
    monkeypatch.setenv("HTTPS_PROXY", "127.0.0.1:3128")
    verification.build_image(candidate, profile, source, config, "base@sha256:abc")
    text = (source / "candidates" / candidate.task_id / "build/Dockerfile").read_text()
    install = next(
        line.removeprefix("RUN ") for line in text.splitlines() if line.startswith("RUN [")
    )
    assert json.loads(install)[-1] == dependency
    assert "--network=host" in calls[0]
    assert "HTTP_PROXY" in calls[0]
    assert not any("secret" in arg for arg in calls[0])


def test_pinned_base_reuses_local_image_and_preserves_requested_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = PipelineConfig(
        blocked_owners=[], repositories=[], python_image="mirror.example/library/python:3.12"
    )

    def inspect(*args: str) -> str:
        assert args == ("image", "inspect", config.python_image)
        return json.dumps(
            [{"RepoDigests": ["python@sha256:abc", "mirror.example/library/python@sha256:abc"]}]
        )

    monkeypatch.setattr(verification, "docker", inspect)
    assert verification.pinned_base(config, tmp_path) == "mirror.example/library/python@sha256:abc"


def test_offline_build_assets_are_hash_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheels, debian, output = tmp_path / "wheels", tmp_path / "debian", tmp_path / "output"
    wheels.mkdir()
    debian.mkdir()
    wheel = wheels / "pytest.whl"
    wheel.write_bytes(b"wheel")
    (debian / "Packages").write_text("index")
    (debian / "git.deb").write_bytes(b"deb")
    monkeypatch.setenv("GEMMA4_BUILD_WHEELHOUSE", str(wheels))
    monkeypatch.setenv("GEMMA4_BUILD_DEBIAN", str(debian))
    assert verification.offline_build_contexts(output) == {"wheels": wheels, "debian": debian}
    wheel.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Offline build assets changed"):
        verification.offline_build_contexts(output)


def test_parallel_verification_is_checkpointed_and_does_not_repeat_tasks(
    tmp_path: Path, candidate: Candidate, stages: list[StageResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config = source_corpus(tmp_path, candidate)
    other = candidate.model_copy(
        update={
            "task_id": "owner__repo-3",
            "base_commit": "c" * 40,
            "issue_numbers": [3],
            "issue_urls": ["other"],
            "problem_statement": "An unrelated parser raises on a valid integer input.",
        }
    )
    source_corpus(tmp_path, other)
    directory = root / "candidates" / other.task_id
    for name, field in [("patch.diff", "patch_sha256"), ("test_patch.diff", "test_patch_sha256")]:
        (directory / name).write_text("other " + name)
        setattr(other, field, sha256("other " + name))
    write_json(directory / "candidate.json", other.model_dump(mode="json"))
    barrier = threading.Barrier(2)
    built = []

    def build(c: Candidate, *args: object) -> tuple[str, str]:
        built.append(c.task_id)
        barrier.wait(timeout=5)
        return "image", "lock"

    def execute(*args: object) -> StageResult:
        stage, repeat = args[-2:]
        row = next(r for r in stages if r.stage == stage and r.repeat == repeat)
        return row.model_copy(
            update={"tests": {f"tests/test_x.py::{key}": value for key, value in row.tests.items()}}
        )

    monkeypatch.setattr(verification, "build_image", build)
    monkeypatch.setattr(verification, "execute_stage", execute)
    monkeypatch.setattr(verification, "pinned_base", lambda *args: "base")
    report = verification.verify(config, root, limit=2, workers=2)
    assert report["execution_accepted"] == 2
    assert report["remaining"] == 0
    assert len(built) == 2
    verification.verify(config, root, limit=2, workers=2)
    assert len(built) == 2


def test_failed_stage_without_junit_can_resume_without_becoming_pass(
    tmp_path: Path, candidate: Candidate
) -> None:
    root, config = source_corpus(tmp_path, candidate)
    output = root / "candidates" / candidate.task_id / "verification/base-0"
    output.mkdir(parents=True)
    (output / "run.log").write_text("timeout")
    row = StageResult(
        stage="base",
        repeat=0,
        exit_code=124,
        tests={},
        log_sha256=sha256("timeout"),
        junit_sha256="",
        elapsed_seconds=1,
    )
    write_json(output / "result.json", row.model_dump(mode="json"))
    result = verification.execute_stage(
        candidate, config.repositories[0], root, config, "image", "base", 0
    )
    assert result.exit_code == 124
    assert result.tests == {}
    assert output.stat().st_mode & 0o7777 == 0o1777
    (output / "junit.xml").write_text("changed")
    with pytest.raises(ValueError, match="Stage JUnit changed"):
        verification.execute_stage(
            candidate, config.repositories[0], root, config, "image", "base", 0
        )


def test_export_symbols_use_base_snapshot_without_checkout(tmp_path: Path) -> None:
    from gemma4_agent.data_pipeline.export import snapshot_symbols

    snapshot = tmp_path / "snapshot.tgz"
    with tarfile.open(snapshot, "w:gz") as archive:
        for name, text in {
            "pkg/base.py": "def original():\n    pass\n",
            ".git/future.py": "def future_fix():\n    pass\n",
            "../escape.py": "def outside():\n    pass\n",
        }.items():
            data = text.encode()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        link = tarfile.TarInfo("pkg/link.py")
        link.type = tarfile.SYMTYPE
        link.linkname = "base.py"
        archive.addfile(link)
    assert snapshot_symbols(snapshot) == [
        {"path": "pkg/base.py", "name": "original", "line": 1, "kind": "FunctionDef"}
    ]


def test_stage_prepares_fresh_assets_before_patches_and_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gemma4_agent.data_pipeline import stage

    source = tmp_path / "source"
    source.mkdir()
    with tarfile.open(source / "snapshot.tgz", "w:gz"):
        pass
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(
        stage, "Path", lambda value: workspace if value == "/workspace" else Path(value)
    )
    calls = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        assert kwargs["cwd"] == workspace
        calls.append(command)
        if command[0] == "compiler":
            (workspace / "catalog.mo").write_text("compiled base asset")
        else:
            assert (workspace / "catalog.mo").read_text() == "compiled base asset"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(stage.subprocess, "run", run)
    assert (
        stage.run_stage(
            source, tmp_path / "output", "test_only", ["tests"], [["compiler", "catalog"]]
        )
        == 0
    )
    assert calls[0] == ["compiler", "catalog"]
    assert calls[1][:3] == ["git", "apply", "--check"]
    assert calls[-1][:3] == ["python", "-m", "pytest"]


def test_empty_preparation_preserves_existing_profile_serialization() -> None:
    profile = Repository(repo="owner/repo", family="owner", pool="external_dev", domain="test")
    assert "prepare_commands" not in profile.model_dump()
    profile.prepare_commands = [["compiler", "catalog"]]
    assert profile.model_dump()["prepare_commands"] == [["compiler", "catalog"]]


@pytest.mark.parametrize("install_paths", [["packages/core"], []])
def test_build_respects_package_location_and_resolved_pytest(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch, install_paths: list[str]
) -> None:
    source, config = source_corpus(tmp_path, candidate)
    profile = config.repositories[0].model_copy(
        update={
            "install": ["pytest==8.3.3", "setuptools==69.5.1", "pip==25.3"],
            "install_paths": install_paths,
        }
    )
    monkeypatch.setattr(
        verification.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="built", stderr=""),
    )
    monkeypatch.setattr(
        verification, "docker", lambda *args: '[{"Id":"image"}]' if args[0] == "image" else "lock"
    )
    verification.build_image(candidate, profile, source, config, "base@sha256:abc")
    text = (source / "candidates" / candidate.task_id / "build/Dockerfile").read_text()
    assert "pytest==8.4.2" not in text
    assert "setuptools==80.9.0" not in text
    assert text.count('"-e"') == len(install_paths)
    if install_paths:
        assert '"/workspace/packages/core"' in text
    assert "ENV PYTHONPATH=" in text


def test_offline_build_exposes_frozen_packages_to_nested_environments(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, config = source_corpus(tmp_path, candidate)
    wheels, debian = tmp_path / "wheels", tmp_path / "debian"
    wheels.mkdir()
    debian.mkdir()
    (wheels / "build.whl").write_bytes(b"wheel")
    (debian / "Packages").write_text("Package: less\n")
    (source / "build-contexts.json").write_text(
        json.dumps({"wheels": str(wheels), "debian": str(debian)})
    )
    calls = []

    def run(args: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout="built", stderr="")

    monkeypatch.setattr(verification.subprocess, "run", run)
    monkeypatch.setattr(
        verification, "docker", lambda *args: '[{"Id":"image"}]' if args[0] == "image" else "lock"
    )
    verification.build_image(candidate, config.repositories[0], source, config, "base@sha256:abc")
    recipe = (source / "candidates" / candidate.task_id / "build/Dockerfile").read_text()
    assert "COPY --from=wheels *.whl /opt/wheels/" in recipe
    assert "PIP_INDEX_URL=file:///opt/wheel-index" in recipe
    assert "--no-upgrade" in recipe
    assert "--network=none" in calls[0]


def test_conda_context_is_frozen_and_keeps_offline_execution(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, config = source_corpus(tmp_path, candidate)
    contexts = {}
    for name, filename in [
        ("wheels", "build.whl"),
        ("debian", "Packages"),
        ("conda", "runtime.tgz"),
    ]:
        directory = tmp_path / name
        directory.mkdir()
        (directory / filename).write_bytes(b"asset")
        contexts[name] = str(directory)
    (source / "build-contexts.json").write_text(json.dumps(contexts))
    monkeypatch.setattr(
        verification.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="built", stderr=""),
    )
    monkeypatch.setattr(
        verification, "docker", lambda *args: '[{"Id":"image"}]' if args[0] == "image" else "lock"
    )
    verification.build_image(candidate, config.repositories[0], source, config, "base@sha256:abc")
    recipe = (source / "candidates" / candidate.task_id / "build/Dockerfile").read_text()
    assert "COPY --from=conda runtime.tgz" in recipe
    assert "CONDA_OFFLINE=true" in recipe
    assert "PATH=/usr/local/bin:/job/conda/bin:" in recipe
    assert json.loads((source / "build-assets.json").read_text())["conda"]["files"]["runtime.tgz"]
    (tmp_path / "conda/runtime.tgz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="assets changed"):
        verification.offline_build_contexts(source)


def test_auxiliary_python_and_repository_environment_are_frozen_in_recipe(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, config = source_corpus(tmp_path, candidate)
    config = config.model_copy(update={"auxiliary_python_image": "registry/python@sha256:legacy"})
    profile = config.repositories[0].model_copy(
        update={"environment": {"DJANGO_SETTINGS_MODULE": "test_project.settings"}}
    )
    monkeypatch.setattr(
        verification.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="built", stderr=""),
    )
    monkeypatch.setattr(
        verification, "docker", lambda *args: '[{"Id":"image"}]' if args[0] == "image" else "lock"
    )
    verification.build_image(candidate, profile, source, config, "base@sha256:abc")
    recipe = (source / "candidates" / candidate.task_id / "build/Dockerfile").read_text()
    assert "FROM registry/python@sha256:legacy AS auxiliary_python" in recipe
    assert "COPY --from=auxiliary_python /usr/local /opt/auxiliary-python" in recipe
    assert 'ENV DJANGO_SETTINGS_MODULE="test_project.settings"' in recipe
    assert "preserve_derived_assets" in recipe
