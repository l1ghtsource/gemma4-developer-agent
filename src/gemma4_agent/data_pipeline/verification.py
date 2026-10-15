import fcntl
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree.ElementTree import ParseError as ElementParseError

from gemma4_agent.data_pipeline.collection import freeze, load_candidates
from gemma4_agent.data_pipeline.dedup import excluded_duplicates
from gemma4_agent.data_pipeline.junit import acceptance, parse_junit
from gemma4_agent.data_pipeline.models import (
    Candidate,
    PipelineConfig,
    Repository,
    StageResult,
    Verification,
    sha256,
    write_json,
)
from gemma4_agent.data_pipeline.snapshot import command


def docker(*args: str, timeout: int = 120) -> str:
    return command(["docker", *args], timeout=timeout)


def implementation_hash() -> str:
    return sha256(
        "".join(sha256(path.read_bytes()) for path in sorted(Path(__file__).parent.glob("*.py")))
    )


def pinned_base(config: PipelineConfig, root: Path) -> str:
    path = root / "base-image.json"
    if path.exists():
        return json.loads(path.read_text())["digest"]
    try:
        info = json.loads(docker("image", "inspect", config.python_image))[0]
    except RuntimeError:
        docker("pull", "--platform", config.platform, config.python_image, timeout=600)
        info = json.loads(docker("image", "inspect", config.python_image))[0]
    repository = config.python_image.split("@", 1)[0]
    if ":" in repository.rsplit("/", 1)[-1]:
        repository = repository.rsplit(":", 1)[0]
    digests = info["RepoDigests"]
    digest = next((d for d in digests if d.split("@", 1)[0] == repository), digests[0])
    write_json(
        path, {"requested": config.python_image, "digest": digest, "platform": config.platform}
    )
    return digest


def check_assets(candidate: Candidate, directory: Path) -> None:
    for name, expected in (
        ("snapshot.tgz", candidate.snapshot_sha256),
        ("patch.diff", candidate.patch_sha256),
        ("test_patch.diff", candidate.test_patch_sha256),
    ):
        if sha256((directory / name).read_bytes()) != expected:
            raise ValueError(f"Candidate asset changed: {name}")


def offline_build_contexts(root: Path) -> dict[str, Path]:
    declared = root / "build-contexts.json"
    contexts = (
        {key: Path(value).resolve() for key, value in json.loads(declared.read_text()).items()}
        if declared.exists()
        else {
            key: Path(value).resolve()
            for key, variable in [
                ("wheels", "GEMMA4_BUILD_WHEELHOUSE"),
                ("debian", "GEMMA4_BUILD_DEBIAN"),
            ]
            if (value := os.environ.get(variable))
        }
    )
    if not contexts:
        return {}
    if not {"wheels", "debian"} <= set(contexts) or set(contexts) - {
        "wheels",
        "debian",
        "conda",
        "auxiliary_wheels",
    }:
        raise ValueError("Offline builds require both wheelhouse and Debian repository")
    assets = {}
    for key, directory in contexts.items():
        files = (
            list(directory.glob("*.whl"))
            if key in {"wheels", "auxiliary_wheels"}
            else [directory / "runtime.tgz"]
            if key == "conda"
            else [directory / "Packages", *directory.rglob("*.deb")]
        )
        if not files:
            raise ValueError(f"Empty offline build context: {key}")
        assets[key] = {
            "path": str(directory),
            "files": {str(f.relative_to(directory)): sha256(f.read_bytes()) for f in sorted(files)},
        }
    path = root / "build-assets.json"
    if path.exists() and json.loads(path.read_text()) != assets:
        raise ValueError("Offline build assets changed; use a new output directory")
    if not path.exists():
        write_json(path, assets)
    return contexts


def build_image(
    candidate: Candidate, profile: Repository, root: Path, config: PipelineConfig, base_digest: str
) -> tuple[str, str]:
    directory = root / "candidates" / candidate.task_id
    context = directory / "build"
    context.mkdir(exist_ok=True)
    snapshot = context / "snapshot.tgz"
    if not snapshot.exists():
        try:
            os.link(directory / "snapshot.tgz", snapshot)
        except OSError:
            shutil.copyfile(directory / "snapshot.tgz", snapshot)
    shutil.copyfile(Path(__file__).with_name("stage.py"), context / "stage.py")
    dependencies = list(profile.install)
    installed_names = {
        re.split(r"[<>=!~;\[]", value, maxsplit=1)[0].strip().lower() for value in dependencies
    }
    dependencies = [
        value
        for name, value in {
            "pip": "pip==25.3",
            "setuptools": "setuptools==80.9.0",
            "pytest": "pytest==8.4.2",
        }.items()
        if name not in installed_names
    ] + dependencies
    for path in profile.install_paths:
        if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
            raise ValueError("Unsafe repository install path")
    editable = "".join(
        "RUN "
        + json.dumps(
            [
                "python",
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                "-e",
                str(PurePosixPath("/workspace") / path),
            ]
        )
        + "\n"
        for path in profile.install_paths
    )
    python_paths = ["/workspace", "/workspace/src"]
    for path in profile.install_paths:
        python_paths.extend(
            [
                str(PurePosixPath("/workspace") / path),
                str(PurePosixPath("/workspace") / path / "src"),
            ]
        )
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9+.-]*", name) for name in profile.system_packages):
        raise ValueError("Invalid system package name")
    system_packages = " ".join(dict.fromkeys(["git", "less", *profile.system_packages]))
    offline = offline_build_contexts(root)
    provision = (
        "RUN --mount=type=bind,from=debian,target=/packages,ro "
        "printf 'deb [trusted=yes] file:/packages ./\\n' > /tmp/offline.list "
        "&& rm -rf /var/lib/apt/lists/* "
        "&& apt-get -o Dir::Etc::sourcelist=/tmp/offline.list -o Dir::Etc::sourceparts=- update "
        "&& apt-get -o Dir::Etc::sourcelist=/tmp/offline.list -o Dir::Etc::sourceparts=- "
        f"install -y --no-upgrade --no-install-recommends {system_packages} "
        "&& rm -rf /var/lib/apt/lists/* /tmp/offline.list\n"
        if offline
        else f"RUN apt-get update && apt-get install -y --no-install-recommends {system_packages} "
        "&& rm -rf /var/lib/apt/lists/*\n"
    )
    install = ["python", "-m", "pip", "install"]
    mount = "--mount=type=bind,from=wheels,target=/wheels,ro " if offline else ""
    if offline:
        install.extend(["--no-index", "--find-links=/wheels"])
    index_script = (
        "from pathlib import Path; import html; "
        "wheels=Path('/opt/wheels'); index=Path('/opt/wheel-index'); "
        "names={p.name.split('-')[0].lower().replace('_','-') for p in wheels.glob('*.whl')}; "
        "[(index/name).mkdir(parents=True,exist_ok=True) for name in names]; "
        "[(index/name/'index.html').write_text(''.join('<a href=\"file://'+str(p)+'\">'+"
        "html.escape(p.name)+'</a>\\n' for p in wheels.glob('*.whl') "
        "if p.name.split('-')[0].lower().replace('_','-')==name)) for name in names]"
    )
    auxiliary_wheels = (
        "RUN --mount=type=bind,from=auxiliary_wheels,target=/auxiliary-wheels,ro "
        + json.dumps(
            [
                "python",
                "-c",
                "from pathlib import Path; import shutil; [shutil.copyfile(p,Path('/opt/wheels')/p.name) for p in Path('/auxiliary-wheels').glob('*.whl') if not (Path('/opt/wheels')/p.name).exists()]",
            ]
        )
        + "\n"
        if "auxiliary_wheels" in offline
        else ""
    )
    nested_packages = (
        "COPY --from=wheels *.whl /opt/wheels/\n"
        + auxiliary_wheels
        + "RUN "
        + json.dumps(["python", "-c", index_script])
        + "\n"
        + "ENV PIP_NO_INDEX=0 PIP_INDEX_URL=file:///opt/wheel-index PIP_EXTRA_INDEX_URL=\n"
        if offline
        else ""
    )
    conda_packages = (
        "COPY --from=conda runtime.tgz /tmp/conda-runtime.tgz\n"
        "RUN mkdir -p /job/channels && tar -xzf /tmp/conda-runtime.tgz -C /job "
        "&& rm /tmp/conda-runtime.tgz && mkdir -p /job/channels/pkgs "
        "&& ln -s /job/channel /job/channels/pkgs/main "
        "&& ln -s /job/channel /job/channels/conda-forge\n"
        "ENV PATH=/usr/local/bin:/job/conda/bin:${PATH} CONDA_EXE=/job/conda/bin/conda "
        "CONDA_OFFLINE=true CONDA_DEFAULT_CHANNELS=file:///job/channels/pkgs/main "
        "CONDA_CHANNEL_ALIAS=file:///job/channels CONDA_PKGS_DIRS=/tmp/conda-pkgs:/job/conda/pkgs "
        "CONDA_BLD_PATH=/tmp/conda-bld CONDA_ENVS_PATH=/tmp/conda-envs CONDA_SOLVER=classic\n"
        if "conda" in offline
        else ""
    )
    for name in profile.environment:
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name):
            raise ValueError("Invalid repository environment variable name")
    repository_environment = "".join(
        f"ENV {name}={json.dumps(value)}\n" for name, value in sorted(profile.environment.items())
    )
    record_sources = "from pathlib import Path; from stage import record_source_files; record_source_files(Path('/workspace'),Path('/opt/source-files.json'))"
    preserve_assets = "from pathlib import Path; from stage import preserve_derived_assets; preserve_derived_assets(Path('/workspace'),Path('/opt/source-files.json'),Path('/opt/base-build-assets.tgz'))"
    auxiliary_python = ""
    auxiliary_stage = ""
    if config.auxiliary_python_image:
        if "@sha256:" not in config.auxiliary_python_image:
            raise ValueError("Auxiliary Python image requires a pinned digest")
        auxiliary_stage = f"FROM {config.auxiliary_python_image} AS auxiliary_python\n"
        auxiliary_python = (
            "COPY --from=auxiliary_python /usr/local /opt/auxiliary-python\n"
            "ENV LD_LIBRARY_PATH=/opt/auxiliary-python/lib\n"
            "RUN find /opt/auxiliary-python/bin -maxdepth 1 -type f -name 'python3.*' "
            "-exec ln -s {} /usr/local/bin/ \\;\n"
        )
    dockerfile = (
        auxiliary_stage + f"FROM {base_digest}\n"
        f"{auxiliary_python}"
        "ENV PIP_DISABLE_PIP_VERSION_CHECK=1\n"
        f"{provision}"
        f"RUN {mount}{json.dumps([*install, *dependencies])}\n"
        f"{nested_packages}"
        f"{conda_packages}"
        "COPY stage.py /opt/stage.py\n"
        "COPY snapshot.tgz /tmp/snapshot.tgz\n"
        "RUN mkdir /workspace && tar -xzf /tmp/snapshot.tgz -C /workspace "
        "&& rm /tmp/snapshot.tgz\n"
        "RUN "
        + json.dumps(["python", "-c", "import sys;sys.path.insert(0,'/opt');" + record_sources])
        + "\n"
        f"{editable}"
        "RUN "
        + json.dumps(["python", "-c", "import sys;sys.path.insert(0,'/opt');" + preserve_assets])
        + "\n"
        f"ENV PYTHONPATH={':'.join(dict.fromkeys(python_paths))}\n"
        "RUN python -m pip freeze --all > /opt/install-lock.txt "
        "&& rm -rf /workspace /root/.cache\n"
        f"{repository_environment}"
        "ENV PYTHONDONTWRITEBYTECODE=1\n"
    )
    (context / "Dockerfile").write_text(dockerfile)
    recipe_hash = sha256(
        dockerfile
        + sha256((context / "stage.py").read_bytes())
        + candidate.snapshot_sha256
        + (sha256((root / "build-assets.json").read_bytes()) if offline else "")
    )
    tag = f"gemma4-data:{candidate.task_id.lower()}-{recipe_hash[:12]}"
    checkpoint = context / "image.json"
    if checkpoint.exists():
        record = json.loads(checkpoint.read_text())
        docker("image", "inspect", record["image_id"])
        if record["recipe_sha256"] != recipe_hash:
            raise ValueError("Build configuration changed after checkpoint")
        return record["image_id"], record["install_lock_sha256"]
    build_args = (
        [
            "--network=host",
            *[
                arg
                for name in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")
                if os.environ.get(name)
                for arg in ("--build-arg", name)
            ],
        ]
        if os.environ.get("GEMMA4_BUILD_HOST_PROXY") == "1"
        else []
    )
    if offline:
        build_args = [
            "--network=none",
            *[
                arg
                for key, directory in offline.items()
                for arg in ("--build-context", f"{key}={directory}")
            ],
        ]
    environment = os.environ.copy()
    if build_args:
        for name in ("HTTP_PROXY", "HTTPS_PROXY"):
            value = environment.get(name)
            if value and "://" not in value:
                environment[name] = "http://" + value
    result = subprocess.run(
        [
            "docker",
            "build",
            "--platform",
            config.platform,
            "--progress=plain",
            *build_args,
            "-t",
            tag,
            str(context),
        ],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
        env=environment,
    )
    (context / "build.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"environment_build_failed:{candidate.task_id}")
    image_id = json.loads(docker("image", "inspect", tag))[0]["Id"]
    lock = docker(
        "run",
        "--rm",
        "--network=none",
        "--platform",
        config.platform,
        image_id,
        "cat",
        "/opt/install-lock.txt",
    )
    (context / "install-lock.txt").write_text(lock)
    record = {
        "image_id": image_id,
        "tag": tag,
        "dockerfile_sha256": sha256(dockerfile),
        "recipe_sha256": recipe_hash,
        "install_lock_sha256": sha256(lock),
        "base_digest": base_digest,
    }
    write_json(checkpoint, record)
    return image_id, sha256(lock)


def execute_stage(
    candidate: Candidate,
    profile: Repository,
    root: Path,
    config: PipelineConfig,
    image_id: str,
    stage: str,
    repeat: int,
) -> StageResult:
    source = root / "candidates" / candidate.task_id
    output = source / "verification" / f"{stage}-{repeat}"
    output.mkdir(parents=True, exist_ok=True)
    # Docker user namespace remapping can give container root a different host UID.
    output.chmod(0o1777)
    checkpoint = output / "result.json"
    if checkpoint.exists():
        row = StageResult.model_validate_json(checkpoint.read_text())
        if sha256((output / "run.log").read_bytes()) != row.log_sha256:
            raise ValueError("Stage log changed")
        junit = output / "junit.xml"
        if (sha256(junit.read_bytes()) if junit.exists() else "") != row.junit_sha256:
            raise ValueError("Stage JUnit changed")
        return row
    started = time.monotonic()
    name = f"gemma4-verify-{sha256(str(root) + candidate.task_id)[:14]}-{stage}-{repeat}"
    args = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--platform",
        config.platform,
        "--cpus=2",
        f"--memory={config.memory_gib}g",
        "--pids-limit=256",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--tmpfs",
        f"/workspace:exec,size={config.workspace_megabytes}m",
        "--tmpfs",
        f"/tmp:exec,size={config.temporary_megabytes}m",
        "--tmpfs",
        "/root:size=16m",
        "-e",
        f"PYTHONHASHSEED={repeat}",
        "-v",
        f"{source}:/input:ro",
        "-v",
        f"{output}:/output",
        image_id,
        "python",
        "/opt/stage.py",
        stage,
        json.dumps(profile.pytest_args),
        json.dumps(profile.prepare_commands),
        json.dumps(profile.base_pytest_args),
    ]
    if config.runtime_user:
        args[2:2] = ["--user", config.runtime_user]
    if profile.services:
        args.append(json.dumps(profile.services))
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=config.timeout_seconds, check=False
        )
        log = result.stdout + result.stderr
        exit_code = result.returncode
    except subprocess.TimeoutExpired as error:
        docker("rm", "-f", name)
        partial = [
            value.decode(errors="replace") if isinstance(value, bytes) else value or ""
            for value in [error.stdout, error.stderr]
        ]
        log = "".join(partial) + "\n" + str(error)
        exit_code = 124
    (output / "run.log").write_text(log)
    junit = output / "junit.xml"
    try:
        tests = parse_junit(junit)
    except (ValueError, OSError, ElementParseError):
        tests = {}
    row = StageResult(
        stage=stage,
        repeat=repeat,
        exit_code=exit_code,
        tests=tests,
        log_sha256=sha256(log),
        junit_sha256=sha256(junit.read_bytes()) if junit.exists() else "",
        elapsed_seconds=time.monotonic() - started,
    )
    write_json(checkpoint, row.model_dump(mode="json"))
    return row


def verify_candidate(
    candidate: Candidate,
    profile: Repository,
    root: Path,
    config: PipelineConfig,
    base_digest: str,
    *,
    duplicate_reason: str | None,
    config_hash: str,
    code_hash: str,
    stop_unhealthy_base: bool = False,
    stop_invalid_first_repeat: bool = False,
) -> Verification:
    check_assets(candidate, root / "candidates" / candidate.task_id)
    stages, reasons, image_id, lock_hash, f2p, p2p = [], [], "", "", [], []
    try:
        if duplicate_reason:
            raise ValueError(duplicate_reason)
        image_id, lock_hash = build_image(candidate, profile, root, config, base_digest)
        for repeat in range(config.repeats):
            for stage in ("base", "test_only", "gold"):
                stages.append(
                    execute_stage(candidate, profile, root, config, image_id, stage, repeat)
                )
                if (
                    stop_unhealthy_base
                    and stage == "base"
                    and (stages[-1].exit_code != 0 or not stages[-1].tests)
                ):
                    raise RuntimeError("baseline_environment_unhealthy")
                if stop_invalid_first_repeat and repeat == 0:
                    current = stages[-1]
                    if stage == "test_only" and (
                        current.exit_code != 1 or "fail" not in current.tests.values()
                    ):
                        raise RuntimeError("first_repeat_has_no_functional_failure")
                    if stage == "gold" and (current.exit_code != 0 or not current.tests):
                        raise RuntimeError("first_repeat_gold_not_clean")
        reasons, f2p, p2p = acceptance(stages, config.repeats)
        changed_tests = {
            key for key in stages[-1].tests if key.split("::")[0] in candidate.test_paths
        }
        if not changed_tests or not set(f2p) & changed_tests:
            reasons.append("fail_to_pass_not_in_withheld_test_paths")
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        reasons = [str(error)]
    record = Verification(
        task_id=candidate.task_id,
        status="quarantine" if reasons else "accepted",
        reasons=reasons,
        image_id=image_id,
        base_image_digest=base_digest,
        platform=config.platform,
        install_lock_sha256=lock_hash,
        config_sha256=config_hash,
        candidate_sha256=sha256(candidate.model_dump_json()),
        implementation_sha256=code_hash,
        stages=stages,
        required_f2p=f2p,
        required_p2p=p2p,
        compatibility="quarantine" if reasons else "native_valid",
    )
    write_json(
        root / "candidates" / candidate.task_id / "verification.json",
        record.model_dump(mode="json"),
    )
    return record


def verify(config: PipelineConfig, root: Path, *, limit: int, workers: int = 1) -> dict[str, Any]:
    if not 1 <= workers <= 8 or limit < 1:
        raise ValueError("Verification requires 1..8 workers and a positive limit")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "verifier.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another verifier owns this output") from None
        return verify_run(config, root, limit=limit, workers=workers)


def verify_run(config: PipelineConfig, root: Path, *, limit: int, workers: int) -> dict[str, Any]:
    config_hash = freeze(config, root)
    code_hash = implementation_hash()
    source_copy = root / "implementation" / code_hash / "src/gemma4_agent/data_pipeline"
    source_copy.mkdir(parents=True, exist_ok=True)
    for path in Path(__file__).parent.glob("*.py"):
        target = source_copy / path.name
        if target.exists() and target.read_bytes() != path.read_bytes():
            raise ValueError("Implementation snapshot changed")
        shutil.copyfile(path, target)
    candidates = load_candidates(root)
    ordered = []
    grouped = {
        repo: [c for c in candidates if c.repo == repo]
        for repo in sorted({c.repo for c in candidates})
    }
    while any(grouped.values()):
        for rows in grouped.values():
            if rows:
                ordered.append(rows.pop(0))
    candidates = ordered
    duplicates = excluded_duplicates(candidates, config.fuzzy_threshold)
    write_json(root / "duplicate-exclusions.json", duplicates)
    base_digest = pinned_base(config, root)
    profiles = {profile.repo: profile for profile in config.repositories}
    offline_build_contexts(root)
    jobs = []
    for candidate in candidates:
        if candidate.pool != "external_dev":
            raise ValueError("Held-out verification requires a separately authorized audit")
        path = root / "candidates" / candidate.task_id / "verification.json"
        if path.exists():
            prior = Verification.model_validate_json(path.read_text())
            if prior.config_sha256 != config_hash or prior.candidate_sha256 != sha256(
                candidate.model_dump_json()
            ):
                raise ValueError(
                    "Verification inputs changed; preserve prior evidence and use a new run"
                )
            continue
        if len(jobs) < limit:
            jobs.append(candidate)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                verify_candidate,
                candidate,
                profiles[candidate.repo],
                root,
                config,
                base_digest,
                duplicate_reason=duplicates.get(candidate.task_id),
                config_hash=config_hash,
                code_hash=code_hash,
            )
            for candidate in jobs
        ]
        for future in as_completed(futures):
            record = future.result()
            print(
                json.dumps(
                    {
                        "task_id": record.task_id,
                        "status": record.status,
                        "reasons": record.reasons,
                        "f2p": len(record.required_f2p),
                        "p2p": len(record.required_p2p),
                    }
                ),
                flush=True,
            )
    records = [
        Verification.model_validate_json(p.read_text())
        for p in sorted((root / "candidates").glob("*/verification.json"))
    ]
    report = {
        "planned_candidates": len(candidates),
        "remaining": len(candidates) - len(records),
        "workers": workers,
        "verified_candidates": len(records),
        "execution_accepted": sum(r.status == "accepted" for r in records),
        "quarantined": sum(r.status == "quarantine" for r in records),
        "human_review_required_before_training": True,
        "reasons": {r.task_id: r.reasons for r in records if r.reasons},
        "elapsed_stage_seconds": sum(s.elapsed_seconds for r in records for s in r.stages),
        "config_sha256": config_hash,
    }
    write_json(root / "verification-report.json", report)
    return report
