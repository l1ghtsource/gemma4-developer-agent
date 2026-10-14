import json
import shutil
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import parse_wheel_filename

from gemma4_agent.data_pipeline.models import sha256, write_json
from gemma4_agent.data_pipeline.package_builder import isolated_package_command
from gemma4_agent.data_pipeline.package_index import PYTORCH_PACKAGES


def has_source_requirements(requirements: list[str]) -> bool:
    return any(
        value.startswith(("./", "https://", "git+https://", "--find-links=")) or " @ " in value
        for value in requirements
    )


def has_local_requirements(requirements: list[str]) -> bool:
    return any(
        value.startswith("./") or " @ file:///tmp/repository/" in value for value in requirements
    )


def build_source_wheelhouse(
    root: Path,
    requirements: list[str],
    *,
    snapshot: Path | None,
    image: str,
    proxy: str,
    python_version: str,
) -> tuple[Path, list[str]]:
    root.mkdir(parents=True, exist_ok=True)
    built = root / "built"
    built.mkdir(exist_ok=True)
    built.chmod(0o1777)
    links = [value.split("=", 1)[1] for value in requirements if value.startswith("--find-links=")]
    source_requirements = [
        "/tmp/repository/" + value[2:] if value.startswith("./") else value
        for value in requirements
        if not value.startswith("--find-links=")
    ]
    (root / "source.in").write_text("\n".join(source_requirements) + "\n")
    names = set()
    named = True
    for value in source_requirements:
        try:
            names.add(Requirement(value).name.lower())
        except InvalidRequirement:
            named = False
    cpu = bool(names & PYTORCH_PACKAGES)
    request = "/job/source.in"
    if cpu:
        if not named:
            raise ValueError("Source PyTorch environments require named source dependencies")
        (root / "pyproject.toml").write_text(
            '[project]\nname="miner-source-environment"\nversion="0.0.0"\n'
            + 'requires-python=">='
            + python_version
            + '"\ndependencies='
            + json.dumps(source_requirements)
            + "\n[tool.uv.sources]\n"
            + "".join(f'{name}={{index="pytorch-cpu"}}\n' for name in sorted(PYTORCH_PACKAGES))
            + '\n[[tool.uv.index]]\nname="pytorch-cpu"\nurl="https://download.pytorch.org/whl/cpu"\nexplicit=true\n'
        )
        request = "/job/pyproject.toml"
    wheel_command = [
        "python",
        "-m",
        "pip",
        "wheel",
        "--no-deps",
        "--wheel-dir",
        "/job/built",
        "--requirement",
        "/job/remaining.lock",
    ]
    if cpu:
        wheel_command += ["--extra-index-url", "https://download.pytorch.org/whl/cpu"]
    wheel_command += [arg for link in links for arg in ("--find-links", link)]
    input_hash = sha256(
        json.dumps(
            [
                requirements,
                image,
                python_version,
                sha256(snapshot.read_bytes()) if snapshot else None,
            ]
        )
    )
    cache_script = Path(__file__).with_name("package_cache.py").read_text()
    # Repository metadata executes only inside the pinned Linux package builder.
    script = (
        cache_script + "\nimport pathlib,subprocess,tarfile,hashlib,json\n"
        "snapshot=pathlib.Path('/source/snapshot.tgz')\n"
        "if snapshot.exists():\n"
        " pathlib.Path('/tmp/repository').mkdir()\n"
        " with tarfile.open(snapshot) as archive: archive.extractall('/tmp/repository',filter='data')\n"
        "root=pathlib.Path('/job')\nmarker=root/'source-lock-input.json'\n"
        "expected=" + repr(input_hash) + "\n"
        "try: cached=json.loads(marker.read_text()) if marker.exists() else {}\n"
        "except (ValueError,OSError): cached={}\n"
        "lock=root/'source.lock'\n"
        "ready=lock.exists() and cached.get('input_sha256')==expected and cached.get('lock_sha256')==hashlib.sha256(lock.read_bytes()).hexdigest()\n"
        "if not ready:\n"
        " subprocess.run(['/tools/uv','pip','compile','--no-config','--no-header','--no-annotate',"
        "'--python-version',"
        + repr(python_version)
        + ",'--output-file','/job/source.lock',"
        + repr(request)
        + ",*"
        + repr([arg for link in links for arg in ("--find-links", link)])
        + "],check=True)\n"
        + " temporary=root/'source-lock-input.tmp'\n temporary.write_text(json.dumps({'input_sha256':expected,'lock_sha256':hashlib.sha256(lock.read_bytes()).hexdigest()}))\n temporary.replace(marker)\n"
        + "if partition_source_lock(root):\n subprocess.run("
        + repr(wheel_command)
        + ",check=True)\n"
        + "import shutil\nfor cache in ('pip-cache','uv-cache'): shutil.rmtree(root/cache,ignore_errors=True)\n"
    )
    result = isolated_package_command(
        image, proxy, root, ["-c", script], python=True, snapshot=snapshot
    )
    (root / "source-build.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("isolated_source_dependencies_failed:" + result.stderr[-2500:])
    wheels = sorted(built.glob("*.whl"))
    if not wheels:
        raise ValueError("Source dependency build produced no wheels")
    if sum(wheel.stat().st_size for wheel in wheels) > 8 * 1024**3:
        raise ValueError("Source environment exceeds 8 GiB; a specific profile is required")
    install = []
    files = {}
    for wheel in wheels:
        name, version, _, _ = parse_wheel_filename(wheel.name)
        install.append(f"{name}=={version}")
        target = root / wheel.name
        if not target.exists():
            shutil.copyfile(wheel, target)
        files[wheel.name] = sha256(target.read_bytes())
    if len(install) != len({value.split("==")[0] for value in install}):
        raise ValueError("Source dependency build produced multiple versions of a package")
    record = {
        "files": files,
        "install": sorted(install),
        "requirements": requirements,
        "source_lock_sha256": sha256((root / "source.lock").read_bytes()),
        "snapshot_sha256": sha256(snapshot.read_bytes()) if snapshot is not None else None,
        "builder_image": image,
        "python_version": python_version,
    }
    write_json(root / "complete.json", record)
    shutil.rmtree(built)
    shutil.rmtree(root / "partial-wheels", ignore_errors=True)
    return root, sorted(install)
