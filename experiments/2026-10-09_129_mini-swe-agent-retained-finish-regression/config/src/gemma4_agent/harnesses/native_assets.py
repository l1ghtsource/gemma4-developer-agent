import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path

import httpx
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def install_console_scripts(
    python: Path, target: Path, names: list[str], *, site: Path | None = None
) -> dict[str, str]:
    """Regenerate native entry points with the Linux worker interpreter after payload transfer."""
    available = (
        importlib.metadata.EntryPoints(
            entry
            for distribution in importlib.metadata.distributions(path=[str(site)])
            for entry in distribution.entry_points
            if entry.group == "console_scripts"
        )
        if site is not None
        else importlib.metadata.entry_points(group="console_scripts")
    )
    target.mkdir()
    selected = {}
    for name in names:
        entries = list(available.select(name=name))
        if len(entries) != 1:
            raise ValueError(f"Expected one installed native console entry point: {name}")
        entry = entries[0]
        if entry.extras:
            raise ValueError(f"Native console entry point extras need resolution: {name}")
        destination = target / name
        destination.write_text(
            f"#!{python}\n"
            "import importlib,sys\n"
            + (f"sys.path.insert(0,{str(site)!r})\n" if site is not None else "")
            + f"function=importlib.import_module({entry.module!r})\n"
            f"for attribute in {entry.attr!r}.split('.'):\n"
            "    function=getattr(function,attribute)\n"
            "sys.exit(function())\n"
        )
        destination.chmod(0o755)
        selected[name] = entry.value
    return selected


def assemble_server_site(source: Path, target: Path) -> dict[str, str]:
    """Copy the locked SWE-ReX server dependency closure without changing task packages."""
    if target.exists():
        raise FileExistsError(target)
    distributions = {
        canonicalize_name(distribution.metadata["Name"]): distribution
        for distribution in importlib.metadata.distributions(path=[str(source)])
    }
    environment: dict[str, str] = {
        key: str(value) for key, value in default_environment().items()
    } | {
        "python_version": "3.12",
        "python_full_version": "3.12.15",
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "extra": "",
    }
    pending = ["swe-rex"]
    selected: dict[str, str] = {}
    files: set[Path] = set()
    while pending:
        name = canonicalize_name(pending.pop())
        if name in selected:
            continue
        distribution = distributions[name]
        selected[name] = distribution.version
        for raw in distribution.requires or []:
            requirement = Requirement(raw)
            if requirement.marker and not requirement.marker.evaluate(environment):
                continue
            if requirement.extras:
                raise ValueError(f"Server dependency extras need explicit resolution: {raw}")
            pending.append(requirement.name)
        for file in distribution.files or []:
            path = Path(str(distribution.locate_file(file)))
            if path.resolve().is_relative_to(source.resolve()) and path.is_file():
                files.add(path)
    target.mkdir(parents=True)
    for path in sorted(files):
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    (target.parent / "rex-server-packages.json").write_text(
        json.dumps(selected, indent=2, sort_keys=True) + "\n"
    )
    return selected


def fetch_tool_wheels(target: Path) -> list[dict[str, str]]:
    """Fetch the pinned Linux wheels required by the unchanged upstream editor install script."""
    target.mkdir(parents=True, exist_ok=True)
    records = []
    with httpx.Client(timeout=90, follow_redirects=True, trust_env=False) as client:
        for name, version in (("tree-sitter", "0.21.3"), ("tree-sitter-languages", "1.10.2")):
            response = client.get(f"https://pypi.org/pypi/{name}/{version}/json")
            response.raise_for_status()
            files = [
                item
                for item in response.json()["urls"]
                if "cp312" in item["filename"]
                and "manylinux" in item["filename"]
                and "x86_64" in item["filename"]
            ]
            if len(files) != 1:
                raise ValueError(f"Expected one pinned Linux/Python3.12 editor wheel: {name}")
            wheel = files[0]
            content = client.get(wheel["url"])
            content.raise_for_status()
            digest = hashlib.sha256(content.content).hexdigest()
            if digest != wheel["digests"]["sha256"]:
                raise ValueError("Editor wheel hash differs from PyPI metadata")
            (target / wheel["filename"]).write_bytes(content.content)
            records.append(
                {
                    "name": name,
                    "version": version,
                    "filename": wheel["filename"],
                    "sha256": digest,
                    "url": wheel["url"],
                }
            )
    (target / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    return records
