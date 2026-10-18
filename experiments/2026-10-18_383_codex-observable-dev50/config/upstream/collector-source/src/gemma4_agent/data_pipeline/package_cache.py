import importlib
import json
import platform
import shutil
import zipfile
from email.parser import Parser
from pathlib import Path

try:
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.tags import sys_tags
    from packaging.utils import canonicalize_name, parse_wheel_filename
except ImportError:
    requirements = importlib.import_module("pip._vendor.packaging.requirements")
    InvalidRequirement = requirements.InvalidRequirement
    Requirement = requirements.Requirement
    SpecifierSet = importlib.import_module("pip._vendor.packaging.specifiers").SpecifierSet
    sys_tags = importlib.import_module("pip._vendor.packaging.tags").sys_tags
    utilities = importlib.import_module("pip._vendor.packaging.utils")
    canonicalize_name = utilities.canonicalize_name
    parse_wheel_filename = utilities.parse_wheel_filename


def retain_source_wheels(root: Path) -> None:
    cache = root / "partial-wheels"
    cache.mkdir(exist_ok=True)
    cache.chmod(0o1777)
    for wheel in (root / "built").glob("*.whl"):
        if zipfile.is_zipfile(wheel):
            wheel.replace(cache / wheel.name)


def partition_source_lock(root: Path) -> int:
    built = root / "built"
    built.mkdir(exist_ok=True)
    supported = set(sys_tags())
    remaining = []
    reused = []
    for line in (root / "source.lock").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            remaining.append(line)
            continue
        if requirement.marker and not requirement.marker.evaluate():
            continue
        if requirement.url:
            remaining.append(line)
            continue
        pins = list(requirement.specifier)
        if len(pins) != 1 or pins[0].operator not in {"==", "==="} or "*" in pins[0].version:
            remaining.append(line)
            continue
        selected = None
        for wheel in sorted((root / "partial-wheels").glob("*.whl")):
            try:
                name, version, _, tags = parse_wheel_filename(wheel.name)
                if (
                    canonicalize_name(requirement.name) != name
                    or version not in requirement.specifier
                    or not supported.intersection(tags)
                ):
                    continue
                with zipfile.ZipFile(wheel) as archive:
                    files = [
                        name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
                    ]
                    if len(files) != 1:
                        continue
                    metadata = Parser().parsestr(archive.read(files[0]).decode())
                if (
                    canonicalize_name(metadata.get("Name", "")) != name
                    or metadata.get("Version") != str(version)
                    or platform.python_version()
                    not in SpecifierSet(metadata.get("Requires-Python", ""))
                ):
                    continue
                selected = wheel
                break
            except (ValueError, OSError, zipfile.BadZipFile):
                continue
        if selected is None:
            remaining.append(line)
        else:
            shutil.copyfile(selected, built / selected.name)
            reused.append(selected.name)
    (root / "remaining.lock").write_text("\n".join(remaining) + "\n")
    (root / "cache-reuse.json").write_text(
        json.dumps({"reused": reused, "remaining": remaining}, indent=2)
    )
    return len(remaining)
