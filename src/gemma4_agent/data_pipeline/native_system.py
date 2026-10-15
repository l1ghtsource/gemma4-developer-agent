import json
import os
import re
import shutil
from pathlib import Path, PurePosixPath

from gemma4_agent.data_pipeline.models import sha256, write_json
from gemma4_agent.data_pipeline.package_builder import isolated_package_command


def clone_available_debian_repository(source: Path, target: Path) -> int:
    if (target / "Packages").exists():
        raise ValueError("Use a new directory for a corrected Debian repository")
    target.mkdir(parents=True, exist_ok=True)
    entries = []
    for entry in (source / "Packages").read_text().split("\n\n"):
        fields = dict(
            line.split(": ", 1)
            for line in entry.splitlines()
            if ": " in line and not line[0].isspace()
        )
        filename = fields.get("Filename", "")
        path = PurePosixPath(filename)
        if not filename or path.is_absolute() or ".." in path.parts:
            continue
        original = source / filename
        if not original.is_file():
            continue
        if not original.resolve().is_relative_to(source.resolve()):
            raise ValueError("Debian package escapes its repository")
        if sha256(original.read_bytes()) != fields.get("SHA256"):
            raise ValueError("Cached Debian package differs from its index")
        destination = target / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            os.link(original, destination)
        entries.append(entry)
    if not entries:
        raise ValueError("No verified Debian packages are available")
    (target / "Packages").write_text("\n\n".join(entries) + "\n\n")
    write_json(
        target / "complete.json",
        {
            "source_index_sha256": sha256((source / "Packages").read_bytes()),
            "available_packages": len(entries),
            "index_sha256": sha256((target / "Packages").read_bytes()),
        },
    )
    return len(entries)


def prepare_debian_repository(
    target: Path, *, image: str, suite: str, proxy: str, packages: list[str] | None = None
) -> None:
    if suite not in {"bookworm", "trixie"}:
        raise ValueError("Unsupported native Debian suite")
    packages = sorted({"git", "less", *(packages or [])})
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9+.-]*", name) for name in packages):
        raise ValueError("Invalid system package name")
    if (target / "complete.json").exists():
        receipt = json.loads((target / "complete.json").read_text())
        if receipt.get("suite") != suite or receipt.get("image") != image:
            raise ValueError("Cached system packages belong to a different native image")
        if not set(packages) <= set(receipt.get("packages", ["git", "less"])):
            raise ValueError("Use a new directory for additional system packages")
        for name, digest in receipt["files"].items():
            path = target / name
            if (
                not path.resolve().is_relative_to(target.resolve())
                or sha256(path.read_bytes()) != digest
            ):
                raise ValueError("Cached system package assets changed")
        return
    for name in [
        "cache",
        "cache/archives",
        "cache/archives/partial",
        "state",
        "state/lists",
        "state/lists/partial",
    ]:
        directory = target / name
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o1777)
    sources = "\n".join(
        f"deb [signed-by=/usr/share/keyrings/debian-archive-keyring.gpg] https://deb.debian.org/{channel} {release} main"
        for channel, release in [("debian", suite), ("debian-security", suite + "-security")]
    )
    (target / "sources.list").write_text(sources + "\n")
    options = [
        "-o",
        "Dir::State=/job/state",
        "-o",
        "Dir::State::status=/var/lib/dpkg/status",
        "-o",
        "Dir::Cache=/job/cache",
        "-o",
        "Dir::Etc::sourcelist=/job/sources.list",
        "-o",
        "Dir::Etc::sourceparts=-",
        "-o",
        "Debug::NoLocking=true",
        "-o",
        "APT::Sandbox::User=root",
        "-o",
        "Acquire::https::Proxy=" + proxy,
    ]
    script = (
        "import pathlib,subprocess,shutil\n"
        + "options="
        + repr(options)
        + "\n"
        + "subprocess.run(['apt-get',*options,'update'],check=True)\n"
        + "subprocess.run(['apt-get',*options,'--download-only','--no-upgrade','--no-install-recommends','-y','install',*"
        + repr(packages)
        + "],check=True)\n"
        + "root=pathlib.Path('/job')\nentries=[]\n"
        + "for package in sorted((root/'cache/archives').glob('*.deb')):\n"
        + " destination=root/package.name\n shutil.copyfile(package,destination)\n"
        + " fields=subprocess.check_output(['dpkg-deb','-f',str(destination)],text=True)\n"
        + " import hashlib\n digest=hashlib.sha256(destination.read_bytes()).hexdigest()\n"
        + " entries.append(fields.rstrip()+'\\nFilename: ./'+destination.name+'\\nSize: '+str(destination.stat().st_size)+'\\nSHA256: '+digest)\n"
        + "(root/'Packages').write_text('\\n\\n'.join(entries)+'\\n\\n')\n"
    )
    result = isolated_package_command(
        image, proxy, target, ["-c", script], python=True, timeout_seconds=1800
    )
    (target / "prepare.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("native_debian_preparation_failed:" + result.stderr[-1800:])
    if not list(target.glob("*.deb")):
        raise ValueError("Debian preparation did not download a required system package")
    write_json(
        target / "complete.json",
        {
            "suite": suite,
            "image": image,
            "packages": packages,
            "files": {
                p.name: sha256(p.read_bytes()) for p in [target / "Packages", *target.glob("*.deb")]
            },
        },
    )
    shutil.rmtree(target / "cache", ignore_errors=True)
    shutil.rmtree(target / "state", ignore_errors=True)
