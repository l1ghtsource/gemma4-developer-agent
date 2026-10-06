import gzip
import io
import re
import subprocess
import tarfile
from pathlib import Path

from gemma4_agent.data_pipeline.models import sha256
from gemma4_agent.data_pipeline.quality import Quarantine


def command(args: list[str], *, cwd: Path | None = None, timeout: int = 120) -> str:
    result = subprocess.run(
        args, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
    )
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed ({result.returncode}): {result.stderr[-1200:]}")
    return result.stdout


def git(repo: Path, *args: str) -> str:
    return command(["git", "-C", str(repo), *args])


def fetch_fix(cache: Path, repo: str, fix: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", fix):
        raise Quarantine("invalid_commit_sha")
    path = cache / repo.replace("/", "__")
    if not path.exists():
        path.mkdir(parents=True)
        git(path, "init", "--bare", "--quiet")
        git(path, "remote", "add", "origin", f"https://github.com/{repo}.git")
    try:
        git(path, "cat-file", "-e", fix)
        shallow = path / "shallow"
        if shallow.exists() and fix in shallow.read_text().splitlines():
            git(path, "fetch", "--depth=2", "origin", fix)
    except RuntimeError:
        git(path, "fetch", "--depth=2", "origin", fix)
    return path


def resolve_base(cache: Path, fix: str, pr_commits: list[str]) -> str:
    parents = git(cache, "show", "-s", "--format=%P", fix).strip().split()
    if not parents or len(parents) > 2:
        raise Quarantine("ambiguous_merge_parent")
    if len(parents) == 1 and len(pr_commits) > 1 and fix in pr_commits:
        raise Quarantine("rebased_multicommit_pr")
    return parents[0]


def deterministic_archive(checkout: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path in sorted(checkout.rglob("*")):
            relative = path.relative_to(checkout).as_posix()
            if relative.startswith((".git/logs", ".git/hooks")) or relative in {
                ".git/FETCH_HEAD",
                ".git/ORIG_HEAD",
            }:
                continue
            if path.is_symlink() and (
                path.readlink().is_absolute()
                or not path.resolve().is_relative_to(checkout.resolve())
            ):
                raise Quarantine("snapshot_symlink_escape")
            info = archive.gettarinfo(str(path), arcname=relative)
            info.mtime = 315532800
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if path.is_dir() or info.mode & 0o111 else 0o644
            if path.is_file() and not path.is_symlink():
                with path.open("rb") as source:
                    archive.addfile(info, source)
            else:
                archive.addfile(info)
    destination.write_bytes(gzip.compress(buffer.getvalue(), mtime=0))


def build_snapshot(cache: Path, base: str, destination: Path) -> tuple[str, str]:
    checkout = destination.parent / "checkout"
    if not checkout.exists():
        checkout.mkdir()
        git(checkout, "init", "--quiet")
        git(checkout, "fetch", "--depth=1", f"file://{cache.resolve()}", base)
        git(checkout, "checkout", "--detach", "--quiet", base)
    if git(checkout, "rev-parse", "HEAD").strip() != base:
        raise ValueError("Snapshot checkpoint does not match base")
    if git(checkout, "rev-list", "--count", "HEAD").strip() != "1":
        raise ValueError("Snapshot contains non-base history")
    objects = git(
        checkout, "cat-file", "--batch-all-objects", "--batch-check=%(objecttype) %(objectname)"
    )
    if [line for line in objects.splitlines() if line.startswith("commit ")] != [f"commit {base}"]:
        raise Quarantine("snapshot_contains_other_commit_objects")
    tracked = git(checkout, "ls-files", "--stage")
    if any(line.startswith("160000") for line in tracked.splitlines()):
        raise Quarantine("submodule")
    for name in git(checkout, "ls-files", "-z").split("\0"):
        path = checkout / name
        if name and path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                if stream.read(130).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise Quarantine("unhydrated_lfs_pointer")
    licenses = [
        path
        for path in checkout.iterdir()
        if path.is_file() and path.name.lower().startswith(("license", "copying"))
    ]
    if not licenses:
        raise Quarantine("missing_license_at_base")
    license_text = "\n".join(path.read_text() for path in sorted(licenses))
    deterministic_archive(checkout, destination)
    return sha256(destination.read_bytes()), sha256(license_text)
