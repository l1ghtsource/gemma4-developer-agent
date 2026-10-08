import fcntl
import gzip
import hashlib
import json
import os
import re
import signal
import subprocess
import tarfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path

from gemma4_agent.data_pipeline.activity import activity
from gemma4_agent.data_pipeline.github import GitHubUnavailable
from gemma4_agent.data_pipeline.models import sha256
from gemma4_agent.data_pipeline.quality import Quarantine


def command(
    args: list[str],
    *,
    cwd: Path | None = None,
    timeout: float = 120,
    env: dict[str, str] | None = None,
    progress: Callable[[], int] | None = None,
    max_timeout: float | None = None,
) -> str:
    deadline = time.monotonic() + (max_timeout if max_timeout is not None else timeout)
    transferred = progress() if progress is not None else 0
    with subprocess.Popen(
        args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    ) as process:
        while True:
            try:
                stdout, stderr = process.communicate(
                    timeout=min(timeout, max(0, deadline - time.monotonic()))
                )
                break
            except subprocess.TimeoutExpired:
                current = progress() if progress is not None else transferred
                if current > transferred and time.monotonic() < deadline:
                    transferred = current
                    timeout = min(timeout, 60)
                    continue
                try:
                    kill_descendants(process.pid)
                finally:
                    process.kill()
                    process.communicate()
                raise
        if process.returncode:
            raise RuntimeError(f"{args[0]} failed ({process.returncode}): {stderr[-1200:]}")
        return stdout


def temporary_pack_files(repo: Path) -> set[Path]:
    return set((git_directory(repo) / "objects/pack").glob("tmp_pack_*"))


def git_directory(repo: Path) -> Path:
    return repo / ".git" if (repo / ".git").is_dir() else repo


def temporary_pack_bytes(repo: Path) -> int:
    total = 0
    for path in temporary_pack_files(repo):
        with suppress(FileNotFoundError):
            total += path.stat().st_size
    return total


@contextmanager
def fetch_guard(repo: Path, args: tuple[str, ...]) -> Iterator[None]:
    directory = git_directory(repo)
    locks = {directory / name for name in ("shallow.lock", "FETCH_HEAD.lock", "packed-refs.lock")}
    for arg in args:
        destination = arg.split(":", 1)[-1]
        if destination.startswith("refs/") and ".." not in Path(destination).parts:
            locks.add(directory / (destination + ".lock"))
    with (directory / "miner-fetch.lease").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GitHubUnavailable("Another fetch owns this Git cache", kind="transient") from None
        preexisting = {path for path in locks if path.exists()}
        packs = temporary_pack_files(repo)
        try:
            yield
        except (RuntimeError, subprocess.TimeoutExpired):
            # command() has reaped the fetch and killed helpers after a timeout.
            for path in (locks - preexisting) | (temporary_pack_files(repo) - packs):
                with suppress(FileNotFoundError):
                    path.unlink()
            raise


def kill_descendants(parent: int) -> None:
    listing = subprocess.run(
        ["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, check=True, timeout=5
    )
    children: dict[int, list[int]] = {}
    for row in listing.stdout.splitlines():
        pid, ppid = map(int, row.split())
        children.setdefault(ppid, []).append(pid)
    pending = [parent]
    descendants: list[int] = []
    while pending:
        pid = pending.pop()
        descendants.extend(children.get(pid, []))
        pending.extend(children.get(pid, []))
    for pid in reversed(descendants):
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def git_environment(repo: Path) -> dict[str, str] | None:
    configured = os.environ.get("GEMMA4_GIT_PROXIES")
    if not configured:
        return None
    proxies = json.loads(configured)
    if (
        not isinstance(proxies, list)
        or not proxies
        or not all(isinstance(p, str) and p for p in proxies)
    ):
        raise ValueError("GEMMA4_GIT_PROXIES must contain a nonempty JSON list of proxy URLs")
    index = int(hashlib.sha256(repo.name.encode()).hexdigest()[:8], 16) % len(proxies)
    environment = os.environ.copy()
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        environment[key] = proxies[index]
    return environment


def git(repo: Path, *args: str) -> str:
    fetching = bool(args and args[0] == "fetch")
    try:
        with fetch_guard(repo, args) if fetching else nullcontext():
            return command(
                [
                    "git",
                    "-c",
                    "fetch.fsckObjects=true",
                    "-c",
                    "http.lowSpeedLimit=1024",
                    "-c",
                    "http.lowSpeedTime=30",
                    "-C",
                    str(repo),
                    *args,
                ],
                timeout=600 if fetching else 120,
                env=git_environment(repo),
                progress=(lambda: temporary_pack_bytes(repo)) if fetching else None,
                max_timeout=1800 if fetching else None,
            )
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        if args and args[0] == "fetch":
            reason = "git_fetch_failed"
            if isinstance(error, subprocess.TimeoutExpired):
                reason = "git_fetch_timeout"
            elif "Operation too slow" in str(error):
                reason = "git_fetch_slow_transfer"
            elif "lock" in str(error).lower():
                reason = "git_fetch_cache_lock"
            activity.failed(reason)
            if any(
                value in str(error)
                for value in ("couldn't find remote ref", "not our ref", "unadvertised object")
            ):
                raise Quarantine("unavailable_commit") from error
            raise GitHubUnavailable("Git fetch failed; retry task", kind="transient") from error
        raise


def fetch_fix(cache: Path, repo: str, fix: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", fix):
        raise Quarantine("invalid_commit_sha")
    path = cache / repo.replace("/", "__")
    if not (path / "HEAD").exists():
        path.mkdir(parents=True, exist_ok=True)
        git(path, "init", "--bare", "--quiet")
        git(path, "remote", "add", "origin", f"https://github.com/{repo}.git")
    previous = path / "FETCH_HEAD"
    if previous.exists():
        for line in previous.read_text().splitlines():
            commit = line.split("\t", 1)[0]
            if re.fullmatch(r"[0-9a-f]{40}", commit):
                try:
                    git(path, "cat-file", "-e", f"{commit}^{{commit}}")
                except RuntimeError:
                    continue
                git(path, "update-ref", f"refs/miner/fixes/{commit}", commit)
    target = f"{fix}:refs/miner/fixes/{fix}"
    try:
        validate_fix_trees(path, fix)
    except RuntimeError:
        with activity.phase("git_wait"):
            activity.downloads.acquire()
        try:
            with activity.phase("git_fetch"):
                git(path, "fetch", "--depth=2", "origin", target)
                try:
                    validate_fix_trees(path, fix)
                except RuntimeError:
                    # Repair missing nested trees only after ordinary negotiation fails.
                    git(path, "fetch", "--refetch", "--depth=2", "origin", target)
                    validate_fix_trees(path, fix)
        finally:
            activity.downloads.release()
    else:
        with activity.phase("git_cache_hit"):
            git(path, "update-ref", f"refs/miner/fixes/{fix}", fix)
        return path
    git(path, "update-ref", f"refs/miner/fixes/{fix}", fix)
    return path


def commit_parents(cache: Path, fix: str) -> list[str]:
    header = git(cache, "cat-file", "-p", fix).split("\n\n", 1)[0]
    return [
        line.removeprefix("parent ") for line in header.splitlines() if line.startswith("parent ")
    ]


def validate_fix_trees(cache: Path, fix: str) -> None:
    for commit in [fix, *commit_parents(cache, fix)]:
        git(cache, "cat-file", "-e", f"{commit}^{{tree}}")
        git(cache, "ls-tree", "-r", "--name-only", commit)


def resolve_base(cache: Path, fix: str, pr_commits: list[str]) -> str:
    parents = commit_parents(cache, fix)
    if not parents or len(parents) > 2:
        raise Quarantine("ambiguous_merge_parent")
    if len(parents) == 1 and len(pr_commits) > 1 and fix in pr_commits:
        raise Quarantine("rebased_multicommit_pr")
    return parents[0]


def deterministic_archive(checkout: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        destination.open("wb") as output,
        gzip.GzipFile(
            filename="", fileobj=output, mode="wb", compresslevel=1, mtime=0
        ) as compressed,
        tarfile.open(fileobj=compressed, mode="w|") as archive,
    ):
        for path in sorted(checkout.rglob("*")):
            relative = path.relative_to(checkout).as_posix()
            if relative.startswith((".git/logs", ".git/hooks")) or relative in {
                ".git/FETCH_HEAD",
                ".git/ORIG_HEAD",
                ".git/miner-fetch.lease",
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


def build_snapshot(cache: Path, base: str, destination: Path) -> tuple[str, str]:
    checkout = destination.parent / "checkout"
    if not (checkout / ".git").exists():
        checkout.mkdir(exist_ok=True)
        git(checkout, "init", "--quiet")
    try:
        head = git(checkout, "rev-parse", "HEAD").strip()
    except RuntimeError:
        git(checkout, "fetch", "--depth=1", f"file://{cache.resolve()}", base)
        git(checkout, "checkout", "--detach", "--quiet", base)
        head = git(checkout, "rev-parse", "HEAD").strip()
    if head != base:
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
    digest = hashlib.sha256()
    with destination.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest(), sha256(license_text)
