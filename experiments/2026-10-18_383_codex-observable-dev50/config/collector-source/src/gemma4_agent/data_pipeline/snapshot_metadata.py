import json
import tarfile
from pathlib import Path, PurePosixPath

from gemma4_agent.data_pipeline.models import sha256, write_json


def snapshot_metadata(
    snapshot: Path, expected_sha256: str, cache: Path | None = None
) -> tuple[dict[str, str], set[str]]:
    stat = snapshot.stat()
    fingerprint = sha256(
        json.dumps(
            [
                str(snapshot.resolve()),
                expected_sha256,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                sha256(Path(__file__).read_bytes()),
            ]
        )
    )
    if cache is not None and cache.exists():
        record = json.loads(cache.read_text())
        if record.get("fingerprint") == fingerprint:
            return record["texts"], set(record["existing_tests"])
    texts: dict[str, str] = {}
    existing_tests: set[str] = set()
    with tarfile.open(snapshot) as archive:
        for member in archive:
            path = PurePosixPath(member.name.removeprefix("./"))
            if (
                not member.isfile()
                or path.is_absolute()
                or ".." in path.parts
                or member.size > 1024 * 1024
            ):
                continue
            name = path.as_posix()
            if ".git" in path.parts:
                continue
            if path.suffix == ".py" and (
                path.name.startswith("test_") or path.name.endswith("_test.py")
            ):
                existing_tests.add(name)
            if len(path.parts) <= 8 and (
                path.name in {"pyproject.toml", "setup.cfg", "setup.py", "pytest.ini", "tox.ini"}
                or (path.suffix in {".txt", ".in"} and "requirements" in name.lower())
                or name in {".python-version", ".devcontainer/Dockerfile"}
                or (
                    path.parent == PurePosixPath(".github/workflows")
                    and path.suffix in {".yaml", ".yml"}
                )
            ):
                source = archive.extractfile(member)
                if source:
                    data = source.read()
                    encoding = (
                        "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
                    )
                    texts[name] = data.decode(encoding, errors="replace")
    if cache is not None:
        write_json(
            cache,
            {"fingerprint": fingerprint, "texts": texts, "existing_tests": sorted(existing_tests)},
        )
    return texts, existing_tests
