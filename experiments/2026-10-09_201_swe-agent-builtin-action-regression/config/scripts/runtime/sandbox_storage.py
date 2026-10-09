import fcntl
import json
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from scripts import ROOT

PACKAGE_PATH = "/usr/local/lib/python3.13/site-packages"
WRITABLE_PATHS = ("/workspace", "/tmp", "/var/tmp", PACKAGE_PATH)
HTTPBIN_EXTRAS = (
    "brotlicffi",
    "brotlicffi-*.dist-info",
    "httpbin",
    "httpbin-*.dist-info",
    "pytest_httpbin",
    "pytest_httpbin-*.dist-info",
)


class StorageClient:
    def __init__(self, client: Any, containers: Any) -> None:
        self.original = client
        self.containers = containers

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


def prepare_packages(client: Any, image: str, root: Path) -> Path:
    digest = client.images.get(image).id.removeprefix("sha256:")
    directory = root / "bases" / digest
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / "complete.json").exists():
            return directory / "site-packages"
        container = client.containers.create(image, command="true", network_mode="none")
        archive = directory / "packages.tar"
        try:
            stream, _ = container.get_archive(PACKAGE_PATH)
            with archive.open("wb") as output:
                for chunk in stream:
                    output.write(chunk)
            with tarfile.open(archive) as source:
                source.extractall(directory, filter="data")
            (directory / "complete.json").write_text(
                json.dumps({"image_digest": digest, "source": PACKAGE_PATH}) + "\n"
            )
        finally:
            archive.unlink(missing_ok=True)
            container.remove(force=True)
        return directory / "site-packages"


def enable_data_storage(
    manager: Any,
    root: Path = ROOT,
    *,
    exclude_httpbin_extras: bool = False,
    httpbin_wheel: Path | None = None,
) -> None:
    """Put only disposable sandbox directories on the project's large data filesystem."""
    if exclude_httpbin_extras and httpbin_wheel is not None:
        raise ValueError("Cannot exclude HTTPBin while applying its pytest plugin")
    storage = root / ".runtime/sandbox-storage"
    packages = prepare_packages(manager.client, manager.config.image, storage)
    containers_root = storage / "containers"
    containers_root.mkdir(parents=True, exist_ok=True)
    client = manager.client
    collection = client.containers
    original_run = collection.run
    original_stop = manager.stop
    original_exec = manager.exec
    owned: dict[str, Path] = {}

    def run(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("volumes"):
            raise ValueError("Data storage requires an empty preexisting mount set")
        directory = Path(tempfile.mkdtemp(dir=containers_root))
        mounts = {}
        for index, target in enumerate(WRITABLE_PATHS):
            source = directory / str(index)
            if target == PACKAGE_PATH:
                shutil.copytree(
                    packages,
                    source,
                    ignore=shutil.ignore_patterns(*HTTPBIN_EXTRAS)
                    if exclude_httpbin_extras
                    else None,
                )
                if httpbin_wheel is not None:
                    # The vendor injector skips pytest-httpbin; honor the base test pin here.
                    if not httpbin_wheel.name.startswith("pytest_httpbin-"):
                        raise ValueError(
                            "Only the pinned pytest-httpbin bootstrap override is supported"
                        )
                    for installed in source.glob("pytest_httpbin*"):
                        if installed.is_dir():
                            shutil.rmtree(installed)
                        else:
                            installed.unlink()
                    with zipfile.ZipFile(httpbin_wheel) as wheel:
                        if any(
                            not (source / name).resolve().is_relative_to(source.resolve())
                            for name in wheel.namelist()
                        ):
                            raise ValueError("Wheel member escapes sandbox packages")
                        wheel.extractall(source)
            else:
                source.mkdir()
            mounts[str(source)] = {"bind": target, "mode": "rw"}
        try:
            container = original_run(*args, **kwargs, volumes=mounts)
        except BaseException:
            shutil.rmtree(directory)
            raise
        owned[container.id] = directory
        return container

    def stop(container_id: str) -> None:
        directory = owned.pop(container_id, None)
        try:
            if directory:
                # Delete through the running container to handle container-root-owned files.
                command = "find " + " ".join(WRITABLE_PATHS) + " -mindepth 1 -delete"
                result = original_exec(container_id, command, timeout=120)
                if result.exit_code:
                    raise RuntimeError(
                        f"Sandbox storage cleanup failed: {directory}: {result.stderr}"
                    )
        finally:
            original_stop(container_id)
        if directory:
            shutil.rmtree(directory)

    collection.run = run
    manager._client = StorageClient(client, collection)
    manager.stop = stop
