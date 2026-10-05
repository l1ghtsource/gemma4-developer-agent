import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.runtime.sandbox_storage import PACKAGE_PATH, WRITABLE_PATHS, enable_data_storage


@pytest.mark.parametrize(
    ("exclude_extras", "override_plugin"), [(False, False), (False, True), (True, False)]
)
def test_storage_isolates_writes_and_cleanup_without_mounting_project_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exclude_extras: bool,
    override_plugin: bool,
) -> None:
    packages = tmp_path / "base-packages"
    packages.mkdir()
    (packages / "bootstrap.py").write_text("original\n")
    (packages / "brotlicffi").mkdir()
    (packages / "brotlicffi/__init__.py").write_text("optional httpbin dependency\n")
    (packages / "brotlicffi-1.2.dist-info").mkdir()
    (packages / "pytest_httpbin").mkdir()
    (packages / "pytest_httpbin/__init__.py").write_text("original plugin\n")
    (packages / "pytest_httpbin-2.1.dist-info").mkdir()
    wheel = tmp_path / "pytest_httpbin-2.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("pytest_httpbin/__init__.py", "base-pinned plugin\n")
        archive.writestr("pytest_httpbin-2.0.dist-info/METADATA", "Version: 2.0\n")
    monkeypatch.setattr("scripts.runtime.sandbox_storage.prepare_packages", lambda *_: packages)
    calls = []
    stopped = []

    def run(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return SimpleNamespace(id=f"container-{len(calls)}")

    class Manager:
        def __init__(self) -> None:
            self._client = SimpleNamespace(containers=SimpleNamespace(run=run))
            self.config = SimpleNamespace(image="measured-image")

        @property
        def client(self) -> Any:
            return self._client

        def stop(self, cid: str) -> None:
            stopped.append(cid)

        def exec(self, *_: Any, **__: Any) -> Any:
            return SimpleNamespace(exit_code=0, stderr="")

    manager = Manager()
    enable_data_storage(
        manager,
        tmp_path,
        exclude_httpbin_extras=exclude_extras,
        httpbin_wheel=wheel if override_plugin else None,
    )
    first = manager.client.containers.run("measured-image", network_mode="none")
    second = manager.client.containers.run("measured-image", network_mode="none")
    first_mounts, second_mounts = [call[1]["volumes"] for call in calls]
    assert set(first_mounts).isdisjoint(second_mounts)
    assert {entry["bind"] for entry in first_mounts.values()} == set(WRITABLE_PATHS)
    assert all(Path(path).is_relative_to(tmp_path / ".runtime") for path in first_mounts)
    package_paths = [
        Path(next(path for path, entry in mounts.items() if entry["bind"] == PACKAGE_PATH))
        for mounts in (first_mounts, second_mounts)
    ]
    (package_paths[0] / "bootstrap.py").write_text("changed\n")
    assert (package_paths[1] / "bootstrap.py").read_text() == "original\n"
    assert (packages / "bootstrap.py").read_text() == "original\n"
    assert (packages / "brotlicffi").is_dir()
    assert (package_paths[0] / "brotlicffi").exists() is not exclude_extras
    assert (package_paths[0] / "brotlicffi-1.2.dist-info").exists() is not exclude_extras
    if exclude_extras:
        assert not (package_paths[0] / "pytest_httpbin").exists()
    else:
        expected_plugin = "base-pinned plugin\n" if override_plugin else "original plugin\n"
        assert (package_paths[0] / "pytest_httpbin/__init__.py").read_text() == expected_plugin
    assert (packages / "pytest_httpbin/__init__.py").read_text() == "original plugin\n"
    assert (package_paths[0] / "pytest_httpbin-2.1.dist-info").exists() is not (
        override_plugin or exclude_extras
    )
    manager.stop(first.id)
    assert not package_paths[0].exists()
    assert package_paths[1].exists()
    manager.stop(second.id)
    assert stopped == [first.id, second.id]


def test_storage_rejects_conflicting_httpbin_environment_before_creating_containers(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Cannot exclude HTTPBin"):
        enable_data_storage(
            None, tmp_path, exclude_httpbin_extras=True, httpbin_wheel=tmp_path / "plugin.whl"
        )
