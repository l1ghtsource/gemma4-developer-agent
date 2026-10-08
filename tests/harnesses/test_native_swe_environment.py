import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.harnesses.native_swe_environment import (
    SWE_ENVIRONMENT_POLICY,
    audit_swe_environment,
    install_swe_environment,
    python_wrapper,
    verify_swe_environment,
)


@pytest.mark.parametrize("current_path", ["", "current imports"])
def test_wrapper_preserves_native_and_prepared_imports_with_model_pythonpath(
    tmp_path: Path, current_path: str
) -> None:
    native = tmp_path / "native tools"
    prepared = tmp_path / "prepared deps"
    current = tmp_path / "current imports"
    for path in (native, prepared, current):
        path.mkdir()
    (native / "native_registry.py").write_text("VALUE = 'native'\n")
    (prepared / "prepared_dependency.py").write_text("VALUE = 'prepared'\n")
    (current / "prepared_dependency.py").write_text("VALUE = 'current'\n")
    wrapper = tmp_path / "python3"
    wrapper.write_text(python_wrapper(sys.executable, str(prepared), [str(native)]))
    wrapper.chmod(0o755)
    environment = os.environ | {"PYTHONPATH": str(current) if current_path else ""}
    before = dict(environment)
    probe = (
        "import native_registry,prepared_dependency,sys,json; "
        "print(json.dumps([native_registry.VALUE,prepared_dependency.VALUE,sys.argv[1:]]))"
    )
    result = subprocess.run(
        [str(wrapper), "-c", probe, "space argument", "$(literal)`text`"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == [
        "native",
        "current" if current_path else "prepared",
        ["space argument", "$(literal)`text`"],
    ]
    assert environment == before


class PreparedEnvironment:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.commands: list[str] = []

    def communicate(self, command: str, **kwargs: Any) -> str:
        self.commands.append(command)
        if "import os,shutil,json" in command:
            return json.dumps(
                {
                    "pythonpath": "/prepared/deps",
                    "executables": {"python": "/usr/bin/python", "python3": "/usr/bin/python3"},
                }
            )
        if "import os,sys,json,registry" in command:
            return json.dumps({"registry_path": "/root/tools/registry/lib/registry.py"})
        return ""

    def write_file(self, path: str, content: str) -> None:
        self.files[path] = content

    def read_file(self, path: str) -> str:
        return self.files[path]


def test_adapter_records_installed_bytes_and_rejects_modified_evidence(tmp_path: Path) -> None:
    bundle = tmp_path / "registry"
    (bundle / "lib").mkdir(parents=True)
    env = PreparedEnvironment()
    manifest = install_swe_environment(
        env, {"swe_environment_policy": SWE_ENVIRONMENT_POLICY}, tmp_path, [bundle]
    )
    assert manifest["tool_libraries"] == ["/root/tools/registry/lib"]
    assert len(env.files) == 2
    audit_swe_environment(env, tmp_path)
    assert verify_swe_environment(tmp_path) == manifest
    evidence = json.loads((tmp_path / "environment_audit.json").read_text())
    evidence["wrapper_hashes"]["python"] = hashlib.sha256(b"different script").hexdigest()
    (tmp_path / "environment_audit.json").write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="Installed"):
        verify_swe_environment(tmp_path)


def test_undeclared_environment_policy_changes_nothing(tmp_path: Path) -> None:
    env = PreparedEnvironment()
    with pytest.raises(ValueError, match="Unknown frozen"):
        install_swe_environment(env, {}, tmp_path, [])
    assert not env.commands
    assert not env.files
