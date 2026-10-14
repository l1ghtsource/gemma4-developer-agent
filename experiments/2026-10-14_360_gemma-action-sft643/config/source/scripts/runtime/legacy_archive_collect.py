import importlib.util
import runpy
import sys
from pathlib import Path


def install() -> None:
    sys.path.insert(0, str(Path.cwd()))
    source = (
        Path(__file__).resolve().parents[2]
        / "src/gemma4_agent/data_pipeline/image_archive_store.py"
    )
    specification = importlib.util.spec_from_file_location("gemma4_storage_adapter", source)
    if specification is None or specification.loader is None:
        raise RuntimeError("Shared archive storage implementation is unavailable")
    storage = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(storage)
    from gemma4_agent.trajectories.sandbox import NativeSandbox

    storage.install_legacy_image_reader(NativeSandbox)


if __name__ in {"__main__", "__mp_main__"}:
    install()
    if __name__ == "__main__":
        if sys.argv[1:] == ["--check"]:
            print("Frozen collector shared archive adapter loaded")
        else:
            runpy.run_module("scripts.trajectories.collect", run_name="__main__")
