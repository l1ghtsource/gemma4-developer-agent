from pathlib import Path

from gemma4_agent.traces.serving import replica_environment


def test_replica_environment_prepends_the_compat_libraries() -> None:
    environment = replica_environment({"LD_LIBRARY_PATH": "/x"}, 7, Path("/c"))
    assert environment["LD_LIBRARY_PATH"] == "/c:/x"
    assert environment["CUDA_VISIBLE_DEVICES"] == "7"
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["VLLM_HOST_IP"] == "127.0.0.1"


def test_replica_environment_without_existing_library_path() -> None:
    assert replica_environment({}, 6, Path("/c"))["LD_LIBRARY_PATH"] == "/c"
    assert replica_environment({"LD_LIBRARY_PATH": ""}, 6, Path("/c"))["LD_LIBRARY_PATH"] == "/c"


def test_replica_environment_leaves_library_path_alone_without_compat() -> None:
    assert replica_environment({"LD_LIBRARY_PATH": "/x"}, 6, None)["LD_LIBRARY_PATH"] == "/x"
    assert "LD_LIBRARY_PATH" not in replica_environment({}, 6, None)
