import sys

import pytest

from gemma4_agent.training.rl_pool import run_native_pool


@pytest.fixture
def native(tmp_path):
    path = tmp_path / "scripts/ext/run_pool.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        "import sys\n"
        "def vllm_cmdlines(port):\n"
        "    return [('vllm', 'serve', '--port', str(port), '--enable-lora')]\n"
        "async def main():\n"
        "    argv = vllm_cmdlines(int(sys.argv[1]))[0]\n"
        "    assert argv == ('vllm', 'serve', '--port', '9740', '--enable-lora')\n"
        "    return 3\n"
    )
    return tmp_path


def test_only_process_discovery_port_changes_and_pool_status_propagates(native):
    previous = sys.argv
    assert run_native_pool(native, {9750: 9740}, ["9750"]) == 3
    assert sys.argv is previous
    with pytest.raises(ValueError, match="no declared"):
        run_native_pool(native, {9750: 9740}, ["9999"])
    assert sys.argv is previous


@pytest.mark.parametrize("mapping", [{}, {9750: 9750}, {9750: 9740, 9751: 9740}, {9750: -1}])
def test_ambiguous_transport_binding_cannot_bypass_real_server_checks(native, mapping):
    with pytest.raises(ValueError, match="distinct"):
        run_native_pool(native, mapping, ["9750"])
