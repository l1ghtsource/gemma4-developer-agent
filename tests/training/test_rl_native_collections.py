import gzip
import json
import sys
from types import SimpleNamespace

from gemma4_agent.training import rl_native
from gemma4_agent.training.rl_native import NativeRL
from gemma4_agent.training.rl_online import checkpoint_digest
from gemma4_agent.training.rl_rollout import RolloutTurn


def test_unchanged_policy_collects_fresh_tasks_without_reusing_result_directories(
    tmp_path, monkeypatch
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "adapter_model.safetensors").write_bytes(b"unchanged-rft")
    actor = tmp_path / "native/agents/actor"
    actor.mkdir(parents=True)
    runner = object.__new__(NativeRL)
    runner.runtime = tmp_path / "native"
    runner.actor = actor
    policy = checkpoint_digest(checkpoint)
    runner.policy = policy
    runner.config = {
        "proxy_ports": [],
        "server_ports": [],
        "group_size": 2,
        "project_root": str(tmp_path),
        "sandbox_pythons": {"3.12": "python"},
    }
    runner.proxies = []
    runner.environment = {}
    group = {"name": "g", "locks": "locks", "python": "3.12", "snapshots": "snapshots"}
    runner.tasks = {t: ({"instance_id": t}, group) for t in ("first", "next")}
    index = {}

    def command(argv, log, *args, **kwargs):
        if "scripts.training.native_pool" not in argv:
            return
        taskfile = argv[argv.index("--tasks") + 1]
        with open(taskfile) as stream:
            task = json.loads(stream.readline())["instance_id"]
        for spec in argv[-2:]:
            _, name = spec.split("=")
            result = runner.runtime / "results" / name
            result.mkdir(parents=True, exist_ok=False)
            (result / "task_results.jsonl").write_text(
                json.dumps({"instance_id": task, "resolved": False}) + "\n"
            )
            (result / "journal").mkdir()
            with gzip.open(result / "journal" / f"{task}.jsonl.gz", "wt") as stream:
                stream.write(json.dumps({"kind": "agent", "response": {"raw": {"id": name}}}))
            index[name] = RolloutTurn(
                name, policy, (2, 9), (10,), (-0.1,), 0.7, "stop", "a" * 64, "b" * 64
            )

    monkeypatch.setattr(runner, "command", command)
    monkeypatch.setattr(rl_native, "load_capture_index", lambda *args: index)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(
        rl_native.importlib,
        "import_module",
        lambda name: SimpleNamespace(infra_kind=lambda row: None),
    )
    first = runner.collect(checkpoint, ["first"], tmp_path / "batch-0")
    before = {p: p.read_bytes() for p in (runner.runtime / "results").glob("*/task_results.jsonl")}
    second = runner.collect(checkpoint, ["next"], tmp_path / "batch-1")
    assert {e.attempt_id for e in first}.isdisjoint(e.attempt_id for e in second)
    assert {e.task_id for e in first} == {"first"}
    assert {e.task_id for e in second} == {"next"}
    assert all(p.read_bytes() == value for p, value in before.items())
