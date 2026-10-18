import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.training.data import prepare_training_data
from gemma4_agent.trajectories.contracts import digest, json_digest, write_json


def free_gpus(gpus: list[int]) -> bool:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True
    )
    used = {
        int(parts[0]): int(parts[1]) for row in output.splitlines() if (parts := row.split(","))
    }
    return all(used[gpu] < 100 for gpu in gpus)


def wait_for_gpus(gpus: list[int], status: Path) -> None:
    while not free_gpus(gpus):
        write_json(
            status, {"stage": "waiting_for_free_gpus", "gpus": gpus, "checked_at": time.time()}
        )
        time.sleep(30)
    if not free_gpus(gpus):
        raise RuntimeError("GPU allocation changed before launch")


def train_process(root: Path, source: Path, config: Path, gpus: list[int], log: Path) -> None:
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TRL_DISABLE_TELEMETRY="1",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        GLOO_SOCKET_IFNAME="lo",
        NCCL_SOCKET_IFNAME="lo",
        PYTHONPATH=":".join(
            map(
                str,
                [
                    source / "src",
                    source,
                    root / ".runtime/diagnostics/training/20261014/trl-overlay",
                    Path(
                        "/data/projects/a_akifev/gemma4-agent/train/.venv/lib/python3.12/site-packages"
                    ),
                ],
            )
        ),
    )
    python = str(root / ".venv-eval/bin/python")
    command = [python, "-m", "scripts.training.sft", "train", "--config", str(config)]
    if len(gpus) > 1:
        command = [
            python,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            str(len(gpus)),
            "--master_port",
            "29731",
            "--module",
            "scripts.training.sft",
            "train",
            "--config",
            str(config),
        ]
    with log.open("wb") as stream:
        process = subprocess.Popen(
            command,
            cwd=source,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        write_json(
            log.with_suffix(".process.json"), {"pid": process.pid, "argv": command, "gpus": gpus}
        )
        code = process.wait()
    if code:
        raise RuntimeError(f"Owned training process exited with {code}; see {log}")


def serving_gate(
    root: Path, source: Path, directory: Path, adapter: Path, parser: Path, gpu: int
) -> dict[str, Any]:
    from adk_submission import VllmConfig, VllmServer  # ty: ignore[unresolved-import]

    from gemma4_agent.evaluation.gemma4_parser import apply_parser_overlay
    from scripts.runtime.serving_overlay import apply_serving_overlay, verified_serving_overlay

    base = root / "models/gemma-4-31b-it-qat-w4a16-ct"
    server = VllmServer(
        VllmConfig(
            model=str(base),
            port=9610,
            host="127.0.0.1",
            tool_call_parser="gemma4",
            reasoning_parser="gemma4",
            max_model_len=32768,
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=128,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.65,
            startup_timeout=1200,
            extra_args=[
                "--max-num-seqs",
                "8",
                "--served-model-name",
                "gemma-base",
            ],
        ),
        lora_modules={"action-sft-v1": str(adapter)},
    )
    wheel, _ = verified_serving_overlay(root)
    apply_serving_overlay(server, wheel)
    apply_parser_overlay(server, parser)
    builder = server.build_env

    def environment() -> dict[str, str]:
        env = dict(builder())
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["GLOO_SOCKET_IFNAME"] = "lo"
        env["NCCL_SOCKET_IFNAME"] = "lo"
        env["VLLM_HOST_IP"] = "127.0.0.1"
        # Serving keeps its pinned native stack, without the TRL training overlay.
        env["PYTHONPATH"] = ":".join([env.get("PYTHONPATH", ""), str(source / "src"), str(source)])
        return env

    server.build_env = environment
    server.log_path = str(directory / "serving.log")
    try:
        server.start()
        with httpx.Client(base_url="http://127.0.0.1:9610", timeout=180, trust_env=False) as client:
            probes = []
            for name in ("gemma-base", "action-sft-v1"):
                response = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": name,
                        "messages": [{"role": "user", "content": "Return exactly the word READY."}],
                        "temperature": 0,
                        "seed": 20261014,
                        "max_tokens": 16,
                        "logprobs": True,
                        "top_logprobs": 10,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                response.raise_for_status()
                probes.append(response.json())
            distributions = [
                row["choices"][0]["logprobs"]["content"][0]["top_logprobs"] for row in probes
            ]
            if distributions[0] == distributions[1]:
                raise ValueError("Loaded trained adapter has no observed log-probability effect")
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "action-sft-v1",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Call run_command with command 'printf READY' to check the shell. Use the tool.",
                        }
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "run_command",
                                "description": "Execute a shell command",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"command": {"type": "string"}},
                                    "required": ["command"],
                                },
                            },
                        }
                    ],
                    "tool_choice": "auto",
                    "temperature": 0,
                    "seed": 20261014,
                    "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            response.raise_for_status()
            tool = response.json()
            calls = tool["choices"][0]["message"].get("tool_calls", [])
            if len(calls) != 1 or calls[0]["function"]["name"] != "run_command":
                raise ValueError("Adapted Gemma failed actual tool serialization capability")
            arguments = json.loads(calls[0]["function"]["arguments"])
            if arguments.get("command") != "printf READY":
                raise ValueError("Actual adapted tool arguments changed")
            result = {
                "passed": True,
                "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
                "base_and_adapter": probes,
                "actual_tool_response": tool,
                "scope": "Serving compatibility only, no SWE quality or L4 claim",
            }
            write_json(directory / "serving-gate.json", result)
            return result
    finally:
        server.stop()


def run_campaign(plan_path: Path) -> None:
    plan = json.loads(plan_path.read_text())
    root, directory, source = map(Path, (plan["root"], plan["directory"], plan["source"]))
    status = directory / "status.json"
    gpus = plan["gpus"]
    for relative, expected in plan["source_hashes"].items():
        if digest(source / relative) != expected:
            raise ValueError("Frozen training source changed: " + relative)
    try:
        audit = Path(plan["audit"])
        while not audit.exists():
            write_json(
                status, {"stage": "waiting_for_old_dataset_audit", "checked_at": time.time()}
            )
            time.sleep(30)
        prepared = directory / "data"
        prepare_training_data(
            audit.with_name("sft-audited.jsonl"),
            audit,
            root / "experiments/_splits/cv_v2/manifest.json",
            prepared,
        )
        data = prepared / "train.jsonl"
        rows = list(map(json.loads, data.read_text().splitlines()))
        smoke = directory / "optimizer-gate"
        smoke.mkdir()
        short = sorted(rows, key=lambda row: len(row["input_ids"]))[:4]
        small = smoke / "train.jsonl"
        small.write_text("".join(json.dumps(row) + "\n" for row in short))
        config = plan["training"] | {
            "data": str(small),
            "data_sha256": digest(small),
            "output": str(smoke / "output"),
            "max_steps": 2,
            "gradient_accumulation_steps": 1,
        }
        write_json(smoke / "config.json", config)
        wait_for_gpus(gpus, status)
        write_json(status, {"stage": "actual_optimizer_export_gate", "gpus": gpus[:1]})
        train_process(root, source, smoke / "config.json", gpus[:1], smoke / "training.log")
        serving_gate(
            root,
            source,
            smoke,
            smoke / "output/action-sft-v1",
            Path(plan["parser_overlay"]),
            gpus[0],
        )
        wait_for_gpus(gpus, status)
        long_gate = directory / "distributed-length-gate"
        long_gate.mkdir()
        longest = sorted(rows, key=lambda row: len(row["input_ids"]), reverse=True)[:4]
        long_data = long_gate / "train.jsonl"
        long_data.write_text("".join(json.dumps(row) + "\n" for row in longest))
        long_config = plan["training"] | {
            "data": str(long_data),
            "data_sha256": digest(long_data),
            "output": str(long_gate / "output"),
            "max_steps": 1,
            "gradient_accumulation_steps": 1,
        }
        write_json(long_gate / "config.json", long_config)
        write_json(status, {"stage": "actual_four_gpu_longest_sequence_gate", "gpus": gpus})
        train_process(root, source, long_gate / "config.json", gpus, long_gate / "training.log")
        wait_for_gpus(gpus, status)
        write_json(status, {"stage": "technical_gates_complete"})
        full = Path(plan["experiment"])
        full.mkdir(parents=True, exist_ok=False)
        config = plan["training"] | {
            "data": str(data),
            "data_sha256": digest(data),
            "output": str(full / "artifacts/training"),
        }
        (full / "config").mkdir()
        write_json(full / "config/training.json", config)
        registration = plan["registration"] | {
            "registered_at_utc": datetime.now(UTC).isoformat(),
            "training_config_sha256": digest(full / "config/training.json"),
            "dataset_sha256": digest(data),
            "dataset_manifest_sha256": digest(prepared / "manifest.json"),
            "actual_compatibility_sha256": digest(smoke / "serving-gate.json"),
            "source_snapshot_sha256": json_digest(plan["source_hashes"]),
            "frozen_source": str(source),
            "input_hashes": plan["source_hashes"],
            "input_plan_sha256": digest(plan_path),
        }
        write_json(full / "run.json", registration)
        (full / "experiment.md").write_text(plan["experiment_description"])
        write_json(
            full / "metrics.json",
            {
                "schema_version": "experiment_v2",
                "exp_id": plan["registration"]["exp_id"],
                "status": "running",
                "incomplete": True,
                "decision": "pending",
                "derived": None,
                "started_at_utc": datetime.now(UTC).isoformat(),
                "finished_at_utc": None,
            },
        )
        write_json(status, {"stage": "training", "experiment": str(full), "gpus": gpus})
        train_process(root, source, full / "config/training.json", gpus, full / "training.log")
        write_json(
            status,
            {
                "stage": "trained_evaluation_pending",
                "experiment": str(full),
                "completed_sha256": digest(full / "artifacts/training/completed.json"),
            },
        )
    except Exception as exc:
        write_json(
            status, {"stage": "failed", "error": f"{type(exc).__name__}: {exc}", "at": time.time()}
        )
        raise
