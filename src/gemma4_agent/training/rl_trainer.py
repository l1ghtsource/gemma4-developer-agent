import json
import math
import os
from pathlib import Path
from typing import Any

from gemma4_agent.training.rl_objective import RLObjective, finite_optimizer_step, policy_loss
from gemma4_agent.training.rl_online import checkpoint_digest


def validate_batch(batch: dict[str, Any], checkpoint: Path) -> None:
    if batch["policy_sha256"] != checkpoint_digest(checkpoint):
        raise ValueError("Training checkpoint differs from the collected behavior version")
    if batch.get("schema") != "exact_rl_batch_v1" or not batch.get("rows"):
        raise ValueError("Only exact newly captured RL batches are supported")
    attempts: dict[str, set[str]] = {}
    seen = set()
    for row in batch["rows"]:
        ids, labels, positions = row["input_ids"], row["labels"], row["response_positions"]
        if row["id"] in seen or row["policy_sha256"] != batch["policy_sha256"]:
            raise ValueError("Duplicate or off-policy training row")
        seen.add(row["id"])
        if len(ids) != len(labels) or not positions or positions[0] < 1:
            raise ValueError("Invalid exact causal token layout")
        if positions != list(range(positions[0], len(ids))):
            raise ValueError("Only actual complete generated suffixes may receive loss")
        if labels != [-100] * positions[0] + ids[positions[0] :]:
            raise ValueError("Observation mask or sampled token IDs changed")
        if len(row["behavior_logprobs"]) != len(positions):
            raise ValueError("Missing behavior probability")
        if any(not math.isfinite(x) or x > 1e-6 for x in row["behavior_logprobs"]):
            raise ValueError("Invalid behavior probability")
        attempts.setdefault(row["task_id"], set()).add(row["attempt_id"])
    evaluated = batch["evaluated_attempts"]
    evaluated_keys = {(e["task_id"], e["attempt_id"]) for e in evaluated}
    if len(evaluated_keys) != len(evaluated) or len(evaluated) != batch["episode_count"]:
        raise ValueError("Episode denominator differs from actual complete trajectories")
    if sum(map(len, attempts.values())) != batch["active_episode_count"]:
        raise ValueError("Active trajectory count changed after collection")
    if any(
        (task, attempt) not in evaluated_keys for task, ids in attempts.items() for attempt in ids
    ):
        raise ValueError("Training row has no evaluated episode")
    if any(len(v) != batch["group_size"] for v in attempts.values()):
        raise ValueError("Missing or filtered trajectory in RLOO group")


def train_exact_batch(config: dict[str, Any], batch: dict[str, Any], output: Path) -> Path:
    """One optimizer update per fresh rollout batch, with global fixed-length normalization."""
    import torch  # ty: ignore[unresolved-import]
    from peft import PeftModel, get_peft_model_state_dict  # ty: ignore[unresolved-import]
    from safetensors.torch import save_file
    from transformers import CompressedTensorsConfig, Gemma4ForConditionalGeneration

    from gemma4_agent.training.model import install_sliding_blocks, strip_decompressed_state

    checkpoint = Path(config["checkpoint"])
    validate_batch(batch, checkpoint)
    objective = RLObjective(**config.get("objective", {}))
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    device = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(device)
    if world > 1:
        torch.distributed.init_process_group("nccl")
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    if world > 1:
        torch.distributed.barrier()
    install_sliding_blocks()
    base = Gemma4ForConditionalGeneration.from_pretrained(
        config["base"],
        quantization_config=CompressedTensorsConfig(run_compressed=False),
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    strip_decompressed_state(base)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(checkpoint), is_trainable=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or any(
        "lora_" not in n for n, p in model.named_parameters() if p.requires_grad
    ):
        raise ValueError("Only the existing default LoRA may be trained")
    for p in parameters:
        p.data = p.data.float()
    if any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules()):
        raise ValueError("Stochastic dropout invalidates the declared old-policy scoring")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW(parameters, lr=config.get("learning_rate", 5e-5), weight_decay=0)
    step = 0
    if config.get("optimizer_state"):
        state = torch.load(config["optimizer_state"], map_location="cpu", weights_only=True)
        if state["policy_sha256"] != batch["policy_sha256"]:
            raise ValueError("Optimizer state belongs to another policy checkpoint")
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
    from gemma4_agent.training.model import sampled_logprobs

    def score(row: dict[str, Any]) -> Any:
        ids = torch.tensor([row["input_ids"]], device=device)
        states = model.base_model.model.model(
            input_ids=ids, use_cache=False, return_dict=True
        ).last_hidden_state
        return sampled_logprobs(
            states,
            model.base_model.model.lm_head.weight,
            torch.tensor([row["labels"]], device=device),
            base.config.get_text_config().final_logit_softcapping,
            row["temperature"],
        )

    metrics = []
    old_scores = []
    for row in batch["rows"][rank::world]:
        with torch.no_grad():
            old = score(row).detach()
        current = score(row)
        if not torch.equal(old, current.detach()):
            raise ValueError(
                "Old/current training logprobs differ before the only optimizer update"
            )
        behavior = torch.tensor(row["behavior_logprobs"], device=device, dtype=current.dtype)
        loss, values = policy_loss(
            current,
            old,
            behavior,
            row["advantage"],
            batch["episode_count"],
            objective,
        )
        loss.backward()
        metrics.append({"response_id": row["id"], **values})
        old_scores.append({"response_id": row["id"], "old_train_logprobs": old.cpu().tolist()})
    # Sum already globally normalized gradients, including uneven turn counts per GPU.
    if world > 1:
        for p in parameters:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
    norm = finite_optimizer_step(model, optimizer)
    (output / f"rank-{rank}.json").write_text(
        json.dumps(
            {
                "rows": metrics,
                "old_train_scores": old_scores,
                "grad_norm": norm,
            },
            allow_nan=False,
        )
    )
    target = output / "adapter"
    if rank == 0:
        target.mkdir()
        weights = get_peft_model_state_dict(model, adapter_name="default")
        if not weights or any("lora_" not in k or "refpol" in k for k in weights):
            raise ValueError("Export must contain only the trained default LoRA")
        save_file(
            {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in weights.items()},
            str(target / "adapter_model.safetensors"),
        )
        model.peft_config["default"].save_pretrained(target)
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "step": step + 1,
                "policy_sha256": checkpoint_digest(target),
            },
            output / "optimizer.pt",
        )
        (output / "completed.json").write_text(
            json.dumps(
                {
                    "behavior_policy_sha256": batch["policy_sha256"],
                    "updated_policy_sha256": checkpoint_digest(target),
                    "optimizer_steps": 1,
                    "cumulative_optimizer_steps": step + 1,
                    "episode_count": batch["episode_count"],
                    "world_size": world,
                    "grad_norm": norm,
                },
                indent=2,
            )
        )
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return target
