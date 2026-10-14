import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from gemma4_agent.training.data import IGNORE, Example
from gemma4_agent.training.weights import gpu_placement, load_dequantized

TARGET_MODULES = (
    r".*\.language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)
LOSS_CHUNK = 1024


@dataclass(frozen=True)
class TrainConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    epochs: int = 3
    learning_rate: float = 1e-4
    warmup_fraction: float = 0.05
    accumulation: int = 8
    seed: int = 20261012
    max_grad_norm: float = 1.0


def lora_settings(config: TrainConfig) -> dict[str, Any]:
    return {
        "r": config.rank,
        "lora_alpha": config.alpha,
        "lora_dropout": config.dropout,
        "target_modules": TARGET_MODULES,
        "bias": "none",
    }


def epoch_orders(count: int, epochs: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    orders = []
    for _ in range(epochs):
        order = list(range(count))
        rng.shuffle(order)
        orders.append(order)
    return orders


def optimizer_steps(count: int, epochs: int, accumulation: int) -> int:
    return epochs * math.ceil(count / accumulation)


def window_sizes(count: int, accumulation: int) -> list[int]:
    """Rows per optimizer step in one epoch: full windows, then a shorter last one."""
    full, rest = divmod(count, accumulation)
    return [accumulation] * full + ([rest] if rest else [])


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Learning-rate multiplier for the 0-based optimizer step about to be taken."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def chunk_bounds(count: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(start + size, count)) for start in range(0, count, size)]


def chunk_nll(lm_head: Any, cap: float | None, hidden: Any, goal: Any) -> Any:
    """Summed negative log-likelihood of one chunk, with the final logit soft-capping."""
    import torch  # ty: ignore[unresolved-import]

    logits = lm_head(hidden).float()
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return torch.nn.functional.cross_entropy(logits, goal, reduction="sum")


def sliced_loss(model: Any, input_ids: tuple[int, ...], labels: tuple[int, ...]) -> Any:
    """Mean cross-entropy at trained positions only.

    The vocabulary projection runs over `LOSS_CHUNK` positions at a time and each chunk's
    logits are recomputed in backward, so memory does not grow with the number of trained tokens.
    """
    import torch  # ty: ignore[unresolved-import]
    from torch.utils.checkpoint import checkpoint  # ty: ignore[unresolved-import]

    inner = model.base_model.model
    text = inner.model.language_model
    ids = torch.tensor([input_ids], device=text.embed_tokens.weight.device)
    hidden = text(input_ids=ids, use_cache=False).last_hidden_state[0]
    target = torch.tensor(labels[1:], device=hidden.device)
    keep = (target != IGNORE).nonzero().squeeze(-1)
    picked = hidden[:-1][keep].to(inner.lm_head.weight.device)
    goal = target[keep].to(picked.device)
    if len(keep) == 0:
        raise ValueError("no trained positions")
    cap = inner.config.get_text_config().final_logit_softcapping
    parts = [
        checkpoint(
            partial(chunk_nll, inner.lm_head, cap),
            picked[start:stop],
            goal[start:stop],
            use_reentrant=False,
        )
        for start, stop in chunk_bounds(len(keep), LOSS_CHUNK)
    ]
    return sum(parts) / len(keep)


def train(
    examples: list[Example],
    model_dir: Path,
    output: Path,
    config: TrainConfig,
    max_memory: dict[int, str],
    log: Callable[[dict[str, Any]], None],
) -> Path:
    """Train the adapter and save it after every epoch; return the last epoch's directory."""
    import torch  # ty: ignore[unresolved-import]
    from peft import LoraConfig, get_peft_model  # ty: ignore[unresolved-import]

    torch.manual_seed(config.seed)
    base = load_dequantized(model_dir, max_memory)
    log({"devices": gpu_placement(base)})
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(**lora_settings(config)))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=0.0)
    steps = optimizer_steps(len(examples), config.epochs, config.accumulation)
    warmup = max(1, round(steps * config.warmup_fraction))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, steps))
    sizes = window_sizes(len(examples), config.accumulation)
    model.train()
    step = 0
    orders = epoch_orders(len(examples), config.epochs, config.seed)
    for epoch, order in enumerate(orders, start=1):
        pending, loss_sum, tokens, started = 0, 0.0, 0, time.monotonic()
        for position, index in enumerate(order, start=1):
            example = examples[index]
            loss = sliced_loss(model, example.input_ids, example.labels)
            value = float(loss)
            if not math.isfinite(value):
                raise RuntimeError(f"non-finite loss {value} on {example.key}")
            window = sizes[(position - 1) // config.accumulation]
            (loss / window).backward()
            pending += 1
            loss_sum += value
            tokens += sum(label != IGNORE for label in example.labels)
            if pending == window:
                torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
                rate = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                log(
                    {
                        "epoch": epoch,
                        "step": step,
                        "loss": loss_sum / pending,
                        "trained_tokens": tokens,
                        "seconds": time.monotonic() - started,
                        "learning_rate": rate,
                    }
                )
                pending, loss_sum, tokens, started = 0, 0.0, 0, time.monotonic()
        model.save_pretrained(output / f"epoch-{epoch}")
    return output / f"epoch-{config.epochs}"
