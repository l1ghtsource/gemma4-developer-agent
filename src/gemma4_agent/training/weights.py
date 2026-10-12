import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.traces.harness import MODEL_ALIAS

RESERVE_MIB = 6144
MIN_USABLE_MIB = 16384


def training_memory(free_mib: dict[int, int], reserve_mib: int = RESERVE_MIB) -> dict[int, str]:
    """`max_memory` for `device_map="auto"`: each GPU keeps `reserve_mib` free for others."""
    budget: dict[int, str] = {}
    for logical, (gpu, free) in enumerate(free_mib.items()):
        usable = free - reserve_mib
        if usable < MIN_USABLE_MIB:
            raise RuntimeError(
                f"GPU {gpu}: {free} MiB free; training needs at least {MIN_USABLE_MIB + reserve_mib}"
            )
        budget[logical] = f"{usable}MiB"
    return budget


def memory_fractions(
    gpus: dict[int, tuple[int, int]], reserve_mib: int = RESERVE_MIB
) -> dict[int, float]:
    """Per-process memory fraction for each logical CUDA index, leaving `reserve_mib` free.

    `gpus` maps a physical GPU index to (free MiB, total MiB), in the order the GPUs are made
    visible. Pass each fraction to `torch.cuda.set_per_process_memory_fraction`; it bounds
    activations and optimizer state, which `max_memory` does not.
    """
    return {
        logical: math.floor((free - reserve_mib) / total * 1000) / 1000
        for logical, (free, total) in enumerate(gpus.values())
    }


def gpu_placement(model: Any) -> list[str]:
    """The distinct devices holding the model's layers; refuses CPU, disk and meta offload."""
    devices = {str(device) for device in model.hf_device_map.values()}
    offloaded = sorted(devices & {"cpu", "disk", "meta"})
    if offloaded:
        raise RuntimeError(f"layers placed off the GPUs: {', '.join(offloaded)}")
    return sorted(devices)


@dataclass(frozen=True)
class Parity:
    positions: int
    agreement: float
    mean_abs_diff: float
    passed: bool


def parity(
    reference: list[tuple[int, float]],
    served: list[tuple[int, float]],
    *,
    min_agreement: float = 0.99,
    max_mean_diff: float = 0.05,
) -> Parity:
    """Compare greedy next tokens and their log-probabilities position by position."""
    pairs = list(zip(reference, served, strict=True))
    same = [(a, b) for a, b in pairs if a[0] == b[0]]
    agreement = len(same) / len(pairs)
    diff = sum(abs(a[1] - b[1]) for a, b in same) / len(same) if same else float("inf")
    return Parity(
        len(pairs), round(agreement, 4), diff, agreement >= min_agreement and diff <= max_mean_diff
    )


def load_dequantized(model_dir: Path, max_memory: dict[int, str]) -> Any:
    """The QAT checkpoint dequantized to bfloat16 and split across the visible GPUs."""
    import torch  # ty: ignore[unresolved-import]
    from transformers import AutoModelForImageTextToText  # ty: ignore[unresolved-import]
    from transformers.utils.quantization_config import (  # ty: ignore[unresolved-import]
        CompressedTensorsConfig,
    )

    return AutoModelForImageTextToText.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
        quantization_config=CompressedTensorsConfig(run_compressed=False),
    )


def hf_top1(model: Any, prompt_ids: list[int], last: int = 64) -> list[tuple[int, float]]:
    """Greedy token and its log-probability predicting each of the last `last` prompt tokens."""
    import torch  # ty: ignore[unresolved-import]

    text = model.model.language_model
    with torch.no_grad():
        ids = torch.tensor([prompt_ids], device=text.embed_tokens.weight.device)
        hidden = text(input_ids=ids, use_cache=False).last_hidden_state[0]
        picked = hidden[len(prompt_ids) - last - 1 : len(prompt_ids) - 1]
        logits = model.lm_head(picked.to(model.lm_head.weight.device)).float()
        cap = model.config.get_text_config().final_logit_softcapping
        if cap:
            logits = torch.tanh(logits / cap) * cap
        best = torch.log_softmax(logits, dim=-1).max(dim=-1)
    return list(zip(best.indices.tolist(), best.values.tolist(), strict=True))


def vllm_top1(port: int, prompt_ids: list[int], last: int = 64) -> list[tuple[int, float]]:
    """The served model's greedy token and log-probability at the same positions.

    One request per compared position: `prompt_logprobs` would materialize full-vocabulary
    logits for every token of the prompt at once, which does not fit next to another process.
    """
    if len(prompt_ids) <= last:
        raise ValueError(
            f"no prefix before the first of the last {last} of {len(prompt_ids)} tokens"
        )
    result = []
    for position in range(len(prompt_ids) - last, len(prompt_ids)):
        response = httpx.post(
            f"http://127.0.0.1:{port}/v1/completions",
            json={
                "model": MODEL_ALIAS,
                "prompt": prompt_ids[:position],
                "max_tokens": 1,
                "temperature": 0,
                "logprobs": 1,
                "return_tokens_as_token_ids": True,
            },
            timeout=600,
            trust_env=False,
        )
        response.raise_for_status()
        logprobs = response.json()["choices"][0]["logprobs"]
        token = int(logprobs["tokens"][0].removeprefix("token_id:"))
        result.append((token, float(logprobs["token_logprobs"][0])))
    return result
