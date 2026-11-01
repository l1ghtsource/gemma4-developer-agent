import re
from pathlib import Path
from types import MethodType
from typing import Any


def target_regex(layer_types: list[str]) -> str:
    full = "|".join(str(i) for i, kind in enumerate(layer_types) if kind == "full_attention")
    if not full:
        raise ValueError("Expected Gemma full-attention layer identities")
    return (
        r"^model\.language_model\.layers\.\d+\.(self_attn\.(q|v|o)_proj|mlp\.(gate|up|down)_proj)$"
        rf"|^model\.language_model\.layers\.(?!({full})\.)\d+\.self_attn\.k_proj$"
    )


def strip_decompressed_state(model: Any) -> int:
    count = 0
    for module in model.modules():
        if getattr(module, "quantization_scheme", None) is None:
            continue
        if str(getattr(module, "quantization_status", "")).lower().split(".")[-1] != "decompressed":
            raise ValueError("Refusing to strip a still-compressed module")
        module.__dict__.pop("forward", None)
        for attr in ("quantization_scheme", "quantization_status", "quantization_enabled"):
            module.__dict__.pop(attr, None)
        for name in (
            "weight_scale",
            "weight_shape",
            "weight_zero_point",
            "weight_g_idx",
            "weight_global_scale",
        ):
            module._parameters.pop(name, None)
            module._buffers.pop(name, None)
        count += 1
    if not count:
        raise ValueError("QAT checkpoint produced no decompressed modules")
    model.is_quantized = False
    model.__dict__.pop("hf_quantizer", None)
    return count


def install_sliding_blocks(chunk: int = 2048) -> None:
    import torch  # ty: ignore[unresolved-import]
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import AttentionInterface

    def forward(
        module: Any,
        query: Any,
        key: Any,
        value: Any,
        attention_mask: Any,
        dropout: float = 0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        sliding_window: int | None = None,
        **kwargs: Any,
    ) -> Any:
        window = sliding_window or getattr(module, "sliding_window", None)
        length = query.shape[2]
        if (
            not window
            or length <= 4096
            or attention_mask is None
            or attention_mask.dtype != torch.bool
            or key.shape[2] != length
            or attention_mask.shape[-1] != length
        ):
            return sdpa_attention_forward(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                is_causal=is_causal,
                **kwargs,
            )
        parts = []
        for start in range(0, length, chunk):
            end, left = min(length, start + chunk), max(0, start - window)
            part, _ = sdpa_attention_forward(
                module,
                query[:, :, start:end],
                key[:, :, left:end],
                value[:, :, left:end],
                attention_mask[:, :, start:end, left:end],
                dropout=dropout,
                scaling=scaling,
                is_causal=False,
                **kwargs,
            )
            parts.append(part)
        return torch.cat(parts, dim=1), None

    AttentionInterface.register("sdpa", forward)


def target_nll(hidden: Any, weight: Any, labels: Any, softcap: float, chunk: int = 512) -> Any:
    import torch  # ty: ignore[unresolved-import]
    from torch.utils.checkpoint import checkpoint  # ty: ignore[unresolved-import]

    batch, length, width = hidden.shape
    flat = labels.reshape(-1)
    indices = (
        ((flat != -100) & (torch.arange(batch * length, device=flat.device) % length != 0))
        .nonzero()
        .flatten()
    )
    if not indices.numel():
        raise ValueError("Batch has no causal targets")
    selected = hidden.reshape(-1, width).index_select(0, indices - 1)
    targets = flat[indices]

    def loss_part(states: Any, head: Any, target: Any) -> Any:
        logits = states @ head.t()
        # Preserve the pinned Transformers Gemma BF16 softcap, then FP32 CE.
        logits = (torch.tanh(logits / softcap) * softcap).float()
        return torch.logsumexp(logits, dim=-1) - logits.gather(-1, target[:, None]).squeeze(-1)

    return torch.cat(
        [
            checkpoint(
                loss_part,
                selected[start : start + chunk],
                weight,
                targets[start : start + chunk],
                use_reentrant=False,
            )
            for start in range(0, len(indices), chunk)
        ]
    )


def sampled_logprobs(
    hidden: Any, weight: Any, labels: Any, softcap: float, temperature: float, chunk: int = 512
) -> Any:
    """Full-softmax teacher-forced scores of exact sampled suffix tokens, at declared T."""
    import torch  # ty: ignore[unresolved-import]
    from torch.utils.checkpoint import checkpoint  # ty: ignore[unresolved-import]

    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    positions = (labels[0, 1:] != -100).nonzero().flatten()
    states = hidden[0].index_select(0, positions)
    targets = labels[0, 1:][positions]

    def part(h: Any, w: Any, t: Any) -> Any:
        logits = (torch.tanh((h @ w.t()) / softcap) * softcap).float() / temperature
        return logits.gather(-1, t[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)

    return torch.cat(
        [
            checkpoint(
                part, states[i : i + chunk], weight, targets[i : i + chunk], use_reentrant=False
            )
            for i in range(0, len(positions), chunk)
        ]
    )


def install_target_loss(model: Any, chunk: int = 512) -> None:
    original = model.forward

    def forward(
        self: Any,
        input_ids: Any = None,
        attention_mask: Any = None,
        labels: Any = None,
        **kwargs: Any,
    ) -> Any:
        if labels is None:
            return original(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        from transformers.modeling_outputs import CausalLMOutputWithPast

        kwargs.pop("num_items_in_batch", None)
        kwargs.pop("logits_to_keep", None)
        states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
            **kwargs,
        ).last_hidden_state
        nll = target_nll(
            states,
            self.lm_head.weight,
            labels,
            self.config.get_text_config().final_logit_softcapping,
            chunk,
        )
        return CausalLMOutputWithPast(loss=nll.sum())

    model.forward = MethodType(forward, model)


def load_lora(base: Path, device: int, rank: int, alpha: int) -> tuple[Any, dict[str, Any]]:
    import torch  # ty: ignore[unresolved-import]
    from peft import LoraConfig, get_peft_model  # ty: ignore[unresolved-import]
    from transformers import CompressedTensorsConfig, Gemma4ForConditionalGeneration

    install_sliding_blocks()
    model = Gemma4ForConditionalGeneration.from_pretrained(
        str(base),
        quantization_config=CompressedTensorsConfig(run_compressed=False),
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    stripped = strip_decompressed_state(model)
    model.config.use_cache = False
    model.config.get_text_config().use_cache = False
    regex = target_regex(model.config.get_text_config().layer_types)
    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and re.fullmatch(regex, name)
    ]
    if not targets or any("vision" in name or "lm_head" in name for name in targets):
        raise ValueError("Unsupported LoRA projection set")
    install_target_loss(model)
    adapter = get_peft_model(
        model,
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0,
            bias="none",
            target_modules=regex,
            modules_to_save=None,
            use_dora=False,
            use_rslora=False,
        ),
    )
    return adapter, {
        "decompressed_modules": stripped,
        "target_modules": targets,
        "target_regex": regex,
        "base_lineage": "BF16 dequantized exact scored QAT checkpoint",
        "excluded_full_attention_k": True,
    }
