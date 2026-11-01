import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RLObjective:
    normalization_tokens: int = 32768
    clip_low: float = 0.2
    clip_high: float = 0.28
    importance_cap: float = 2.0

    def __post_init__(self) -> None:
        if self.normalization_tokens <= 0 or not 0 < self.clip_low < 1:
            raise ValueError("Invalid fixed normalization or lower clip")
        if not math.isfinite(self.clip_high) or self.clip_high <= 0:
            raise ValueError("Invalid upper clip")
        if not math.isfinite(self.importance_cap) or self.importance_cap < 1:
            raise ValueError("Invalid declared rollout importance cap")


def policy_loss(
    logprobs: Any,
    old_logprobs: Any,
    behavior_logprobs: Any,
    advantage: float,
    episode_count: int,
    objective: RLObjective,
) -> tuple[Any, dict[str, float]]:
    """Decoupled token-TIS PPO: behavior -> frozen old -> current policy.

    Token-level capped IS is an explicit biased variance-control choice. It is not
    exact trajectory importance sampling or a claim of unbiased off-policy RL.
    The denominator counts complete evaluated episodes, never tokens or turns.
    """
    import torch  # ty: ignore[unresolved-import]

    if episode_count < 1 or not math.isfinite(advantage):
        raise ValueError("Invalid episode denominator or RLOO advantage")
    values = (logprobs, old_logprobs, behavior_logprobs)
    if any(v.ndim != 1 or v.shape != logprobs.shape or not v.numel() for v in values):
        raise ValueError("Token probabilities must align exactly")
    if not all(bool(torch.isfinite(v).all()) and bool((v <= 1e-6).all()) for v in values):
        raise FloatingPointError("Invalid token log probabilities before optimizer update")
    old, behavior = old_logprobs.detach(), behavior_logprobs.detach()
    delta, correction = logprobs - old, old - behavior
    # Do not hide an overflow with a clamp on the PPO ratio itself.
    if bool((delta.abs() > 80).any()):
        raise FloatingPointError("Probability ratio outside finite operating range")
    ratio = delta.exp()
    importance = correction.clamp(max=math.log(objective.importance_cap)).exp().detach()
    if not bool((importance > 0).any()):
        raise FloatingPointError("All behavior corrections underflowed; no reliable policy signal")
    surrogate = torch.minimum(
        ratio * advantage,
        ratio.clamp(1 - objective.clip_low, 1 + objective.clip_high) * advantage,
    )
    loss = -(importance * surrogate).sum() / (episode_count * objective.normalization_tokens)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite loss before optimizer update")
    with torch.no_grad():
        precise_importance = importance.double()
        metrics = {
            "tokens": float(logprobs.numel()),
            "old_behavior_abs_logprob_gap": float(correction.abs().mean()),
            "importance_mean": float(importance.mean()),
            "importance_capped_fraction": float(
                (correction > math.log(objective.importance_cap)).float().mean()
            ),
            "importance_ess_fraction": float(
                precise_importance.sum().square()
                / (precise_importance.square().sum() * importance.numel())
            ),
            "ratio_mean": float(ratio.mean()),
            "ratio_outside_clip_fraction": float(
                ((ratio < 1 - objective.clip_low) | (ratio > 1 + objective.clip_high))
                .float()
                .mean()
            ),
        }
    return loss, metrics


def finite_optimizer_step(model: Any, optimizer: Any, max_grad_norm: float = 1.0) -> float:
    import torch  # ty: ignore[unresolved-import]

    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or not all(
        p.grad is None or bool(torch.isfinite(p.grad).all()) for p in parameters
    ):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Nonfinite gradients; optimizer was not stepped")
    if not any(p.grad is not None for p in parameters):
        raise ValueError("No policy gradient")
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    if not all(bool(torch.isfinite(p).all()) for p in parameters):
        raise FloatingPointError("Nonfinite parameters; checkpoint must not be exported")
    optimizer.zero_grad(set_to_none=True)
    return float(norm)
