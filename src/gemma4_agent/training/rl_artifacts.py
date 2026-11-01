import hashlib
import json
from pathlib import Path
from typing import Any


def write_batch_once(path: Path, batch: dict[str, Any]) -> None:
    """Reuse the exact closed batch; never duplicate or replace its token arrays."""
    if path.exists():
        if json.loads(path.read_text()) != batch:
            raise ValueError("Existing rollout batch differs from optimizer input")
        return
    with path.open("x") as stream:
        json.dump(batch, stream, separators=(",", ":"), allow_nan=False)


def retire_previous_optimizer(previous: Path | None, output: Path, owned_root: Path) -> None:
    """Retain the latest durable Adam state and every adapter/metric artifact."""
    if previous is None:
        return
    previous = previous.resolve(strict=True)
    current = (output / "optimizer.pt").resolve(strict=True)
    if previous == current:
        raise ValueError("Cannot retire the current optimizer state")
    if not previous.is_relative_to(owned_root.resolve()):
        return  # An externally supplied initialization is read-only provenance.
    if (
        previous.name != "optimizer.pt"
        or not current.is_relative_to(owned_root.resolve())
        or current.stat().st_size == 0
    ):
        raise ValueError("Missing durable successor or invalid optimizer artifact")
    closed = json.loads((output / "completed.json").read_text())
    adapter = output / "adapter/adapter_model.safetensors"
    with adapter.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != closed["updated_policy_sha256"]:
        raise ValueError("Successor export differs from completed optimizer update")
    with previous.open("rb") as stream:
        prior_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {
        "retired_path": str(previous),
        "retired_bytes": previous.stat().st_size,
        "retired_sha256": prior_hash,
        "successor_optimizer": str(current),
        "successor_policy_sha256": digest,
        "successor_step": closed["cumulative_optimizer_steps"],
        "adapters_and_metrics_retained": True,
    }
    with (output / "optimizer-retirement-intent.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
    previous.unlink()
    with (output / "optimizer-retirement-completed.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
