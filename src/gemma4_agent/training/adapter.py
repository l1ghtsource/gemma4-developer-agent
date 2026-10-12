import json
import shutil
import struct
from pathlib import Path
from typing import Any

ADAPTER_NAME = "compact-v1"
MAX_RANK = 128
MAX_BYTES = 3 * 1024**3
FILES = ("adapter_config.json", "adapter_model.safetensors")


def safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        return json.loads(handle.read(length))


def adapter_problems(directory: Path) -> list[str]:
    """Reasons the adapter cannot ship or would touch more than the language model's LoRA."""
    problems = [f"missing {name}" for name in FILES if not (directory / name).is_file()]
    if problems:
        return problems
    rank = json.loads((directory / "adapter_config.json").read_text()).get("r", 0)
    if not 0 < rank <= MAX_RANK:
        problems.append(f"rank {rank} outside 1..{MAX_RANK}")
    keys = [key for key in safetensors_header(directory / FILES[1]) if key != "__metadata__"]
    problems += [
        f"not a language-model LoRA tensor: {key}"
        for key in keys
        if ".language_model." not in key or "lora_" not in key
    ]
    if not any("lora_B" in key for key in keys):
        problems.append("no lora_B tensors")
    size = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
    if size >= MAX_BYTES:
        problems.append(f"size {size} bytes is not under 3 GiB")
    return problems


def zero_lora_b(source: Path, target: Path) -> int:
    """Copy an adapter with every lora_B tensor zeroed: served, it must equal the base model."""
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / FILES[0], target / FILES[0])
    data = bytearray((source / FILES[1]).read_bytes())
    (length,) = struct.unpack("<Q", data[:8])
    start = 8 + length
    zeroed = 0
    for key, info in safetensors_header(source / FILES[1]).items():
        if key != "__metadata__" and "lora_B" in key:
            low, high = info["data_offsets"]
            data[start + low : start + high] = bytes(high - low)
            zeroed += 1
    (target / FILES[1]).write_bytes(bytes(data))
    return zeroed
