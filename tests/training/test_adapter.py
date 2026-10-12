import json
import struct
from pathlib import Path

from gemma4_agent.training.adapter import adapter_problems, safetensors_header, zero_lora_b

LANGUAGE = "base_model.model.model.language_model.layers.0.self_attn.q_proj"


def write_safetensors(path: Path, tensors: dict[str, bytes]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name, data in tensors.items():
        header[name] = {
            "dtype": "F32",
            "shape": [len(data) // 4],
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(tensors.values()))


def adapter(tmp_path: Path, tensors: dict[str, bytes], rank: int = 16) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": 32}))
    write_safetensors(tmp_path / "adapter_model.safetensors", tensors)
    return tmp_path


GOOD = {f"{LANGUAGE}.lora_A.weight": b"\x01" * 8, f"{LANGUAGE}.lora_B.weight": b"\x02" * 8}


def test_a_language_lora_adapter_passes(tmp_path: Path) -> None:
    assert adapter_problems(adapter(tmp_path, GOOD)) == []


def test_vision_tensors_high_rank_and_missing_files_are_reported(tmp_path: Path) -> None:
    vision = GOOD | {
        "base_model.model.model.vision_tower.encoder.layers.0.q_proj.lora_A.weight": b"\x00" * 4
    }
    assert any("vision_tower" in p for p in adapter_problems(adapter(tmp_path / "a", vision)))
    assert any("rank 256" in p for p in adapter_problems(adapter(tmp_path / "b", GOOD, rank=256)))
    assert any(
        "lora_B" in p
        for p in adapter_problems(
            adapter(tmp_path / "c", {f"{LANGUAGE}.lora_A.weight": b"\x01" * 4})
        )
    )
    (tmp_path / "d").mkdir()
    assert any("adapter_config.json" in p for p in adapter_problems(tmp_path / "d"))


def test_zero_lora_b_zeroes_only_lora_b(tmp_path: Path) -> None:
    source = adapter(tmp_path / "s", GOOD)
    target = tmp_path / "t"
    assert zero_lora_b(source, target) == 1
    data = (target / "adapter_model.safetensors").read_bytes()
    header = safetensors_header(target / "adapter_model.safetensors")
    start = 8 + struct.unpack("<Q", data[:8])[0]
    a, b = (header[f"{LANGUAGE}.lora_{x}.weight"]["data_offsets"] for x in "AB")
    assert data[start + a[0] : start + a[1]] == b"\x01" * 8
    assert data[start + b[0] : start + b[1]] == b"\x00" * 8
    assert json.loads((target / "adapter_config.json").read_text())["r"] == 16
