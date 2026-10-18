import importlib.metadata
import json
import os
import time
from pathlib import Path
from typing import Any

from gemma4_agent.training.model import load_lora
from gemma4_agent.trajectories.contracts import digest, write_json


def training_collator(pad_token: int) -> Any:
    def collate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        import torch  # ty: ignore[unresolved-import]

        length = max(len(row["input_ids"]) for row in rows)
        return {
            "input_ids": torch.tensor(
                [row["input_ids"] + [pad_token] * (length - len(row["input_ids"])) for row in rows]
            ),
            "labels": torch.tensor(
                [row["labels"] + [-100] * (length - len(row["labels"])) for row in rows]
            ),
            "attention_mask": torch.tensor(
                [
                    [1] * len(row["input_ids"]) + [0] * (length - len(row["input_ids"]))
                    for row in rows
                ]
            ),
        }

    return collate


def run_sft(config_path: Path) -> dict[str, Any]:
    import torch  # ty: ignore[unresolved-import]
    from datasets import Dataset  # ty: ignore[unresolved-import]
    from peft import get_peft_model_state_dict  # ty: ignore[unresolved-import]
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer  # ty: ignore[unresolved-import]

    config = json.loads(config_path.read_text())
    output, data = Path(config["output"]), Path(config["data"])
    if digest(data) != config["data_sha256"]:
        raise ValueError("Training data changed after registration")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "completed.json").exists() or (output / "training-runtime.json").exists():
        raise ValueError("Refusing to silently overwrite a training run")
    set_seed(config["seed"])
    device = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(device)
    rows = list(map(json.loads, data.read_text().splitlines()))
    if not rows or any(len(row["input_ids"]) > config["max_length"] for row in rows):
        raise ValueError("Dataset is empty or requires truncation")
    tokenizer = AutoTokenizer.from_pretrained(config["base"], local_files_only=True)
    if tokenizer is None or tokenizer.pad_token_id is None:
        raise ValueError("Pinned Gemma tokenizer has no padding identity")
    model, info = load_lora(Path(config["base"]), device, config["rank"], config["alpha"])
    if int(os.environ.get("RANK", 0)) == 0:
        write_json(
            output / "training-runtime.json",
            {
                "config_sha256": digest(config_path),
                "data_sha256": digest(data),
                "versions": {
                    name: importlib.metadata.version(name)
                    for name in (
                        "torch",
                        "transformers",
                        "trl",
                        "peft",
                        "datasets",
                        "accelerate",
                        "compressed-tensors",
                    )
                },
                "model": info,
                "examples": len(rows),
                "visible_gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "world_size": int(os.environ.get("WORLD_SIZE", 1)),
                "started_at": time.time(),
            },
        )

    class TokenTrainer(SFTTrainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            outputs = model(**inputs)
            count = (
                (inputs["labels"][..., 1:] != -100).sum()
                if num_items_in_batch is None
                else num_items_in_batch
            )
            loss = outputs.loss / count
            if num_items_in_batch is not None and self.args.average_tokens_across_devices:
                loss = loss * self.accelerator.num_processes
            return (loss, outputs) if return_outputs else loss

    class Journal(TrainerCallback):
        def on_log(
            self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any
        ) -> None:
            if state.is_world_process_zero:
                row = {
                    "step": state.global_step,
                    "wall_time": time.time(),
                    "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                    **(logs or {}),
                }
                with (output / "steps.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")

    args = SFTConfig(
        output_dir=str(output / "checkpoints"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        num_train_epochs=config["epochs"],
        max_steps=config.get("max_steps", -1),
        learning_rate=config["learning_rate"],
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        weight_decay=0,
        optim="adamw_torch",
        max_grad_norm=1,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        packing=False,
        padding_free=False,
        max_length=None,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        completion_only_loss=False,
        assistant_only_loss=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=config["seed"],
        ddp_find_unused_parameters=False,
        ddp_broadcast_buffers=False,
        average_tokens_across_devices=True,
        dataloader_num_workers=0,
    )
    # The full multimodal base is frozen; only adapter parameters need DDP broadcast.
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        frozen = [
            name for name, parameter in model.named_parameters() if not parameter.requires_grad
        ]
        frozen += [name for name, _ in model.named_buffers()]
        torch.nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
            model, frozen
        )
    trainer = TokenTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        data_collator=training_collator(tokenizer.pad_token_id),
        callbacks=[Journal()],
    )
    trainer.model_accepts_loss_kwargs = True
    result = trainer.train()
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        target = output / "action-sft-v1"
        target.mkdir(exist_ok=False)
        weights = {
            name: value.detach().to(torch.bfloat16).contiguous().cpu()
            for name, value in get_peft_model_state_dict(trainer.model).items()
        }
        if not weights or not all("lora_" in name for name in weights):
            raise ValueError("Export contains non-adapter weights")
        save_file(weights, str(target / "adapter_model.safetensors"), metadata={"format": "pt"})
        trainer.model.peft_config["default"].save_pretrained(target)
        metrics = {
            "schema": "trl_action_sft_completion_v1",
            "step": trainer.state.global_step,
            "metrics": result.metrics,
            "adapter_sha256": digest(target / "adapter_model.safetensors"),
            "adapter_bytes": (target / "adapter_model.safetensors").stat().st_size,
            "completed_at": time.time(),
            "data_sha256": digest(data),
        }
        write_json(output / "completed.json", metrics)
        return metrics
    return {"rank": device, "status": "complete"}
