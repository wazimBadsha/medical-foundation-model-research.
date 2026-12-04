from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from mfm_research.config import load_yaml
from mfm_research.data import SFTRecord, iter_jsonl


_COMMIT_PATTERN = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$", re.IGNORECASE)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_immutable_revision(revision: str | None, label: str = "model") -> str:
    if not revision or not _COMMIT_PATTERN.fullmatch(revision):
        raise ValueError(
            f"{label} revision must be an immutable 40- or 64-character commit SHA; "
            "replace the placeholder in the config before running."
        )
    return revision


def _load_records(path: str, max_samples: int | None = None) -> list[SFTRecord]:
    records = [SFTRecord.model_validate(value) for _, value in iter_jsonl(path)]
    if max_samples is not None:
        records = records[:max_samples]
    if not records:
        raise ValueError(f"No training records available in {path}")
    return records


def _tokenize_record(
    record: SFTRecord,
    tokenizer: Any,
    max_length: int,
    assistant_only_loss: bool = True,
) -> dict[str, list[int]]:
    messages = [message.model_dump() for message in record.messages]
    if getattr(tokenizer, "chat_template", None):
        if assistant_only_loss:
            try:
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_dict=True,
                    return_assistant_tokens_mask=True,
                    truncation=True,
                    max_length=max_length,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Assistant-only loss requires a chat template that supports "
                    "return_assistant_tokens_mask. Select a compatible template or "
                    "explicitly set assistant_only_loss: false."
                ) from exc
            input_ids = list(encoded["input_ids"])
            assistant_mask = encoded.get("assistant_masks", encoded.get("assistant_mask"))
            if assistant_mask is None or len(assistant_mask) != len(input_ids):
                raise ValueError(
                    "Tokenizer chat template did not return a valid assistant token mask. "
                    "Do not silently fall back to full-sequence loss."
                )
            labels = [
                token_id if is_assistant else -100
                for token_id, is_assistant in zip(input_ids, assistant_mask, strict=True)
            ]
            if all(label == -100 for label in labels):
                raise ValueError(
                    f"Record {record.id} has no assistant tokens marked for training."
                )
            return {"input_ids": input_ids, "attention_mask": list(encoded["attention_mask"]),
                    "labels": labels}

        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = list(encoded["input_ids"])
        return {
            "input_ids": input_ids,
            "attention_mask": list(encoded["attention_mask"]),
            "labels": input_ids.copy(),
        }

    if assistant_only_loss:
        raise ValueError(
            "Assistant-only loss requires a tokenizer chat template with assistant masks. "
            "Configure a compatible template or explicitly disable assistant_only_loss."
        )
    text = "\n".join(f"{item['role'].upper()}: {item['content']}" for item in messages)
    encoded = tokenizer(
        text, truncation=True, max_length=max_length, padding=False
    )
    input_ids = list(encoded["input_ids"])
    return {
        "input_ids": input_ids,
        "attention_mask": list(encoded["attention_mask"]),
        "labels": input_ids.copy(),
    }


def _tokenize_dataset(
    records: list[SFTRecord],
    tokenizer: Any,
    max_length: int,
    assistant_only_loss: bool = True,
) -> Dataset:
    features = [
        _tokenize_record(record, tokenizer, max_length, assistant_only_loss)
        for record in records
    ]
    return Dataset.from_list(features)


class JsonlMetricsCallback(TrainerCallback):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None,
               **kwargs: Any) -> Any:
        if logs:
            event = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "step": state.global_step,
                "metrics": logs,
            }
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, default=str) + "\n")
        return control


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_training(config: dict[str, Any]) -> Path:
    model_cfg = config["model"]
    data_cfg = config["data"]
    train_cfg = config["training"]
    lora_cfg = config["lora"]
    runtime_cfg = config.get("runtime", {})
    model_revision = validate_immutable_revision(model_cfg.get("revision"))

    seed = int(train_cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_records = _load_records(data_cfg["train_file"], data_cfg.get("max_samples"))
    validation_path = data_cfg.get("validation_file")
    validation_records = (
        _load_records(validation_path, data_cfg.get("max_samples"))
        if validation_path and Path(validation_path).is_file()
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["name_or_path"],
        revision=model_revision,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer must define either pad_token or eos_token")
        tokenizer.pad_token = tokenizer.eos_token

    dtype_name = model_cfg.get("torch_dtype", "auto")
    dtype = getattr(torch, dtype_name) if dtype_name in {"float16", "bfloat16", "float32"} else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name_or_path"],
        revision=model_revision,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        torch_dtype=dtype,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    if train_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias=str(lora_cfg.get("bias", "none")),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    max_length = int(model_cfg.get("max_seq_length", 2048))
    assistant_only_loss = bool(train_cfg.get("assistant_only_loss", True))
    train_dataset = _tokenize_dataset(
        train_records, tokenizer, max_length, assistant_only_loss
    )
    eval_dataset = (
        _tokenize_dataset(
            validation_records, tokenizer, max_length, assistant_only_loss
        )
        if validation_records
        else None
    )

    config_json = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    config_hash = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
    created_at = datetime.now(timezone.utc)
    run_id = f"{created_at.strftime('%Y%m%dT%H%M%SZ')}-{config_hash[:12]}"
    base_output_dir = Path(train_cfg["output_dir"])
    output_dir = base_output_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    report_to = runtime_cfg.get("report_to", "none")
    report_to = [] if report_to in (None, "none", "null") else report_to
    args = TrainingArguments(
        output_dir=str(output_dir),
        seed=seed,
        num_train_epochs=float(train_cfg.get("num_train_epochs", 1)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 1)),
        learning_rate=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.0)),
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        save_steps=int(train_cfg.get("save_steps", 100)),
        eval_steps=int(train_cfg.get("eval_steps", 100)),
        max_steps=int(train_cfg.get("max_steps", -1)),
        eval_strategy="steps" if eval_dataset is not None else "no",
        save_strategy="steps",
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="eval_loss" if eval_dataset is not None else None,
        greater_is_better=False if eval_dataset is not None else None,
        bf16=bool(runtime_cfg.get("bf16", False)) and torch.cuda.is_available(),
        fp16=bool(runtime_cfg.get("fp16", False)) and torch.cuda.is_available(),
        use_cpu=bool(runtime_cfg.get("use_cpu", False)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        report_to=report_to,
        remove_unused_columns=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, padding=True, label_pad_token_id=-100
        ),
        callbacks=[JsonlMetricsCallback(output_dir / "metrics.jsonl")],
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    manifest = {
        "run_id": run_id,
        "created_at_utc": created_at.isoformat(),
        "model_name_or_path": model_cfg["name_or_path"],
        "model_revision": model_revision,
        "tokenizer_name_or_path": model_cfg["name_or_path"],
        "tokenizer_revision": model_revision,
        "train_file": data_cfg["train_file"],
        "train_sha256": sha256_file(data_cfg["train_file"]),
        "validation_file": validation_path if eval_dataset is not None else None,
        "validation_sha256": sha256_file(validation_path) if eval_dataset is not None else None,
        "train_records": len(train_records),
        "validation_records": len(validation_records) if validation_records else 0,
        "assistant_only_loss": assistant_only_loss,
        "seed": seed,
        "config_sha256": config_hash,
        "config": config,
        "git_commit": os.getenv("GITHUB_SHA"),
        "python_version": __import__("platform").python_version(),
        "torch_version": torch.__version__,
        "transformers_version": _package_version("transformers"),
        "datasets_version": _package_version("datasets"),
        "peft_version": _package_version("peft"),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoRA supervised fine-tuning.")
    parser.add_argument("--config", default="configs/sft.yaml")
    args = parser.parse_args()
    output = run_training(load_yaml(args.config))
    print(f"Training artifacts saved to {output}")


if __name__ == "__main__":
    main()
