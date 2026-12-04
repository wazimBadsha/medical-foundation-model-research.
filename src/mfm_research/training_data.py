from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from mfm_research.data import SFTRecord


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


def tokenize_record(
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
            return {
                "input_ids": input_ids,
                "attention_mask": list(encoded["attention_mask"]),
                "labels": labels,
            }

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
    text = "\\n".join(f"{item['role'].upper()}: {item['content']}" for item in messages)
    encoded = tokenizer(text, truncation=True, max_length=max_length, padding=False)
    input_ids = list(encoded["input_ids"])
    return {
        "input_ids": input_ids,
        "attention_mask": list(encoded["attention_mask"]),
        "labels": input_ids.copy(),
    }
