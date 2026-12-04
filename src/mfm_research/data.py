from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    role: str = Field(pattern=r"^(system|user|assistant)$")
    content: str = Field(min_length=1)


class SFTRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(min_length=1)
    messages: list[Message] = Field(min_length=2)


class EvaluationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    reference: str = Field(min_length=1)


def iter_jsonl(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{source}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(value, dict):
                raise TypeError(f"{source}:{line_number}: each JSONL row must be an object")
            yield line_number, value


def validate_sft_file(path: str | Path) -> int:
    count = 0
    seen_ids: set[str] = set()
    for line_number, value in iter_jsonl(path):
        try:
            record = SFTRecord.model_validate(value)
        except ValidationError as exc:
            raise ValueError(f"Invalid SFT record at line {line_number}: {exc}") from exc
        if record.id in seen_ids:
            raise ValueError(f"Duplicate record id at line {line_number}: {record.id}")
        seen_ids.add(record.id)
        if not any(message.role == "assistant" for message in record.messages):
            raise ValueError(f"Record {record.id} must contain an assistant message")
        count += 1
    if count == 0:
        raise ValueError(f"No records found in {path}")
    return count


def validate_evaluation_file(path: str | Path) -> int:
    count = 0
    seen_ids: set[str] = set()
    for line_number, value in iter_jsonl(path):
        try:
            record = EvaluationRecord.model_validate(value)
        except ValidationError as exc:
            raise ValueError(f"Invalid evaluation record at line {line_number}: {exc}") from exc
        if record.id in seen_ids:
            raise ValueError(f"Duplicate record id at line {line_number}: {record.id}")
        seen_ids.add(record.id)
        count += 1
    if count == 0:
        raise ValueError(f"No records found in {path}")
    return count
