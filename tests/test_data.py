import json

import pytest

from mfm_research.data import validate_evaluation_file, validate_sft_file


def test_valid_sft_file(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({
        "id": "one",
        "messages": [
            {"role": "user", "content": "Question?"},
            {"role": "assistant", "content": "Answer."},
        ],
    }) + "\n", encoding="utf-8")
    assert validate_sft_file(path) == 1


def test_duplicate_sft_ids_are_rejected(tmp_path):
    path = tmp_path / "train.jsonl"
    record = {
        "id": "duplicate",
        "messages": [
            {"role": "user", "content": "Question?"},
            {"role": "assistant", "content": "Answer."},
        ],
    }
    path.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate record id"):
        validate_sft_file(path)


def test_unknown_fields_are_rejected(tmp_path):
    path = tmp_path / "eval.jsonl"
    path.write_text(json.dumps({
        "id": "one", "prompt": "Question", "reference": "Answer", "extra": "nope"
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid evaluation record"):
        validate_evaluation_file(path)


def test_invalid_json_is_rejected(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        validate_sft_file(path)
