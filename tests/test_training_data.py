from pathlib import Path

import pytest

from mfm_research.data import SFTRecord
from mfm_research.training_data import sha256_file, tokenize_record, validate_immutable_revision


class FakeChatTokenizer:
    chat_template = "fake"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["return_assistant_tokens_mask"] is True
        return {
            "input_ids": [10, 11, 12, 13],
            "attention_mask": [1, 1, 1, 1],
            "assistant_masks": [0, 0, 1, 1],
        }


def sample_record():
    return SFTRecord.model_validate({
        "id": "train-1",
        "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ],
    })


def test_assistant_only_mask_excludes_prompt_tokens():
    result = tokenize_record(sample_record(), FakeChatTokenizer(), 128)
    assert result["labels"] == [-100, -100, 12, 13]


def test_assistant_only_mask_fails_closed_without_mask():
    class IncompatibleTokenizer:
        chat_template = "unsupported"

        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": [1, 2], "attention_mask": [1, 1]}

    with pytest.raises(ValueError, match="assistant token mask"):
        tokenize_record(sample_record(), IncompatibleTokenizer(), 128)


def test_revision_must_be_immutable_sha():
    assert validate_immutable_revision("a" * 40) == "a" * 40
    with pytest.raises(ValueError, match="immutable"):
        validate_immutable_revision("main")


def test_sha256_file_is_stable(tmp_path: Path):
    source = tmp_path / "data.jsonl"
    source.write_text('{"id":"x"}\n', encoding="utf-8")
    assert sha256_file(source) == sha256_file(source)
