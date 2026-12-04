from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from mfm_research.config import load_yaml
from mfm_research.data import EvaluationRecord, iter_jsonl


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def token_f1(prediction: str, reference: str) -> float:
    predicted = _normalize(prediction).split()
    expected = _normalize(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    common = Counter(predicted) & Counter(expected)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def load_eval_records(path: str) -> list[EvaluationRecord]:
    records = [EvaluationRecord.model_validate(value) for _, value in iter_jsonl(path)]
    if not records:
        raise ValueError(f"No evaluation records found in {path}")
    ids = [record.id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evaluation record IDs")
    return records


def run_evaluation(config: dict[str, Any]) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = config["model"]
    data_cfg = config["data"]
    gen_cfg = config.get("generation", {})
    records = load_eval_records(data_cfg["input_file"])

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["name_or_path"],
        revision=model_cfg.get("revision"),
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
        revision=model_cfg.get("revision"),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        torch_dtype=dtype,
    )
    adapter_path = model_cfg.get("adapter_path")
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    rows: list[dict[str, Any]] = []
    for record in records:
        prompt = record.prompt
        if getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
                do_sample=bool(gen_cfg.get("do_sample", False)),
                temperature=float(gen_cfg.get("temperature", 1.0)),
                top_p=float(gen_cfg.get("top_p", 1.0)),
                pad_token_id=tokenizer.pad_token_id,
            )
        completion = generated[0, inputs["input_ids"].shape[1]:]
        prediction = tokenizer.decode(completion, skip_special_tokens=True).strip()
        rows.append({
            "id": record.id,
            "prediction": prediction,
            "reference": record.reference,
            "exact_match": _normalize(prediction) == _normalize(record.reference),
            "token_f1": token_f1(prediction, record.reference),
        })

    output_path = Path(data_cfg["output_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_name_or_path": model_cfg["name_or_path"],
        "model_revision": model_cfg.get("revision"),
        "adapter_path": adapter_path,
        "count": len(rows),
        "exact_match": sum(row["exact_match"] for row in rows) / len(rows),
        "mean_token_f1": sum(row["token_f1"] for row in rows) / len(rows),
        "records": rows,
        "metric_warning": "Exact match and token F1 are lexical diagnostics, not clinical-quality or safety metrics.",
    }
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic generation evaluation.")
    parser.add_argument("--config", default="configs/evaluation.yaml")
    args = parser.parse_args()
    output = run_evaluation(load_yaml(args.config))
    print(f"Evaluation report saved to {output}")


if __name__ == "__main__":
    main()
