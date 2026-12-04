from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mfm_research.data import iter_jsonl


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


class VerificationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    claims: list[Claim] = Field(min_length=1)
    evidence: list[Evidence] = Field(default_factory=list)


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def lexical_support(claim: str, evidence_text: str) -> float:
    claim_terms = _terms(claim)
    evidence_terms = _terms(evidence_text)
    if not claim_terms:
        return 0.0
    return len(claim_terms & evidence_terms) / len(claim_terms)


def verify_record(record: VerificationRecord, threshold: float = 0.25) -> dict[str, Any]:
    evidence_by_id = {item.id: item for item in record.evidence}
    results = []
    for claim in record.claims:
        selected = [evidence_by_id[item] for item in claim.evidence_ids if item in evidence_by_id]
        unknown_ids = [item for item in claim.evidence_ids if item not in evidence_by_id]
        if not selected:
            status, best_score = "insufficient_evidence", 0.0
        else:
            best_score = max(lexical_support(claim.text, item.text) for item in selected)
            status = "supported_heuristic" if best_score >= threshold else "unsupported_heuristic"
        results.append({
            "claim": claim.text,
            "status": status,
            "best_lexical_overlap": round(best_score, 4),
            "evidence_ids": claim.evidence_ids,
            "unknown_evidence_ids": unknown_ids,
            "sources": [item.source for item in selected],
        })
    all_supported = all(item["status"] == "supported_heuristic" for item in results)
    return {
        "id": record.id,
        "overall_status": "heuristically_supported" if all_supported else "review_required",
        "claims": results,
        "limitations": (
            "Lexical overlap is a weak heuristic. This prototype does not establish entailment, "
            "medical correctness, safety, or clinical validity."
        ),
    }


def run_verification(input_path: str, output_path: str, threshold: float = 0.25) -> Path:
    results = []
    for line_number, value in iter_jsonl(input_path):
        try:
            record = VerificationRecord.model_validate(value)
        except ValidationError as exc:
            raise ValueError(f"Invalid verifier record at line {line_number}: {exc}") from exc
        results.append(verify_record(record, threshold))
    if not results:
        raise ValueError(f"No verification records found in {input_path}")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"count": len(results), "results": results}, indent=2) + "\n",
                      encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the prototype evidence verifier.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="artifacts/verifier/results.json")
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    output = run_verification(args.input, args.output, args.threshold)
    print(f"Verifier report saved to {output}")


if __name__ == "__main__":
    main()
