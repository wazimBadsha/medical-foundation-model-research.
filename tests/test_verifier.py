from mfm_research.verifier import VerificationRecord, verify_record


def test_verifier_marks_matching_evidence_as_heuristically_supported():
    record = VerificationRecord.model_validate({
        "id": "case-1",
        "answer": "The result is four.",
        "claims": [{"text": "The result is four", "evidence_ids": ["E1"]}],
        "evidence": [{"id": "E1", "text": "The result is four", "source": "synthetic"}],
    })
    result = verify_record(record)
    assert result["overall_status"] == "heuristically_supported"
    assert result["claims"][0]["status"] == "supported_heuristic"


def test_verifier_requires_existing_evidence():
    record = VerificationRecord.model_validate({
        "id": "case-2",
        "answer": "Unsupported claim.",
        "claims": [{"text": "Unsupported claim", "evidence_ids": ["missing"]}],
        "evidence": [],
    })
    result = verify_record(record)
    assert result["overall_status"] == "review_required"
    assert result["claims"][0]["unknown_evidence_ids"] == ["missing"]
