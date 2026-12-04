# Data governance checklist

A record is ineligible for training or evaluation unless all required fields are present and approved.

| Field | Requirement |
|---|---|
| `record_id` | Stable, non-identifying unique ID |
| `source_name` / `source_uri` | Traceable origin |
| `license_or_rights` | Explicit use rights; no assumption from public availability |
| `privacy_class` | Public, de-identified, synthetic, restricted, or prohibited |
| `approval_status` | Approved for the exact intended purpose |
| `collection_or_release_date` | Date or documented unknown |
| `schema_version` | Versioned record contract |
| `transformations` | Reproducible preprocessing lineage |
| `split` | Train, validation, or test with leakage controls |

## Hard stops

- No credentials, access tokens, or secrets in source control.
- No identifiable patient data in public repositories, issues, logs, or model cards.
- No use of data whose license or permitted purpose is unclear.
- No test-set tuning or repeated peeking at held-out labels.
- No clinical deployment based only on benchmark scores.

Use synthetic fixtures for CI. Store restricted data outside Git with access controls, encryption, retention limits, and audit logging.
