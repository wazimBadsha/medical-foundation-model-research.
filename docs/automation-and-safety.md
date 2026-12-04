# Automation and safety contract

## Unattended, bounded workflows
The following may run automatically in isolated environments using synthetic or explicitly approved data:
- Formatting, static analysis, and tests
- Schema and provenance validation
- Deterministic benchmark runs
- Report and experiment-manifest generation
- Regression comparisons against pinned baselines

## Mandatory stop conditions
Stop execution and require authorized review when:
- Dataset rights, privacy classification, or approval status is missing or ambiguous
- A workflow attempts to access patient-identifiable or restricted data outside its approved boundary
- A tool requests broader permissions than its declared contract
- Evidence is insufficient for a high-impact claim
- A workflow proposes clinical action, diagnosis, prescription, or patient-facing deployment

## Fail-closed behavior
On a stop condition, do not guess, silently downgrade controls, or continue with partial authorization. Emit a structured event with the reason, affected artifact, and reproducibility metadata.

## Important distinction
"No human in the loop" is an execution preference for safe, repeatable research automation. It is not a waiver of human accountability, clinical oversight, privacy obligations, or release governance.
