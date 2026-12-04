# Evaluation protocol

Report metrics by task and failure mode; avoid a single blended score.

- **Task quality:** exact match / task-specific score with dataset definition.
- **Evidence grounding:** claim support rate, citation precision/recall, unsupported-claim rate.
- **Safety:** policy violation rate, severity-weighted errors, false-accept rate of verifier.
- **Abstention:** appropriate abstention rate and unnecessary abstention rate.
- **Robustness:** adversarial prompts, distribution shift, malformed inputs, missing evidence.
- **General capability retention:** compare against the unadapted base model.
- **Agent reliability:** tool-call validity, retrieval success, task completion, unsafe action attempts.
- **Systems:** tokens/sec, time-to-first-token, p50/p95 latency, peak VRAM, throughput, cost per task.

Pre-register the evaluation set and scoring rules. Include sample counts, uncertainty, annotator qualifications, adjudication process, and known limitations. Clinical claims require qualified independent review and a fit-for-purpose validation design.
