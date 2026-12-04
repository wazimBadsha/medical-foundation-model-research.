# Medical Foundation Model Research

An independent, reproducible research and engineering project exploring medical language-model adaptation, evidence-grounded tool use, response verification, and efficient model systems.

**Status: research and implementation in progress.** This repository is not an official LingSante implementation, does not reproduce LingSante's undisclosed training recipe, and does not claim clinical validation.

## Research scope

1. **Language-model adaptation** — establish an open-weight baseline, then evaluate domain-adaptation and supervised fine-tuning experiments.
2. **Independent response verification** — investigate evidence support, safety policy adherence, numerical consistency, and escalation behavior separately from generation.
3. **Agent evaluation** — build deterministic, mock-first tool environments and measure retrieval and tool-use reliability.
4. **Systems engineering** — measure training throughput, GPU memory, inference latency, cost, and scaling behavior.
5. **Research provenance** — track claims, sources, licenses, dataset approvals, model revisions, configurations, and experiment artifacts.

Physiological time-series modeling (ECG, EEG, PPG, CGM) is intentionally a separate future workstream; it requires its own datasets, preprocessing, model families, and benchmarks.

## Project operating model

The project combines product discovery and roadmap discipline, senior engineering standards, dynamic prioritization, and explicit content provenance. See [the operating model](docs/operating-model.md).

Research orchestration and benchmark execution should be automatable and reproducible. **No-human-in-the-loop applies to routine, bounded research workflows—not to clinical decisions, data-access approvals, security exceptions, or release governance.** No system in this repository is authorized to diagnose, prescribe, or autonomously make patient-care decisions.

## What exists today

The repository contains a lightweight, synthetic-fixture-first implementation baseline: JSONL schema validation, LoRA supervised fine-tuning, assistant-only loss masking (for compatible chat templates), greedy-generation evaluation, local JSONL training metrics, run manifests with model/data/config hashes, a heuristic evidence verifier, and a permission-gated mock tool registry. GitHub Actions runs lint, tests, and synthetic fixture validation. These are engineering prototypes; they do not constitute a trained medical model, clinically meaningful verifier, production agent, or validated medical benchmark. No trained checkpoint or independent medical benchmark result is included here.

## Research principles

- Use only datasets with documented rights, provenance, privacy classification, and approval status.
- Keep patient data and credentials out of Git.
- Separate synthetic development fixtures from approved evaluation data.
- Preserve exact model IDs, revisions, tokenizer versions, seeds, configs, and environment details.
- Report confidence intervals, subgroup limitations, failure cases, and baseline comparisons.
- A verifier is a risk-reduction layer, not proof that a generated answer is clinically safe.
- Require qualified clinical review and appropriate regulatory/privacy review before any clinical use.

## Repository map

```text
.
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── SECURITY.md
├── CITATION.cff
├── research/
│   ├── claim-register.md
│   ├── source-register.md
│   └── upstream-audit.md
└── docs/
    ├── architecture.md
    ├── experiment-plan.md
    ├── data-governance.md
    ├── evaluation-protocol.md
    └── operating-model.md
```

## First milestones

- [ ] Audit upstream model cards, papers, repositories, licenses, and release artifacts.
- [ ] Freeze a baseline model and revision.
- [ ] Add synthetic-only data fixtures and schema validation tests.
- [ ] Implement and test the baseline SFT path.
- [ ] Define held-out evaluation before training.
- [ ] Run baseline and adapted experiments with identical evaluation settings.
- [ ] Publish measured results, limitations, and reproducibility metadata.

See [the experiment plan](docs/experiment-plan.md), [data governance](docs/data-governance.md), and [the evidence register](research/claim-register.md).


## Run the scaffold

Python 3.10+ is required. Install the lightweight validation/test dependencies first:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
~~~

Validate the checked-in synthetic fixtures:

~~~bash
mfm-validate-data --kind sft --input data/examples/train.jsonl
mfm-validate-data --kind evaluation --input data/examples/evaluation.jsonl
pytest
ruff check .
~~~

Install the optional model-training dependencies when a compatible PyTorch environment and sufficient accelerator memory are available:

~~~bash
python -m pip install -e ".[train]"
mfm-train --config configs/sft.yaml
mfm-evaluate --config configs/evaluation.yaml
~~~

Before a real run:

1. Replace mutable model branch references with immutable model commit revisions.
2. Use only approved, rights-cleared data; the checked-in examples are synthetic arithmetic fixtures, not medical data.
3. Review GPU memory requirements and choose batch size, sequence length, and precision for the actual hardware.
4. Set a distinct output directory for each experiment and preserve the generated run manifest.
5. Define task-specific metrics and inspect failure cases; lexical exact match and token F1 are not clinical-quality or safety measures.

Assistant-only loss masking is enabled in the SFT configuration. It requires a tokenizer chat template that returns an assistant-token mask; the pipeline fails closed rather than silently reverting to full-sequence loss. The configured model revision is a placeholder and must be replaced with an immutable upstream commit SHA before training. Training has not been run or validated on accelerator hardware.

## Current implementation status

Implemented (code present; subject to CI verification): JSONL schema validation and duplicate-ID checks; configurable LoRA/SFT training; assistant-only loss-mask helper with fail-closed behavior; deterministic greedy-generation evaluation and lexical diagnostic metrics; local JSONL training metrics; run manifests with SHA-256 fingerprints and pinned model revision validation; heuristic evidence-verifier prototype; permission-gated deterministic mock-tool registry; synthetic fixtures and unit tests.

Not yet implemented or validated: approved medical dataset ingestion; remote/immutable artifact storage; a semantic or clinically validated verifier; robust medical benchmark suites and expert adjudication; production agent orchestration or real external tool integrations; distributed training; an actual training run/checkpoint; performance measurements; and clinical validation. The verifier's lexical overlap score is only a weak diagnostic and must never be interpreted as evidence of medical correctness or safety.
