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

The initial project plan describes a Qwen3-compatible supervised fine-tuning scaffold with dataset governance checks, adapter-aware evaluation, and a vLLM serving path. This repository currently contains the research plan and governance documentation; implementation components must be added and tested before they are represented as available. No trained checkpoint or independent medical benchmark result is included here.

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
