# Experiment plan

## Phase 0 — upstream audit
Create a claim-to-source register for every architecture, dataset, training-stage, context-length, and benchmark statement. Inspect exact release artifacts and license files rather than relying only on repository metadata or README badges.

**Exit criteria:** each public claim has a primary source, artifact/version, date checked, and confidence label.

## Phase 1 — baseline
Select one open-weight checkpoint and pin its exact revision. Establish prompt formats, deterministic decoding settings where possible, held-out tasks, and baseline metrics before adaptation.

**Record:** model/revision, tokenizer/revision, dataset fingerprints, code commit, config, seed, GPU type/count, peak memory, throughput, latency, and software versions.

## Phase 2 — supervised adaptation
Use approved, rights-cleared data only. Validate schema and provenance before tokenization. Split by source/patient/entity where relevant to reduce leakage. Compare baseline and adapted model on the same held-out set.

## Phase 3 — verifier
Build a separately evaluated verifier for evidence entailment, unsupported claims, policy violations, numerical consistency, and abstention. Include adversarial and out-of-distribution cases.

## Phase 4 — agent tools
Use mock tools with deterministic responses first. Measure tool selection, argument validity, evidence retrieval quality, task completion, unsafe action attempts, latency, and cost.

## Phase 5 — preference optimization / RL / distillation
Do not add algorithms for novelty. Introduce DPO, GRPO, or distillation only when there is a well-defined objective, reliable preference/reward signal, and a baseline showing why the method is needed.

## Reporting
Publish exact sample sizes, confidence intervals where appropriate, subgroup coverage, data limitations, error taxonomy, and negative results. Never present synthetic fixture performance as medical capability.
