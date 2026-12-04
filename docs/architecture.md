# Architecture and boundaries

## System view

```text
Approved, versioned data
        |
        v
Validation + provenance + privacy gates
        |
        v
Model adaptation pipeline -----> immutable experiment manifest
        |
        v
Candidate language model
        |
        +----> retrieval / mock-first tools
        |
        v
Independent response verifier
        |
        +----> accept with evidence
        +----> revise / retrieve more
        +----> abstain / escalate
        |
        v
Audited API and evaluation reports
```

## Component responsibilities

### Language model
Owns language generation, summarization, and proposed tool calls. It must not be treated as its own safety authority.

### Response verifier
Evaluates structured claims against retrieved evidence and explicit policies. Track false accepts and false rejects separately. The verifier can itself fail and must be evaluated adversarially.

### Agent environment
Start with deterministic mocks. Each tool should have a typed input/output schema, bounded permissions, timeouts, audit events, and replayable fixtures. Add real read-only integrations only after threat modeling and approval.

### Data and experiment governance
Every dataset record should carry source, rights/license, collection date, privacy class, approval status, schema version, and transformation lineage. Every run should record model and tokenizer revisions, code commit, config hash, seed, hardware, software versions, and dataset fingerprints.

## Explicit non-goals for the first release

- Recreating LingSante's undisclosed private corpus or hyperparameters.
- Reproducing a 560B-parameter hybrid architecture by fine-tuning an 8B model.
- Clinical diagnosis, treatment recommendations, or autonomous care decisions.
- Claiming clinical validation from unit tests or small public benchmarks.
