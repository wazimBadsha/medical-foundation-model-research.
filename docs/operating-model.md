# Project operating model

This project incorporates four complementary working frameworks: product design, engineering discipline, dynamic prioritization, and content memory/provenance. They are operating principles for one research program, not separate products or repositories.

## 1. Product design and discovery

- Define a target user, research problem, measurable outcome, and explicit non-goals for every milestone.
- Maintain a concise product/research brief and decision log.
- Validate workflows with reproducible experiments before expanding scope.
- Prioritize usability of the research artifacts: clear setup, deterministic commands, interpretable reports, and documented limitations.

## 2. Engineering standards

- Prefer modular, typed, testable components with explicit contracts.
- Preserve reproducibility through pinned dependencies, model revisions, configuration hashes, and deterministic fixtures.
- Apply secure-by-default handling for secrets, datasets, model artifacts, and tool permissions.
- Add unit, integration, regression, and adversarial tests appropriate to each component.
- Measure performance and operational behavior rather than relying on intuition.

## 3. Dynamic prioritization and execution

Prioritize work using research value, risk reduction, dependency readiness, implementation effort, and evidence quality. Re-score when new evidence arrives.

A milestone is ready to start only when its question, inputs, owner, acceptance criteria, and safety constraints are explicit. A milestone is complete only when its artifacts, tests, measurements, and limitations are recorded.

## 4. Content memory and provenance

Every important claim, decision, dataset, model, benchmark, and generated artifact must be traceable to its source and version. Use the claim register, source register, experiment manifests, and decision log to preserve context across iterations.

Never turn an inference into a fact by repetition. Preserve uncertainty and conflicting evidence.

## 5. Automation boundary: no human in routine execution loops

Routine, bounded research workflows should run unattended where technically safe: linting, tests, synthetic-data validation, benchmark execution, report generation, and reproducibility checks.

Human approval remains mandatory for:
- Accessing or releasing restricted or patient-level data
- Changing privacy, security, or tool-permission boundaries
- Resolving uncertain data rights or licensing
- Clinical interpretation, patient-facing use, or deployment decisions
- Publishing claims that imply clinical effectiveness or validation

The system must fail closed on missing provenance, policy violations, permission errors, or uncertain evidence. Automation does not confer clinical authority.

## Definition of done

A research change is done when:
1. The hypothesis and acceptance criteria are recorded.
2. Inputs and provenance are versioned.
3. Tests pass in a clean environment.
4. Results include baselines and failure analysis.
5. Resource and latency metrics are captured where relevant.
6. Limitations and unresolved risks are documented.
7. The claim register is updated before public claims change.
