# Chains 2.0 implementation tracker

Preserve the existing CLI, portable snapshots, checkpoint compatibility and advisory-only operation. Do not claim real-world performance from synthetic data. Keep the plant truth separate from telemetry available to policies. No new model or policy is a default until it passes comparative evidence.

| Milestone | Status | Acceptance gate |
|---|---|---|
| M0 Public kernel API | Implemented, pending CI | Library and CLI use identical fleet code; checkpoint replay equivalence; numeric schema validation |
| M1 Deterministic simulation | Partial | Live fleet engine used by world runner; logical budgets; reproducible paired workloads, scenario manifests and independent seeded RNG streams still needed |
| M2 Vector-state neural chains | Pending | Legacy format retained; held-out accuracy, resource and gradient tests |
| M3 Temporal learning and calibrated uncertainty | Pending | Causal features, time-series split, interval coverage and abstention |
| M4 Physical plant models | Pending | Units, bounds, timestep convergence and independent validation for six families |
| M5 Faults and dependencies | Pending | Hidden fault truth, missing telemetry, correlated failures and graph invariants |
| M6 Scientific benchmark suite | Pending | Paired seeds, condition baseline, EWMA/RLS/Kalman and oracle; confidence intervals; no leakage |
| M7 Topology optimization | Pending | Bounded growth, ablation and rollback |
| M8 Scale and performance | Pending | Measure throughput, p95 latency, RSS and checkpoint size at progressively larger fleets |
| M9 Industrial integrations | Pending | Read-only timestamped, unit-aware replay and data quality checks |
| M10 Decision optimization | Pending | Compare at equal delivered output; report cost, false alarms and constraints |
| M11 Real-world release gate | Pending | Independent dated service records, calibrated risk, safe fallback and documented limitations |

## Verification

Run cargo test --locked and node tests/workforce.cjs. Compare fixed, condition and Chains policies under paired seeds. Do not mark milestones verified without actual passing evidence. Regenerate world/workforce HTML and update historical figures only after running the new engine. No automatic equipment actuation is authorized.
