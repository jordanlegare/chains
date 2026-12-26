# Chains 2.0 implementation tracker

Preserve the existing CLI, portable snapshots, checkpoint compatibility and advisory-only operation. Do not claim real-world performance from synthetic data. Keep the plant truth separate from telemetry available to policies. No new model or policy is a default until it passes comparative evidence.

| Milestone | Status | Acceptance gate |
|---|---|---|
| M0 Public kernel API | Local tests passed, hosted CI pending | Library and CLI use identical fleet code; checkpoint replay equivalence; numeric schema validation |
| M1 Deterministic simulation | World v2 paired replay passed locally | Live fleet engine, logical budgets, paired phases and versioned world manifest with independent type and phase streams |
| M2 Vector-state neural chains | Experimental, gradients and synthetic holdout checked | Legacy format retained; held-out accuracy, resource and gradient tests |
| M3 Temporal learning and calibrated uncertainty | Partial, 90% coverage missed in four families | Causal features, time-series split, interval coverage and abstention |
| M4 Physical plant models | Reduced-order prototypes, independent validation missing | Units, bounds, timestep convergence and independent validation for six families |
| M5 Faults and dependencies | Synthetic graph and missing-data tests passed | Hidden fault truth, missing telemetry, correlated failures and graph invariants |
| M6 Scientific benchmark suite | 16 paired seeds, deterministic rerun passed | Paired seeds, condition baseline, EWMA/RLS/Kalman and oracle; confidence intervals; no leakage |
| M7 Topology optimization | Width 1–4 ablation and rollback tested | Bounded growth, ablation and rollback |
| M8 Scale and performance | Measured locally through 4,096 assets | Measure throughput, p95 latency, RSS and checkpoint size at progressively larger fleets |
| M9 Industrial integrations | Motor CSV adapter, local tests passed | Read-only timestamped, unit-aware replay and data quality checks |
| M10 Decision optimization | Synthetic equal-batch comparison run | Compare at equal delivered output; report cost, false alarms and constraints |
| M11 Real-world release gate | Blocked on independent records and risk validation | Independent dated service records, calibrated risk, safe fallback and documented limitations |

## Verification

Run cargo test --locked and node tests/workforce.cjs. Compare fixed, condition and Chains policies under paired seeds. Do not mark milestones verified without actual passing evidence. Regenerate world/workforce HTML and update historical figures only after running the new engine. No automatic equipment actuation is authorized.


## Local evidence and open gates

Run `cargo test --locked --example lab` alongside the standard checks. The opt-in [lab](examples/lab/main.rs) shares the fleet API. Keep its vector model separate from portable snapshots. Compare the two [720-hour](reports/world-720.html) [views](reports/workforce-720.html) with the Node test. The older root reports predate scenario v2.

- [Paired trials and forecasts](reports/bench.json) include seed-level costs, constraint violations, held-out errors, interval coverage and abstentions. The Chains versus condition cost interval includes zero. Keep all defaults unchanged.
- [Scale measurements](reports/scale.json) cover one local release build. Remeasure on deployment hardware.
- M3 needs additional calibration on new chronological splits. M4 needs independent measurements for each family. M9 covers hourly motor CSV only.
- M11 stays closed. No independent dated service dataset was available. Validate forecast provenance, coverage of non-failure periods and risk calibration with the equipment owner. Keep the existing maintenance schedule and human review during any evaluation. The audit cannot authorize release or actuation.
