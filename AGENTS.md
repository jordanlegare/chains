# Chains 2.0 implementation tracker

Preserve the existing CLI, portable snapshots, checkpoint compatibility and advisory-only operation. Do not claim real-world performance from synthetic data. Keep the plant truth separate from telemetry available to policies. No new model or policy is a default until it passes comparative evidence.

| Milestone | Status | Acceptance gate |
|---|---|---|
| M0 Public kernel API | Local tests and [Linux and Windows CI](https://github.com/jordanlegare/chains/actions/runs/51904732369) passed at `081087d` | Library and CLI use identical fleet code; checkpoint replay equivalence; numeric schema validation |
| M1 Deterministic simulation | World v2 paired replay passed locally | Live fleet engine, logical budgets, paired phases and versioned world manifest with independent type and phase streams |
| M2 Vector-state neural chains | Experimental, gradients and synthetic holdout checked | Legacy format retained; held-out accuracy, resource and gradient tests |
| M3 Temporal learning and calibrated uncertainty | Partial, 90% coverage missed in four families | Causal features, time-series split, interval coverage and abstention |
| M4 Physical plant models | Reduced-order prototypes, independent validation missing | Units, bounds, timestep convergence and independent validation for six families |
| M5 Faults and dependencies | Synthetic graph and missing-data tests passed | Hidden fault truth, missing telemetry, correlated failures and graph invariants |
| M6 Scientific benchmark suite | Original 16-seed benchmark reproduced, 64-pair challenge and 512-pair exposure study recorded | Paired seeds, condition baseline, EWMA/RLS/Kalman and oracle; confidence intervals; no leakage |
| M7 Topology optimization | Width 1–4 ablation and rollback tested | Bounded growth, ablation and rollback |
| M8 Scale and performance | Measured locally through 4,096 assets | Measure throughput, p95 latency, RSS and checkpoint size at progressively larger fleets |
| M9 Industrial integrations | Motor CSV adapter, local tests passed | Read-only timestamped, unit-aware replay and data quality checks |
| M10 Decision optimization | Exposure beat tuned condition and rate baselines on 512 synthetic pairs | Compare at equal delivered output; report cost, false alarms and constraints |
| M11 Real-world release gate | Blocked on independent records and risk validation | Independent dated service records, calibrated risk, safe fallback and documented limitations |

## Next milestones

Start with M12 in the opt-in lab. M12–M21 are planned work. M11 remains the release gate throughout.

| Milestone | Priority | Acceptance criteria |
|---|---|---|
| M12 Neural Chains versus exposure regression | P0 | Run the vector model as a maintenance policy. Compare it with frozen exposure regression, both tuned condition baselines and tuned rate alone under the paired protocol below. Include a comparison at matched thresholds to isolate the estimator's contribution. |
| M13 Unfamiliar operating conditions | P0 | Hold out entire demand patterns and degradation mechanisms from fitting and tuning. Score frozen policies separately on each and identify where the advantage disappears. |
| M14 Sensor noise and drift | P0 | Vary noise, bias, gradual drift and missing bursts independently and together. Report failures, abstentions and cost by severity. Test that missing telemetry suppresses early requests and service resets confirmation. |
| M15 Cost sensitivity | P0 | Rescore identical events over a documented range of inspection, planned service, failure and downtime costs. Report break-even points and policy ranking changes. |
| M16 Interval calibration (M3) | P0 | Separate fitting, calibration and evaluation chronologically. Check 90% coverage per family on fresh data and report sample counts, interval widths and abstentions. Verify fallback when the interval spans the decision threshold. |
| M17 Remaining useful life | P1 | Forecast time to failure for each family using only prior observations. Compare error and warning lead time with rate extrapolation. Handle preventive service and end-of-run censoring explicitly. |
| M18 Changing equipment wear rates | P1 | Introduce gradual and abrupt wear-rate changes during operation. Compare adaptive and frozen models on recovery time, error, failures and cost. |
| M19 Sustained fleet scale (M8) | P1 | Run through 10,000 and 100,000 assets with ongoing learning, saves and restarts. Record hardware, duration, throughput, p95 latency, RSS trend and checkpoint size. Verify replay equivalence after restart. |
| M20 Historical industrial replay | P1 | Replay independent dated telemetry and service records, including failure-free periods. Verify forecast timestamps and evaluate calibration and warning lead time on later records. Document missing outcomes and limits of retrospective comparisons. |
| M21 Read-only industrial adapters (M9) | P2 | Extend beyond hourly motor CSV. Test unit conversion, timestamp ordering, gaps, duplicates, invalid readings and replay equivalence against normalized fixtures. Keep equipment writes disabled. |

### Paired evaluation protocol

Use disjoint fitting, tuning and evaluation data. Record seed ranges and workload definitions before scoring. Freeze models, thresholds and any online update rules before evaluating fresh paired seeds. Preserve equal delivered output, matched workloads, inspection opportunities, confirmation requirements and the 96-batch service limit.

For M12, require the upper bound of the paired 95% interval for neural cost minus each required baseline cost to be below zero, with no aggregate increase in failures, false alarms or missed deadlines. Publish per-seed results, including regressions, and report results by equipment family. Preserve unsuccessful trials and keep defaults unchanged. A synthetic win cannot satisfy M11.

## Verification

Run `cargo test --locked` and `node tests/workforce.cjs`. Compare fixed, condition and Chains policies under paired seeds. Do not mark milestones verified without actual passing evidence. Regenerate world/workforce HTML and update historical figures only after running the new engine. No automatic equipment actuation is authorized.

## Local evidence and open gates

Run `cargo test --locked --example lab` alongside the standard checks. The opt-in [lab](examples/lab/main.rs) shares the fleet API. Keep its vector model separate from portable snapshots. Compare the two [720-hour](reports/world-720.html) [views](reports/workforce-720.html) with the Node test. The older root reports predate scenario v2.

- [Paired trials and forecasts](reports/bench.json) include seed-level costs, constraint violations, held-out errors, interval coverage and abstentions. The Chains versus condition cost interval includes zero. Keep all defaults unchanged.
- [Scale measurements](reports/scale.json) cover one local release build. Remeasure on deployment hardware.
- M3 needs additional calibration on new chronological splits. M4 needs independent measurements for each family. M9 covers hourly motor CSV only.
- M11 stays closed. No independent dated service dataset was available. Validate forecast provenance, coverage of non-failure periods and risk calibration with the equipment owner. Keep the existing maintenance schedule and human review during any evaluation. The audit cannot authorize release or actuation.

## Previous cycle — beat tuned condition at equal output

Use the opt-in lab and retain the published tuned condition policy. Also retune a finer condition grid on the same development seeds as the challenger. Lock thresholds before scoring 64 fresh paired seeds (1000–1063). Require the upper end of the paired 95% cost difference interval below zero against both condition baselines, equal batches and no increase in aggregate failures, false alarms or deadline violations. Compare a rate-only ablation before crediting the learned component. Keep the original bench reproducible and all defaults unchanged.

The [challenge report](reports/challenge.json) passed both condition comparisons. Reproduce with `cargo run --release --locked --example lab -- challenge`. The learned correction did not beat independently tuned rate alone. Treat seeds 1000–1063 as used. For future decisions retain both condition comparators and require a fresh paired comparison with tuned rate alone before crediting the learned component. No production changes or default promotion.

## Rate-only comparison

Keep all inspection opportunities, cost rules, confirmation and fixed service limits unchanged. Fit cumulative telemetry models on seeds 300–363, develop and select thresholds on 400–527, and reserve seeds 2000–2511 for the final 512 paired runs. Compare to published and retuned rate alone and both prior condition baselines. Require equal batches, negative upper paired 95% cost bound and no aggregate increase in failures, false alarms or missed deadlines. Retain original reports and policies.

[Exposure results](reports/exposure.json) passed the five synthetic comparisons. Reproduce with `cargo run --release --locked --example lab -- exposure`. The strongest rate comparator used separate thresholds by family. Exposure minus that comparator averaged −2.23 cost units (paired 95% interval −2.84 to −1.62). The rate-only comparison at matched thresholds also passed. This evidence is specific to the experimental regression policy. Keep all live defaults unchanged. Treat seeds 2000–2511 as used and validate robustness on new workloads before any promotion.

Across the 512 pairs, each policy delivered 7,200 batches per seed. Exposure reduced mean cost by 0.086% against family-specific rate alone, with 325 wins, 22 ties and 165 losses. It recorded 219 fewer planned stops, 363 fewer downtime hours, 18 fewer failures, four fewer missed deadlines and unchanged false alarms overall. Failures increased on six seeds (2219, 2226, 2229, 2263, 2304 and 2438). Use these cases for regression analysis only. The neural policy comparison remains open.
