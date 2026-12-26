# Chains 2.0 implementation tracker

Preserve the existing CLI, portable snapshots, checkpoint compatibility and advisory-only operation. Do not claim real-world performance from synthetic data. Keep the plant truth separate from telemetry available to policies. No new model or policy is a default until it passes comparative evidence.

| Milestone | Status | Acceptance gate |
|---|---|---|
| M0 Public kernel API | Local tests and [Linux and Windows CI](https://github.com/jordanlegare/chains/actions/runs/51904732369) passed at `081087d` | Library and CLI use identical fleet code; checkpoint replay equivalence; numeric schema validation |
| M1 Deterministic simulation | World v2 paired replay passed locally | Live fleet engine, logical budgets, paired phases and versioned world manifest with independent type and phase streams |
| M2 Vector-state neural chains | Experimental, gradients and synthetic holdout checked | Legacy format retained; held-out accuracy, resource and gradient tests |
| M3 Temporal learning and calibrated uncertainty | Original model missed four families. M16 conservative residual intervals passed on a new split | Causal features, time-series split, interval coverage and abstention |
| M4 Physical plant models | Reduced-order prototypes, independent validation missing | Units, bounds, timestep convergence and independent validation for six families |
| M5 Faults and dependencies | Synthetic graph and missing-data tests passed | Hidden fault truth, missing telemetry, correlated failures and graph invariants |
| M6 Scientific benchmark suite | Original 16-seed benchmark reproduced, 64-pair challenge and 512-pair exposure study recorded | Paired seeds, condition baseline, EWMA/RLS/Kalman and oracle; confidence intervals; no leakage |
| M7 Topology optimization | Width 1–4 ablation and rollback tested | Bounded growth, ablation and rollback |
| M8 Scale and performance | Measured through 100,000 assets with disk replay | Measure throughput, p95 latency, RSS and checkpoint size at progressively larger fleets |
| M9 Industrial integrations | Hourly motor CSV and minute compressor JSONL tested | Read-only timestamped, unit-aware replay and data quality checks |
| M10 Decision optimization | Exposure beat tuned condition and rate baselines on 512 synthetic pairs | Compare at equal delivered output; report cost, false alarms and constraints |
| M11 Real-world release gate | Closed pending complete outcomes, prospective calibration and owner validation | Independent dated service records, calibrated risk, safe fallback and documented limitations |

## M12–M21 results

See the [recorded protocol](reports/cycle/protocol.md) and [evidence with limitations](reports/cycle/README.md). The M12 replication passed the four independently tuned comparisons. The estimator alone has not established an advantage at matched thresholds. No promotion or equipment actuation. M11 stays closed.

| Milestone | Priority | Status | Acceptance criteria |
|---|---|---|---|
| M12 Neural Chains versus exposure regression | P0 | Initial trial missed. Replication passed tuned baselines only | Run the vector model as a maintenance policy. Compare it with frozen exposure regression, both tuned condition baselines and tuned rate alone under the paired protocol below. Include a comparison at matched thresholds to isolate the estimator's contribution. |
| M13 Unfamiliar operating conditions | P0 | Four held-out cases scored, regressions recorded | Hold out entire demand patterns and degradation mechanisms from fitting and tuning. Score frozen policies separately on each and identify where the advantage disappears. |
| M14 Sensor noise and drift | P0 | Ten stress settings scored, suppression and reset tested | Vary noise, bias, gradual drift and missing bursts independently and together. Report failures, abstentions and cost by severity. Test that missing telemetry suppresses early requests and service resets confirmation. |
| M15 Cost sensitivity | P0 | Repriced paired counts and computed crossings | Rescore identical events over a documented range of inspection, planned service, failure and downtime costs. Report break-even points and policy ranking changes. |
| M16 Interval calibration (M3) | P0 | Filter missed first continuous check. Conservative rerun passed all six | Separate fitting, calibration and evaluation chronologically. Check 90% coverage per family on fresh data and report sample counts, interval widths and abstentions. Verify fallback when the interval spans the decision threshold. |
| M17 Remaining useful life | P1 | Six families evaluated with censor counts and lead times | Forecast time to failure for each family using only prior observations. Compare error and warning lead time with rate extrapolation. Handle preventive service and end-of-run censoring explicitly. |
| M18 Changing equipment wear rates | P1 | Step and ramp compared, most histories did not recover | Introduce gradual and abrupt wear-rate changes during operation. Compare adaptive and frozen models on recovery time, error, failures and cost. |
| M19 Sustained fleet scale (M8) | P1 | 10k and 100k runs passed all restart comparisons | Run through 10,000 and 100,000 assets with ongoing learning, saves and restarts. Record hardware, duration, throughput, p95 latency, RSS trend and checkpoint size. Verify replay equivalence after restart. |
| M20 Historical industrial replay | P1 | MetroPT-3 replayed, only one scorable later onset | Replay independent dated telemetry and service records, including failure-free periods. Verify forecast timestamps and evaluate calibration and warning lead time on later records. Document missing outcomes and limits of retrospective comparisons. |
| M21 Read-only industrial adapters (M9) | P2 | Minute compressor adapter passed normalized replay and rejection tests | Extend beyond hourly motor CSV. Test unit conversion, timestamp ordering, gaps, duplicates, invalid readings and replay equivalence against normalized fixtures. Keep equipment writes disabled. |

### Paired evaluation protocol

Use disjoint fitting, tuning and evaluation data. Record seed ranges and workload definitions before scoring. Freeze models, thresholds and any online update rules before evaluating fresh paired seeds. Preserve equal delivered output, matched workloads, inspection opportunities, confirmation requirements and the 96-batch service limit.

For M12, require the upper bound of the paired 95% interval for neural cost minus each required baseline cost to be below zero, with no aggregate increase in failures, false alarms or missed deadlines. Publish per-seed results, including regressions, and report results by equipment family. Preserve unsuccessful trials and keep defaults unchanged. A synthetic win cannot satisfy M11.

## M22–M33 roadmap

See the [local results and reproduction commands](reports/next/README.md) and [cycle protocol](reports/next/protocol.md). The [M19 run](reports/cycle/sustained.json) sampled RSS at 105,944 KiB before the first save and 829,948 KiB six rounds later. Those samples cannot distinguish live state, temporary verification buffers and allocator retention. M22 informed the 1.5 GiB M23 ceiling. Run the additional checks with `cargo test --locked --example fleet_load`. Keep all published seed ranges out of future holdouts.

### P0 — memory, adaptation and policy evaluation

| Milestone | Local evidence | Acceptance criteria |
|---|---|---|
| M22 Checkpoint memory and allocation audit | Six cycles per arm measured, streaming replay passed | Compare learning alone, saving, restoring and full replay verification on identical workloads. Measure live allocations, peak RSS and retained memory before and after each phase and after dropping buffers. Account for the observed jump and repeat enough cycles to distinguish a plateau from continued growth. |
| M23 Eight-hour soak at 100,000 assets | Runner and smoke passed, owner to run eight hours | Run continuous learning for eight hours with scheduled disk saves and restarts. Publish hardware, event rate, p95 latency, RSS trend, save and restore times and checkpoint sizes. Require uninterrupted progress, exact replay after every restart and compliance with the memory and latency budgets fixed before the run. |
| M24 Degradation regime detection | Initial servo miss, stricter detector passed on fresh seeds | Detect abrupt and gradual wear changes from available observations only. Use hidden change times solely for scoring. Report detection delay, missed changes and false alarms by family, including stationary histories and sensor drift. Meet predeclared detection and false-alarm targets. |
| M25 Adaptive learning and recovery | Multiplicative adaptation passed both changes | Compare with frozen and M18 adaptive policies on fresh step and ramp trials. Retain the M18 recovery rule of three consecutive inspections with absolute error at most 0.05. Improve the recovery fraction for both changes without increasing aggregate failures or cost. Report time to recovery and unrecovered histories separately. |
| M26 Neural contribution at matched thresholds | Matched gate passed at 0.97, tuned exposure comparison missed | Toggle only the neural correction on the same exposure estimator. Freeze identical thresholds, observations and service rules. Apply the paired cost and constraint gate below to the matched comparison and retain independently tuned comparators. |
| M27 Uncertainty-aware maintenance | Fallback tested, cost and deadline misses increased | Evaluate the M16 interval rule inside paired policy trials. Verify that intervals spanning the threshold suppress discretionary requests while measured due work and the fixed service limit remain active. Report coverage, interval width, abstentions, cost and missed deadlines by family against the same policy without the rule. |
| M28 Generalization to unseen physical models | Initial misses retained, revised rule passed both new holdouts and regressions | Reserve new degradation laws and workloads before fitting. Replay the four M13 scenarios as regression checks. On each fresh scenario compare against frozen exposure and tuned rate using the paired gate. Report each miss separately. |

### P1 — equipment models, field evidence and scale

| Milestone | Local evidence | Acceptance criteria |
|---|---|---|
| M29 Equipment-specific degradation | Bounds and convergence passed, six wear validations pending | Document mechanisms, units and parameter sources for all six families. Check physical bounds and timestep convergence. Compare against the shared model on independent measurements and mark families without validation data as pending. |
| M30 Multi-dataset industrial validation | Two replays complete, service and negative evidence incomplete | Replay at least two independent industrial datasets with dated incidents and service records. Separate sites or machines and time periods across splits. Report eligible failures, verified negative periods, exclusions, lead time and calibration per dataset. |
| M31 False alarms and risk calibration | Inconclusive, turbine lead time decreased | Freeze alarm thresholds before chronological testing. Compare against the duty baseline at matched recall. Require fewer false alarms per operating hour without shorter warning lead time. Report Brier score, calibration bins and uncertainty. Mark sparse outcomes inconclusive. |
| M32 One-million-asset experiment | Runner tested for gating, execution pending M23 | After M23, scale in stages toward 1,000,000 assets using an explicit experimental configuration. Preserve the default and supported fleet limits. Record resource ceilings, throughput, tail latency, checkpoint and restart behavior at every stage. Claim a scale only after learning and replay pass there. |
| M33 Longitudinal shadow deployment | Deferred by owner | With equipment-owner approval, record timestamped forecasts before outcomes in read-only mode. Keep maintenance decisions independent. Predefine observation duration, event counts and review criteria. Reconcile alarms, missed events, service records and follow-up gaps with the owner before assessing M11. |

### Integrated policy evidence

Use the [final integrated study](reports/unified/README.md), [protocol](reports/unified/protocol.md) and [all scenario results](reports/unified/integrated.md). Reserve no further trials on 21000–21663, 22000–22511, 23000–23127, 24000–26047, 27000–29047, 30000–30127, 31000–33047 or 34000–34127. Keep the initial, replication and joint misses. Rebuild the tables with `python3 scripts/unified_report.py` and run `python3 tests/research.py`.

- The final rule passed M25 on each of four changes and both M28 comparators on fatigue, transient, creep and fouling. Across all cases it passed exposure on 17/23, rate on 15/23 and both on 11/23.
- The final nominal test passed against tuned exposure, both condition baselines and family rate on 2,048 seeds. The matched neural switch missed. M27 remains open. Suppression reduced mean cost and deadline misses but added 23 failures versus suppression off. Keep live defaults unchanged.
- [Independent tests](reports/unified/measurements.md) improved held-out battery cell errors. The initial hydraulic slope failed. The follow-up was exploratory. Full equipment validation is still pending. Backblaze adds two chronological failure panels and a prevalence comparison. Calibration drift and incomplete service evidence leave M31 inconclusive. M11 release remains closed.
- M23 is owner-run. Run `sh scripts/m32.sh` only after M23 passes. The wrapper rejected smoke evidence. No stages were run.

### Evaluation rules for this cycle

Record budgets, comparison policies, splits and success criteria before scoring. Follow the evidence handling rules below. For M26 and M28 use equal delivered output and fresh paired seeds. Require the upper bound of the paired 95% interval for candidate minus comparator cost to be below zero with no aggregate increase in failures, false alarms or missed deadlines. Preserve per-seed and per-family regressions. Record implementation and gate outcomes separately. M11 remains closed and all live defaults stay unchanged.

## Verification

Run `cargo test --locked` and `node tests/workforce.cjs`. Compare fixed, condition and Chains policies under paired seeds. Do not mark milestones verified without actual passing evidence. Regenerate world/workforce HTML and update historical figures only after running the new engine. No automatic equipment actuation is authorized.

## Local evidence and open gates

Run `cargo test --locked --example lab` alongside the standard checks. The opt-in [lab](examples/lab/main.rs) shares the fleet API. Keep its vector model separate from portable snapshots. Compare the two [720-hour](reports/world-720.html) [views](reports/workforce-720.html) with the Node test. The older root reports predate scenario v2.

- [Paired trials and forecasts](reports/bench.json) include seed-level costs, constraint violations, held-out errors, interval coverage and abstentions. The Chains versus condition cost interval includes zero. Keep all defaults unchanged.
- [Scale measurements](reports/scale.json) cover one local release build. Remeasure on deployment hardware.
- M4 still needs independent physical measurements for each family. Preserve the original M3 misses alongside the separate M16 experiments.
- M11 stays closed. MetroPT-3 has incomplete maintenance notes and insufficient eligible later failures. Validate forecast provenance, coverage of non-failure periods and risk calibration with the equipment owner. Keep the existing maintenance schedule and human review during any evaluation. The audit cannot authorize release or actuation.

## Previous cycle — beat tuned condition at equal output

Use the opt-in lab and retain the published tuned condition policy. Also retune a finer condition grid on the same development seeds as the challenger. Lock thresholds before scoring 64 fresh paired seeds (1000–1063). Require the upper end of the paired 95% cost difference interval below zero against both condition baselines, equal batches and no increase in aggregate failures, false alarms or deadline violations. Compare a rate-only ablation before crediting the learned component. Keep the original bench reproducible and all defaults unchanged.

The [challenge report](reports/challenge.json) passed both condition comparisons. Reproduce with `cargo run --release --locked --example lab -- challenge`. The learned correction did not beat independently tuned rate alone. Treat seeds 1000–1063 as used. For future decisions retain both condition comparators and require a fresh paired comparison with tuned rate alone before crediting the learned component. No production changes or default promotion.

## Rate-only comparison

Keep all inspection opportunities, cost rules, confirmation and fixed service limits unchanged. Fit cumulative telemetry models on seeds 300–363, develop and select thresholds on 400–527, and reserve seeds 2000–2511 for the final 512 paired runs. Compare to published and retuned rate alone and both prior condition baselines. Require equal batches, negative upper paired 95% cost bound and no aggregate increase in failures, false alarms or missed deadlines. Retain original reports and policies.

[Exposure results](reports/exposure.json) passed the five synthetic comparisons. Reproduce with `cargo run --release --locked --example lab -- exposure`. The strongest rate comparator used separate thresholds by family. Exposure minus that comparator averaged −2.23 cost units (paired 95% interval −2.84 to −1.62). The rate-only comparison at matched thresholds also passed. This evidence is specific to the experimental regression policy. Keep all live defaults unchanged. Treat seeds 2000–2511 as used and validate robustness on new workloads before any promotion.

Across the 512 pairs, each policy delivered 7,200 batches per seed. Exposure reduced mean cost by 0.086% against family-specific rate alone, with 325 wins, 22 ties and 165 losses. It recorded 219 fewer planned stops, 363 fewer downtime hours, 18 fewer failures, four fewer missed deadlines and unchanged false alarms overall. Failures increased on six seeds (2219, 2226, 2229, 2263, 2304 and 2438). Use these cases for regression analysis only. The subsequent M12 results are recorded above.


## Evidence handling for the next cycle

Keep the published [primary](reports/cycle/trials.csv.gz) and [replication](reports/cycle/replicate.csv.gz) samples intact. Treat all seeds in the M12–M21 protocol as used. Use fresh data before changing thresholds or claiming a new advantage. Keep the matched-threshold check and report all missed constraints. Rebuild summaries with `python3 scripts/study_report.py` and run the verification commands above.
