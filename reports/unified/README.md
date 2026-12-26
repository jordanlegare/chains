# One frozen maintenance policy

The opt-in `lab integrated` command applies one implementation and one set of constants to all 23 scenarios. Neither the scenario name nor change times, future labels or hidden wear enter the policy. The evaluator supplies the equipment family. Every asset starts with a new observer. Online updates follow the same frozen rules throughout.

## Final nominal test

All 2,048 seeds delivered 7,200 batches each. Entries subtract the comparator from the candidate. Failure, false alarm and deadline differences are totals. Cost intervals are unadjusted paired 95% t intervals for the mean per seed. The mean cost was 2,586.786 synthetic units.

| Comparator | Mean cost change [95% interval] | Failures | False alarms | Missed deadlines | Gate |
|---|---:|---:|---:|---:|---|
| Independently tuned exposure | −0.408 [−0.639, −0.178] | −25 | 0 | −6 | Pass |
| Family rate | −2.244 [−2.554, −1.935] | −65 | 0 | −20 | Pass |
| Condition 0.80 | −51.216 [−52.369, −50.063] | −2,130 | 0 | −403 | Pass |
| Condition 0.82 | −59.690 [−61.066, −58.313] | −3,239 | 0 | −449 | Pass |
| Original M27 | −22.352 [−23.478, −21.225] | −2,076 | 0 | −119 | Pass |
| Same policy with suppression off | −4.259 [−4.553, −3.966] | +23 | 0 | −58 | Miss |
| Same policy with neural correction off | +0.023 [−0.084, +0.130] | +5 | 0 | 0 | Miss |
| Exposure at matched limits | +0.028 [−0.159, +0.216] | −25 | 0 | +2 | Miss |
| M12 frozen neural | +0.179 [+0.045, +0.312] | −15 | 0 | +2 | Miss |

The advantage over tuned exposure is about 0.016% of cost on nominal data. Counts can worsen on individual seeds and families. The neural switch does not establish a separate neural contribution. M27 remains open. The revised policy improved the original M27 result, yet suppressing discretionary service still raised failures in the matched test. Nominal observed-label coverage reached 97.92%, mean width 0.0514, with 316,735 interval overlaps across all available readings. Overlaps count even when no request was otherwise due.

## Scenario results

Use the [complete paired table and recovery counts](integrated.md), [per-family summaries](integrated.json) and [seed rows](integrated.csv.gz). The table highlights a gate only when the upper cost bound is negative, equal output is verified and all three aggregate constraints hold. The 22 stress cases each use 128 fresh seeds. The later trials repeat known laws. They cannot demonstrate performance on arbitrary new equipment.

The policy recovered in all 768 histories in each of the four changed regimes, with lower cost and fewer failures than M12 and M18. Original M25 recovered just as often and generally sooner. The integrated policy also passed against both tuned exposure and rate on fatigue, transient loading, creep and fouling. Those results come from the same frozen rule as the nominal test.

Across all 23 cases the policy passed 17 comparisons against exposure, 15 against rate and 11 against both. It missed exposure on square demand, both noise levels, first-level bias and both combined stresses. It missed rate on high demand, second-level bias, both combined stresses and all four changing regimes. The recovery and rate gates use different comparators. Coverage exceeded 90% for every family in every case. Only eight cases passed the paired suppression test. This is insufficient for a default change.

## How the policy works

- The [runner](../../examples/lab/study/next.rs) combines the frozen M12 neural estimate with a regression on smoothed demand, modeled response, cumulative stress and missingness. The [weights](../../examples/lab/study/next/stress_weights.rs) come only from synthetic inspection labels. A test refits them. The blend shifts toward demand-derived features as past errors increase. UPS uses a fixed 85% stress weight.
- The [observer](../../examples/lab/study/next/unified.rs) scales predicted wear using a moving average of inspection ratios with a dead band near one. It scores the current inspection before learning from it. Saturated labels count against forecast quality but cannot train the scale or width. Service resets within-cycle anchors. Learned scale and past errors persist.
- The planning calculation can raise the decision score in response to faster wear, pressure from demand, or periodic telemetry gaps. It uses the last measured rate as a guard. Service margins stay separate from the point forecast used to score M25 recovery.
- Half-width uses a floor of 1.15 times the M16 half-width and a rolling empirical error estimate over up to 32 prior usable inspections. Both interval arms include the planning margin. Only the suppression arm defers discretionary work when the decision band spans the limit. The original measured-service path, 0.50 confirmation, gap suppression and fixed 96-batch service limit remain active. Coverage concerns observed wear labels. It is not a probability of failure.
- `point` disables suppression, `no_net` removes the M12 correction, `same_limit` uses exposure at the candidate limits. `m25` and `m28` retain the previously separate variants. All CSVs call the candidate `unified`. The file name identifies its revision. Recovery times and the onset columns are meaningful only for the four changing regimes.

## Evidence history

The [protocol](protocol.md) records the development ranges and freezes. Keep the panels separate. The [initial 512 pairs](unified.md) and [2,048-pair replication](confirm.md) both had nominal intervals crossing zero against exposure. The [joint revision](joint.md) cut cost but added 20 failures. The final comparison used new seeds after these misses. It is the only final candidate. Historical source hashes in `initial.sha256` and `joint.sha256` describe earlier working trees. The [current manifest](freeze.sha256) pins all three runnable implementations and the input artifacts. All scenario intervals are descriptive and unadjusted for multiple comparisons across revisions and workloads.

The [independent measurements and incident calibration](measurements.md) are separate tests. Live defaults, supported fleet limits and M11 remain unchanged.

## Reproduce

From the repository root with Rust, gzip and Python 3, regenerate the final panel and compare its rows. Substitute `unified`, `confirm` or `joint` to reproduce an earlier run.

```sh
sha256sum -c reports/unified/freeze.sha256
cargo build --release --locked --example lab
target/release/examples/lab integrated > target/integrated.csv
gzip -dc reports/unified/integrated.csv.gz | cmp - target/integrated.csv
python3 scripts/unified_report.py
python3 tests/research.py
```

The Python report reads the archived compressed rows. It verifies the manifest, seed coverage, policy sets, output, cost and deadline arithmetic before summarizing. For the separate M32 experiment see the [soak and scale instructions](../../README.md#adaptation-field-evidence-and-fleet-scale-m22m32).
