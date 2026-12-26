# Neural policy, robustness and replay studies

All policy comparisons use synthetic equipment. The MetroPT replay is a separate retrospective exercise. No report authorizes intervention.

## M12 — neural policy

The [protocol](protocol.md) specifies disjoint seeds and records the additional experiments separately. The [frozen artifact](frozen.json) stores the published exposure regression, the family rate thresholds, six residual networks and development scores. Each network uses the original two-step shared-weight vector chain at width four. Each step sees cumulative exposure, normalized service age and the difference between a projection from the previous inspection and the exposure estimate. The difference is zero before the first inspection. Training targets are inspection residuals clipped to ±0.04, scaled by eight and centered at 0.5. At inference, a correction bounded by ±0.03 is added to exposure. This evaluates a hybrid estimator.

The 96-batch limit, measurement cadence, measured confirmation, missing-data suppression, costs and completed output are unchanged. At each seed all policies face identical batch-indexed demand, shock and telemetry streams. A positive delta means higher neural cost. Intervals are paired across seeds. They do not treat the six interdependent assets as independent trials. The comparisons use individual two-sided t intervals without a multiplicity adjustment.

| Comparator | Original 512 pairs | Independent 2,048 pairs |
|---|---:|---:|
| Condition 0.80 | −51.29 | −52.10 |
| Condition 0.82 | −59.17 | −60.26 |
| Family-tuned rate | −2.41 | −2.34 |
| Published exposure | −0.358 [−0.759, +0.043] | −0.437 [−0.614, −0.260] |
| Exposure with neural thresholds | +0.057 [−0.145, +0.258] | −0.051 [−0.132, +0.031] |

**The original trial missed the cost gate.** The frozen replication passed against the four independently tuned policies. Relative to published exposure it won 1,059 times, lost 630 times and tied 359 times. Aggregate failures, false alarms and deadline violations were unchanged. The matched-threshold comparison remains inconclusive and recorded two more deadline violations in the replication. The data do not isolate an advantage from the neural correction. No default changed.

The [first report](trials.json) and [replication](replicate.json) give family comparisons, constraint deltas and fleet results. [Original CSV](trials.csv.gz) and [replication CSV](replicate.csv.gz) retain every seed, family, policy and regression. Family comparisons use 1,200 batches per seed. Fleet comparisons use 7,200.

## M13–M15 — robustness and prices

The [first report](trials.json) includes 64 paired seeds per unfamiliar setting. The square wave alternates demand 0.15 and 0.98 every 24 batches. High demand holds at 0.90. Cycling triples damage for the first four of every 24 batches. Nonlinear degradation multiplies damage by one plus squared wear inside the plant. None was used to train or tune. Neural cost minus exposure was +0.74, −5.06, +27.16 and +6.54 respectively. No unfamiliar scenario cleared the combined cost and constraint gate against exposure.

Each severity adds a disturbance to nominal sensor behavior. At levels one and two uniform noise has half-width 0.04 and 0.08, bias is +0.03 and +0.06, linear drift ends at +0.06 and +0.12, and missing bursts last 8 and 16 batches every 120 with asset offsets. Response and inspection share the added perturbation. Combined runs apply all four. Each absent batch suppresses discretionary requests and counts as one telemetry abstention. The fixed service limit still applies.

| Disturbance | Level 1 failures / abstentions / mean cost | Level 2 failures / abstentions / mean cost |
|---|---:|---:|
| Noise | 5,513 / 23,092 / 2,592.89 | 5,515 / 23,092 / 2,594.57 |
| Bias | 5,515 / 23,092 / 2,597.23 | 5,515 / 23,092 / 2,602.58 |
| Drift | 5,515 / 23,092 / 2,597.54 | 5,514 / 23,092 / 2,603.80 |
| Missing bursts | 5,608 / 52,327 / 2,627.42 | 5,782 / 81,499 / 2,693.24 |
| Combined | 5,577 / 52,327 / 2,625.07 | 5,645 / 81,499 / 2,664.22 |

The sensitivity tables rescore the original event counts. Vary one unit price at a time over 0, 0.5, 1, 2 and 4 times its nominal value (0.05 inspection, 2 planned, 20 failure, 1 downtime). Solve equality of the two linear total costs for all policy pairs within each range. Null means no unique in-range crossing. In the first trial, condition 0.80 and 0.82 switch order at a planned price of 5.87. Condition 0.70 and 0.82 switch at a failure price of 27.57. No tested individual price reverses the neural versus published exposure ranking.

## M16–M18 — uncertainty, life and adaptation

[Forecast results](forecast.json) retain all three calibration experiments. Intervals cover inspection labels, including noise. The first experiment uses independent installation blocks. The two continuous runs preserve history across consecutive fit, calibration and test periods. See the protocol for sample sizes and quantile choices. The initial continuous run missed the target for the filter (89.86%). The separate conservative run gave the following results. Widths are full normalized wear widths before clipping. An interval containing the threshold suppresses a model request. Measured due work remains eligible. These are shadow evaluations on fixed-schedule histories, separate from M12.

| Family | Test labels | Coverage | Width | Abstentions |
|---|---:|---:|---:|---:|
| Pump | 5,879 | 91.68% | 0.0392 | 121 |
| Filter | 5,036 | 92.16% | 0.0374 | 0 |
| Chiller | 5,392 | 93.03% | 0.0404 | 97 |
| Servo | 5,871 | 92.13% | 0.0400 | 0 |
| UPS | 5,606 | 92.38% | 0.0448 | 152 |
| Sensor | 5,426 | 91.34% | 0.0391 | 312 |

Remaining life extrapolates the current neural estimate or the latest measured rate to wear one. Forecasts use only observations through the last surviving batch, after at least one positive inspection. Both predictions are capped at 96 batches. Error uses paired forecasts on observed failure cycles only. Warning lead uses the first estimate at or below 12 remaining batches. Preventive stops, end truncation, warnings on censored cycles and failures before forecasts are counted separately. Neither method warned before a servo failure. The neural estimate reduced mean absolute error in five families. Random shocks and informative censoring limit interpretation.

The adaptive policy carries a residual offset across services, updating only after an inspection prediction. It adds 40% of the error clipped to ±0.08 and bounds the offset to ±0.30. Service clears confirmation and exposure history. After batch 600, recovery requires three consecutive inspections with absolute error at most 0.05. With abrupt wear change, 101 of 384 adaptive histories recovered in a mean 227 batches among recoveries. Under gradual change, 92 recovered in a mean 255 batches. No frozen history recovered by this definition. Post-change mean absolute error fell from 0.173 to 0.089 and 0.178 to 0.088 respectively. Adaptive cost fell by 8.08 and 23.47 units per seed with 21 and 61 fewer total failures. Non-recoveries are excluded from mean recovery time.

## M19 — sustained scale

[Local measurements](sustained.json) report the CPU, memory and platform. Each single-kernel run includes 36 timed rounds plus three full replay rounds. Every event has a label. Each temporary disk save is reloaded, compared byte for byte in compact JSON, then checked against the uninterrupted kernel for every next reply and the resulting checkpoint. The restored instance continues. Throughput divides timed event count by total runtime including verification. The p95 timer covers only individual updates. RSS samples include allocator retention and test buffers and are not peak memory measurements. The 100,000-asset run took 50.67 seconds at 71,043 timed events/s, with 4.91 µs p95 and a final 51,406,150-byte checkpoint. RSS grew from 93,064 to 881,872 KiB. This short local test cannot establish long-term memory stability.

## M20 — retrospective compressor replay

The [replay](metro.json) derives from the [MetroPT-3 dataset](https://doi.org/10.24432/C5VW3R), by Narjes Davari, Bruno Veloso, Rita Ribeiro and Joao Gama, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original archive is not redistributed. The script aggregates motor current, transcribes incident times from the accompanying company table and adds retrospective risk estimates. Source clock times are retained without inferring a time zone.

For each midnight, the prior day's fraction of readings above 2 A determines a duty group. A 75th percentile split and add-one smoothed 24-hour leak frequencies use 71 eligible pre-June days. The alarm cutoff is 0.025. Each scored input ends strictly before forecast time. Active incidents and reported service periods are excluded. Each input and outcome day needs 6,912 readings (80% of nominal ten-second sampling). Of 64 later forecasts, 14 lacked adequate outcome coverage. Of 50 scored days, 49 had no reported onset. Those are provisional negatives. One service date is absent and another predates its failure. July 15 lacks adequate prior telemetry.

The high-duty group forecast 10% risk and observed one reported onset in 48 days. There were 48 alarms and one hit, ten hours before the June leak. The Brier score was 0.02561. This is a retrospective duty baseline on a single compressor. It cannot establish that a policy would have prevented failures, that all failure-free periods are verified or that forecasts were issued operationally. M11 remains blocked.
