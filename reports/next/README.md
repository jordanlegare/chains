# M22–M32 local evidence

The [protocol](protocol.md) records budgets, splits and revisions. The maintenance trials are synthetic. All new policies remain experimental and M11 remains closed.

## M22 memory audit

Each Linux process learned on 100,000 assets for six cycles. The allocator counts live requested Rust bytes including the harness. RSS includes allocator overhead and resident pages after deallocation. Peak RSS is the process high-water mark. The final samples below follow continuation with temporary buffers dropped.

| Workload | Peak requested bytes | Peak RSS (KiB) | RSS after cycles 4, 5, 6 (KiB) |
|---|---:|---:|---|
| [Learn](audit-learn.jsonl) | 70,653,110 | 85,392 | 84,124 / 84,760 / 85,392 |
| [Save](audit-save.jsonl) | 619,227,195 | 761,544 | 85,196 / 86,052 / 86,692 |
| [Restore](audit-restore.jsonl) | 692,832,540 | 906,300 | 774,744 / 774,748 / 803,292 |
| [Full verification](audit-verify.jsonl) | 1,060,675,317 | 1,314,312 | 815,296 / 815,304 / 815,292 |
| [Typed streaming verification](audit-stream.jsonl) | 310,003,408 | 317,804 | 198,680 / 199,912 / 201,180 |

The original verifier holds JSON trees, byte buffers and two kernels during replay. Its final three RSS readings plateaued near 815,300 KiB with about 51.6 MB live. RSS remained there after dropping the last kernel. This is consistent with allocator retention. Restore alone stepped up again in cycle six. Six cycles cannot establish long-term stability. The typed v1 path avoids intermediate JSON trees and compares serialized states and every continuation reply. It retains compatibility with the existing checkpoint reader.

## M23 and M32 handoff

Run on Linux with a disk-backed temporary directory. Use a fresh output path for each attempt. Keep the JSONL even on failure. The [smoke run](smoke.jsonl) checked two restarts and cannot qualify for M23.

```sh
cargo build --locked --release --example fleet_load
TMPDIR="$PWD/target" target/release/examples/fleet_load soak > target/soak.jsonl
```

Require a successful exit and a final `m23_pass` of true. The run needs eight uninterrupted hours plus final verification, 32 synced disk checkpoints, exact in-process restores and continued learning. The ceilings are 1.5 GiB peak RSS, 25 µs p95 update time per reporting window and 120 seconds per round. Latency rounds up to 100 ns with an overflow bucket at 1 ms. Throughput counts timed learning events over wall time including verification overhead. Replay rounds are counted separately.

Only after M23 passes, run the experimental stages. The runner validates the log first. Each stage holds 2, 5 or 10 independent 100,000-asset kernels simultaneously, with shard-local IDs and identical streams. The ceilings are 3 GiB RSS, 25 µs p95 and 128 MiB per shard checkpoint. Each shard has to learn and replay exactly. No stage has been measured. The default and supported single-kernel limits remain unchanged.

```sh
TMPDIR="$PWD/target" target/release/examples/fleet_load stages target/soak.jsonl > target/stages.jsonl
```

## M24–M28 paired evaluations

[Initial results](study.json), [follow-up](followup.json) and [new holdouts](holdout.json) include family breakdowns. The compressed CSVs retain individual trials. Cost differences below subtract comparator from candidate. Each family delivered 1,200 batches per seed.

- **M24** The initial detector raised 9 false alarms in 128 stationary servo histories. Requiring four of five inspection increments passed every family on fresh seeds. Each family detected 128/128 changes of each kind, with no false alarms in stationary or drifting controls. Median delay ranged from 64 to 96.5 batches for steps and 196 to 213 for ramps. Detection used fixed-service histories. Hidden onset times entered scoring only.
- **M25** Multiplicative adaptation recovered in 768/768 histories for each change. Mean recovery took 80.69 batches for steps and 38.34 for ramps. M18 recovered in 247 and 165 histories respectively, frozen in 5 and 1. Cost and failures fell against both comparators. The separate conservative M28 revision failed gradual recovery with 768 unrecovered histories. Keep the two variants separate.
- **M26** With both thresholds fixed at 0.97, the neural correction reduced mean cost by 6.913 across 512 seeds (paired 95% interval −8.343 to −5.484), with 184 fewer failures, five fewer missed deadlines and unchanged false alarms. It incurred three more failures than independently tuned exposure. The original M12 switch on these seeds gave −0.245 [−0.445, −0.045]. Earlier inconclusive trials remain on record.
- **M27** The M16 rule suppresses discretionary requests when an interval spans the threshold. Measured and fixed service remain active. Coverage exceeded 90% in each family. Mean cost rose by 22.374, with 512 additional failures and 27 additional deadline misses. See each family's `nominal → uncertainty` entry for widths, coverage, abstentions, costs and deadlines.
- **M28** The original candidate passed transient demand but missed fatigue against rate (+78.67). Square missed against exposure, high and cycling against rate, and nonlinear against both. The revised policy combines the scaled estimate with the last observed rate and adds up to 0.09 wear reserve. It passed all six now-known scenarios on new seeds. On two further unseen laws it passed both paired cost and constraint gates across 512 seeds each. Mean differences versus exposure and rate respectively were −1,799.48 and −421.75 for creep, −1,205.96 and −353.00 for fouling.

## M29 equipment models

All coefficients, operating spans, initial states and load mappings in [equipment.rs](../../examples/lab/equipment.rs) are illustrative engineering assumptions. No coefficient was fitted to field wear. Demand, response and damage use fractions of span. Time uses hours. The 36-hour test starts from zero and alternates demand 0.85 and 0.25 every four hours.

| Family | Response span | Mechanism |
|---|---|---|
| Pump | 0–20 rpm | Shaft torque, quadratic drag and cubic speed fatigue |
| Filter | 0–500 kPa | Pressure balance and solids accumulation |
| Chiller | 20–100 °C | Heat balance and exponential thermal aging |
| Servo | 0–2 m | Damped position loop, speed bounded at ±3 spans/hour, sliding wear |
| UPS | 0–48 V | Terminal voltage sag and resistive heating |
| Sensor | 4–20 mA | Response lag and excitation-dependent drift |

[All six](equipment.json) stayed bounded and reduced maximum normalized error below 0.01 at 128 Euler steps/hour compared with 16, using 2,048 as reference. At assumed zero wear, two related-equipment one-hour response checks favored both the shared model and persistence. Turbine rotor MAE was 2.501 vs 2.002 and 1.402 rpm over 10,931 pairs. Compressor oil MAE was 2.495 vs 1.559 and 0.727 °C over 1,730 pairs. Neither provides matching equipment degradation measurements. All six wear validations remain pending.

## M30–M31 industrial replay

[Field results](field.json) include exclusions, smoothed alarm-bin probabilities, calibration and calendar-day bootstrap intervals. Sources were [EDP incidents and logs](https://edp.com/en/innovation/data), [2017 turbine telemetry compiled by Quiles and Ravanelli](https://zenodo.org/records/21483443) and [MetroPT-3 by Davari et al., CC BY 4.0](https://doi.org/10.24432/C5VW3R). EDP service-state entries are proxies for service activity. MetroPT repair notes are incomplete. Neither source verifies negative days.

Training used 198 eligible machine-days from January–July 2017 on EDP T09/T11, with no usable T09 history. Thresholds and risk bins were frozen before testing. The alarm uses absolute duty change over the prior two days. The baseline uses previous-day duty. Outcomes cover the next 24 hours.

| Chronological test | Eligible days | Eligible incidents | Hits, duty / change | Provisional false alarms per operating hour, duty / change |
|---|---:|---:|---:|---:|
| T01/T06/T07, Aug–Dec 2017 | 412 | 5 | 1 / 1 | 0.01634 / 0.01258 |
| MetroPT, Jun–Aug 2020 | 38 | 1 | 0 / 0 | 0.00455 / 0.01136 |

Turbine lead time fell from 8.63 to 6.13 hours at equal recall, missing the gate. Compressor recall was zero for both. Each dataset fell short of 20 eligible incidents. A single detection cannot establish lead-time uncertainty. Both comparisons are inconclusive.

## Reproduce from the repository root

```sh
cargo build --locked --release --example lab --example fleet_load
for mode in learn save restore verify stream; do
  target/release/examples/fleet_load "$mode" > "target/audit-$mode.jsonl" || exit 1
done
for mode in adapt followup holdout; do
  target/release/examples/lab "$mode" > "target/$mode.csv" || exit 1
done
gzip -dc reports/next/pairs.csv.gz | cmp - target/adapt.csv
gzip -dc reports/next/followup.csv.gz | cmp - target/followup.csv
gzip -dc reports/next/holdout.csv.gz | cmp - target/holdout.csv
python3 scripts/next_report.py
python3 scripts/edp_download.py
curl -fLsS https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip -o target/metro.zip
python3 scripts/field.py target/metro.zip > target/field.json
target/release/examples/lab equipment target/proxies.csv > target/equipment.json
```
