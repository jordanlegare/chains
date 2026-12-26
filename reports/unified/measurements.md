# Independent measurements and incident calibration

The [protocol](protocol.md) and [battery protocol](cell_protocol.md) specify the splits. These measurements test individual model assumptions. They provide no evidence of industrial cost savings from the synthetic maintenance policy.

## M29 battery model

The [coefficient check](cells.json) uses NASA Ames discharge traces from [B0005, B0006 and B0007](https://github.com/Tianyou-Bai/NASA_PCoE_Battery-Aging-Prediction-/tree/main/Battery_Project/NASAdataset/BatteryAgingARC-FY08Q4). The [script](../../scripts/cell_validation.py) verifies the three files. It uses the M29 UPS aging and voltage equations with each cell's own initial voltage and measured capacity. The first discharge sets the capacity scale. Subsequent predictions use cumulative squared discharge current normalized to 2 A. Voltage is predicted near ten minutes using the measured load trajectory. No held-out outcomes are used for fitting.

B0005 gave an aging coefficient of 0.002056 per squared-load hour and a dimensionless sag coefficient of 0.212745. The original illustrative priors were 0.018 and 0.15. Each held-out cell had 168 discharges, 167 scored capacity observations and 168 voltage observations.

| Held-out error | Original pair | Constant | Fitted pair |
|---|---:|---:|---:|
| B0006 capacity MAE (Ah) | 1.280 | 0.491 | 0.165 |
| B0007 capacity MAE (Ah) | 1.390 | 0.248 | 0.067 |
| B0006 voltage MAE (V) | 0.061 | 0.539 | 0.058 |
| B0007 voltage MAE (V) | 0.101 | 0.472 | 0.020 |

Both errors decreased on both cells. This tests the pair of coefficients jointly. Calendar aging, charging stress, pack balancing and full 48 V UPS operation remain untested. No production coefficients changed.

## Hydraulic pump response

[ZeMA hydraulic rig data, UCI](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems) provides 2,205 one-minute cycles. FS1 averages 600 flow samples per cycle. Internal pump leakage is an imposed grade from 0 to 2. The first 1,323 cycles gave a slope of −0.812 L/min per grade. On the remaining 882 cycles, MAE was **0.658 L/min**, worse than the training mean at 0.620. Cooler conditions changed across that split.

An exploratory refit on the 591 training cycles with 20% cooler efficiency gave −0.149 L/min per grade. Later cycles at 20% and 100% efficiency had MAEs of 0.027 and 0.045 versus constant baselines of 0.131 and 0.121. The groups were inspected before this refit. Retain the original miss. This response relation uses a known leakage grade. It cannot validate the M29 shaft fatigue rate or predict degradation over time. Independent full-equipment validations are still needed for all six families.

## Industrial failures

[Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) adds dated drive failures to the [earlier turbine and compressor replays](../next/field.json). Keep those outcomes separate. Each scored drive-day uses only the previous calendar day's SMART 5 and 197 raw counts. A missing next snapshot cannot supply a negative outcome. Assign serials by the low bit of the first SHA-256 byte, even for training and odd for testing. Fit on 2013 snapshots through August. Test the other serials in September–December and again in 2014. The second period can contain the same test drives. Four fixed bins distinguish zero from positive counts. Use Laplace smoothing and compare with the smoothed fit prevalence. No threshold was selected on the test outcomes.

| Period | Scored drive-days | Failures | Brier | Constant Brier | Paired Brier difference × 1,000,000 [95% interval] |
|---|---:|---:|---:|---:|---:|
| Sep–Dec 2013 | 1,029,807 | 166 | 0.000160802 | 0.000161170 | −0.369 [−0.583, −0.171] |
| 2014 | 6,265,465 | 1,068 | 0.000170108 | 0.000170431 | −0.323 [−0.402, −0.246] |

The improvement was small. Calibration drift remained material. With SMART 197 positive and SMART 5 zero, predicted next-day failure probability was 0.053% versus 0.156% observed in late 2013 and 0.318% in 2014. The [report](independent.json) preserves all bins, excluded failures (5 and 27), missing next snapshots (458 and 34,007), and descriptive intervals from 1,000 paired day-block resamples. Resampling uses 122 scorable dates in 2013 and 363 in 2014. Two dates in 2014 had zero eligible pairs and were excluded from the bootstrap. Dependence across dates can remain. The records lack verified service histories and exact operating hours. This comparison uses a prevalence baseline. It cannot satisfy the M31 duty and warning-lead gate or open M11.

## Reproduction

Run from the repository root. Allow about 800 MB for the source archives. The cell check used NumPy 2.2.4 and SciPy 1.15.3. The other checks use Python's standard library.

```sh
mkdir -p target
curl -fLsS 'https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip' -o target/hydraulic.zip
base=https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data
curl -fLsS "$base/data_2013.zip" -o target/drives.zip
curl -fLsS "$base/data_2014.zip" -o target/drives2014.zip
python3 scripts/independent.py >target/independent.json
cmp target/independent.json reports/unified/independent.json
base=https://raw.githubusercontent.com/Tianyou-Bai/NASA_PCoE_Battery-Aging-Prediction-/main/Battery_Project/NASAdataset/BatteryAgingARC-FY08Q4
for id in B0005 B0006 B0007; do
  curl -fLsS "$base/$id.mat" -o "target/$id.mat" || exit 1
done
python3 scripts/cell_validation.py >target/cells.json
cmp target/cells.json reports/unified/cells.json
```
