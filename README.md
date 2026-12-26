# Chains

**Chains is a local Rust program for learning from equipment telemetry, tracking maintenance and comparing simulated control policies.** It builds one CPU executable named `industry`. It reads YAML, CSV and JSON Lines and writes local files and standard output. You can start with a single observation, a historical CSV, or a synthetic experiment.

[Run the world simulation](#run-the-world-simulation) · [Command reference](#command-reference) · [Workforce simulator](#workforce-impact-simulator) · [Global atlas](#global-control-atlas) · [Industry comparison](#compare-work-hours-across-industries) · [Automatic discovery](#automatic-control-discovery) · [Fleet schedules](#stream-observations-and-schedule-work) · [Parallel saves](#parallel-inference-and-automatic-saves) · [Online learning](#persistent-online-learning) · [Pump experiment](#predictive-maintenance) · [Regression](#numeric-regression) · [Recovery](#troubleshooting-and-recovery) · [Verification](#verify)

**Scope.** Live discovery works on data you supply. Chains does not scan networks, poll equipment, write PLC registers, actuate devices, schedule technicians or certify maintenance intervals. The fleet learner estimates current normalized wear. Only the dedicated pump experiment projects a 12-hour trajectory and searches a control policy. Validate your units, telemetry, thresholds and models independently before using any result in operational decisions.

## Run the world simulation

**View the example first.** Download [world-720.html](reports/world-720.html) using GitHub’s **Download raw file** button and open the saved file in a browser with JavaScript enabled. The GitHub file viewer shows the source. The interactive map, filters and CSV export run locally.

**Generate your own report.** Install Git and [Rust with Cargo](https://www.rust-lang.org/tools/install) (Rust 1.88 or newer). The first build may need internet access to download dependencies. The simulator includes the country data, control profiles and map. You can run it without Python, a training CSV, a model checkpoint or a network connection after building.

1. Get the source. If you already have a checkout, open a terminal in the directory containing `Cargo.toml` and skip this step.

   ```sh
   git clone https://github.com/jordanlegare/chains.git
   cd chains
   ```

2. Build and run. On Linux or macOS, use the following commands.

   ```sh
   cargo build --release --locked
   ./target/release/industry simulate 720 42 --world > my-world.html
   ```

   On Windows, run these commands in PowerShell. The second command uses Command Prompt to preserve the report’s UTF-8 encoding across PowerShell versions.

   ```powershell
   cargo build --release --locked
   cmd.exe /c "target\release\industry.exe simulate 720 42 --world > my-world.html"
   ```

3. Wait for `World 182/182 economies` and the terminal prompt to return. Open **my-world.html** in the repository directory. The default run shows 6,269 sampled controls and 200,608 input parameters. Select a country, then **Industries**, to see the equipment-hours gained or lost in each sector.

The first number is the simulated hours per control. The second is the random seed. Keep both values unchanged to reproduce the bundled example. To run a full 365-day scenario, replace `720` with `8760` and choose a new output filename. Redirection with `>` replaces an existing file. Keep progress messages separate from HTML by leaving stderr in the terminal.

If Cargo cannot find `Cargo.toml`, check your working directory. If the file is empty, check that the build and simulation finished successfully. If the page shows HTML code, open the downloaded file in a browser. For a blank dashboard, enable JavaScript for the local file and reload it. See [the atlas guide](#global-control-atlas) for the sampling method, baselines and limitations.

## Command reference

Install Rust 1.88 or newer and Cargo. Run `cargo build --release --locked` at the repository root. The commands below use `industry` for `./target/release/industry`. Examples use a POSIX shell. Input paths and state files are local. Create output directories first and choose separate, private paths for distinct experiments.

```text
industry fleet catalog
industry fleet simulate PROFILE HOURS [--all]
industry fleet live PROFILE --state FILE
industry fleet inventory PROFILE --state FILE
industry fleet status PROFILE --state FILE
industry live PROFILE --state FILE
industry simulate [HOURS] [SEED] [--fixed | --compare | --world | --workforce | --report | --stream] [--config FILE] [--state FILE]
industry create [CONFIG]
industry run [CONFIG] [--trace]
industry save SNAPSHOT [CONFIG]
industry restore SNAPSHOT [CONFIG]
```

Use `fleet live` for multiple assets and changing parameter sets. Use `live` for a single fixed schema with a scalar target in your own units. Use `simulate --stream` for the specific seven-value pump contract. Stream one complete JSON value per line on standard input. Read responses in order from standard output and keep diagnostics on standard error. End input to finish pending output. A process returning a nonzero exit code failed. Fleet streams can also report individual rejected events as JSON while remaining open.

## Chains 2.0 development

See [the implementation and acceptance tracker](AGENTS.md). Rust applications can now call `industry::FleetKernel` for live-schema observations and in-memory checkpoint/replay, or `industry::NumericTraining` for filesystem-independent numeric training. Offline fleet experiments use configured logical budgets, not host memory pressure.

World scenario v2 runs the live fleet engine. The HTML embeds the seed, duration, sector definitions, inspection schedule, growth settings and stream scheme. Equipment selection and demand phases use separate ChaCha12 streams keyed by country and sector, with one demand stream per equipment index. All three policies see matched demand. Earlier root-level reports used a different scenario. The linked examples below use the new engine.

### Run the experimental lab

The [Rust example](examples/lab/main.rs) keeps the existing CLI, snapshots and checkpoints unchanged. It runs offline and never sends equipment commands.

```sh
cargo run --locked --release --example lab -- bench > my-benchmark.json
cargo run --locked --release --example lab -- challenge > my-challenge.json
cargo run --locked --release --example lab -- exposure > my-exposure.json
cargo run --locked --release --example lab -- scale > my-scale.json
cargo run --locked --release --example lab -- replay motor-history.csv > my-replay.json
cargo run --locked --release --example lab -- audit service-outcomes.csv > my-audit.json
```

**Paired decisions.** The [benchmark](reports/bench.json) uses seeds 0–15. Each of six assets completes 1,200 batches per policy. One operating hour completes one batch, including the hour ending in failure. Repairs delay later batches. Each policy encounters the same batch-indexed demand, shocks, noise and missing readings. The six bounded first-order responses use rad/s, kPa, °C, m, V and mA. They share a relaxation equation with family-specific time constants and stress functions. Numerical convergence was checked against the analytical step response. Physical validation remains open.

The fixed interval is 96 batches. Condition checks use available inspections every 12 operating hours since service and a 0.70 wear threshold. Chains uses the fleet estimate, EWMA and RLS estimate wear rate, and a scalar Kalman filter tracks wear. These estimators require measured confirmation of at least 0.50 for additional early service. Only the oracle sees current hidden wear. It requests service at 0.96 and has no inspection charge. Shared faults propagate through two three-asset dependency paths.

The synthetic cost adds two units per planned stop, 20 per failure, one per offline hour and 0.05 per inspection. Early stops below 0.50 true wear count as false alarms. Downtime above 10% of operating time counts as a deadline violation per asset. A separate search over thresholds 0.60, 0.70, 0.80 and 0.90 on seeds 100–103 added 100 units per violation during selection and chose 0.80. Reported costs exclude that penalty.

Chains averaged 604.65 fewer cost units than fixed and **5.82 more than condition checks**. The paired 95% Student t interval for Chains minus condition was −3.70 to +15.33. This comparison does not establish an advantage over condition checks. The JSON score arrays follow the order in `policies`. These results apply only to the synthetic batch assumptions.

### Can Chains beat tuned condition checks?

The [challenge results](reports/challenge.json) cover a separate experiment with the same synthetic costs, shocks, inspection cadence and 7,200 completed batches per seed. The experimental `chains_projection` policy estimates a wear rate from the last inspection and operating age since service. Between inspections, it projects wear forward at that rate. The fleet estimate can adjust the projected increase by at most 25% in either direction. Early requests require at least 0.50 measured wear in the current cycle. Missing telemetry suppresses early requests. The 96-batch service limit remains in force.

The original tuned threshold came from seeds 100–103. The new [challenge harness](examples/lab/challenge.rs) searched the same ten thresholds for condition checks, the challenger and the rate-only comparison on seeds 200–215. Selection used cost plus 100 units per deadline violation. It then froze thresholds and evaluated seeds 1000–1063. Lower cost is better. Intervals use paired seed differences across 64 trials.

| Policy | Threshold | Mean cost | Challenger minus policy, 95% interval |
|---|---:|---:|---:|
| Published tuned condition | 0.80 | 2,621.71 | −41.76 [−47.90, −35.63] |
| Retuned condition | 0.82 | 2,626.83 | −46.88 [−54.31, −39.45] |
| Chains projection | 0.90 | 2,579.95 | — |
| Rate alone at the same threshold | 0.90 | 2,582.28 | −2.33 [−4.74, +0.07] |
| Independently tuned rate alone | 0.94 | 2,576.44 | +3.51 [+0.68, +6.33] |

**Chains projection cost less than each tuned condition policy in 63 of 64 trials.** Across all trials it recorded 323 fewer planned stops, 59 fewer failures, 10 fewer deadline violations and the same false alarm count as the published baseline. Both condition comparisons passed the cost and aggregate constraint checks.

The rate-only policy achieved the lowest mean cost after tuning. At the same threshold, the learned correction's cost interval included zero and it incurred five additional failures. The evidence supports projecting wear between inspections. A benefit from the learned correction remains unproven. Keep the challenger opt-in and compare future changes against tuned rate alone on fresh seeds.

### Beating the rate-only policy

The [exposure experiment](reports/exposure.json) compares a new [cumulative wear estimator](examples/lab/exposure.rs) with rate-only maintenance. It fits one robust ridge regression per equipment family using observed inspection labels. Inputs accumulate demand and its powers, response and its square, tracking error, movement and missing hours since service. Operating age and squared age capture longer trends. Service resets the history. The estimator never receives hidden wear or fault flags.

All policies share the same workloads, 96-batch service limit and cost accounting. The challenger and rate-only policies have the same inspection opportunities every 12 operating hours. Both require a measured wear of at least 0.50 for a forecast-based request and suppress early requests when telemetry is missing.

- **Fit** on seeds 300–363 using fixed-schedule histories.
- **Tune** on seeds 400–527 using 15 thresholds from 0.90 through 0.99 and the existing deadline penalty. The global rate comparator uses the best single threshold. Both family-specific searches reject thresholds that increase development failures for that family compared with rate alone at 0.94.
- **Evaluate** frozen policies on seeds 2000–2511 at 7,200 batches per seed. Each interval uses the 512 paired differences in total fleet cost. The gate requires a negative upper 95% bound and no aggregate increase in failures, false alarms or deadline violations against each tuned condition baseline and all three independently selected rate policies.

| Policy | Mean synthetic cost | Exposure minus policy, paired 95% interval |
|---|---:|---:|
| Published rate alone (0.94) | 2,595.74 | −3.40 [−3.99, −2.81] |
| Retuned rate alone (0.945) | 2,595.26 | −2.92 [−3.51, −2.32] |
| Rate alone tuned by family | 2,594.57 | −2.23 [−2.84, −1.62] |
| Rate alone using the exposure thresholds | 2,598.26 | −5.92 [−6.98, −4.85] |
| **Learned exposure** | **2,592.34** | — |

The exposure policy passed the synthetic gate. Against the strongest rate-only comparator, it cost less on 325 of 512 seeds and saved **0.086%** on average. It recorded 219 fewer planned stops, 18 fewer failures, four fewer deadline violations and the same false alarm count across all trials. Replacing the estimator with rate alone at identical thresholds also increased cost. This result applies to the new regression model in this simulator. The advantage is small and could disappear under different costs, sensor errors or workloads. The live learner and defaults remain unchanged.

### Neural maintenance and industrial replay (M12–M21)

Read the [study results and limits](reports/cycle/README.md) and [evaluation protocol](reports/cycle/protocol.md). The opt-in neural policy uses a two-step vector chain to correct exposure regression. The original 512-pair comparison missed the target against exposure. A separate 2,048-pair replication with unchanged weights and thresholds passed all four tuned comparisons at equal output. Mean neural cost was 0.44 synthetic units lower than exposure, with a paired 95% interval from −0.61 to −0.26. The original matched-threshold experiment was inconclusive. Performance regressed under unfamiliar cycling and nonlinear wear.

The reports include sample-level CSVs, price sensitivity, missing telemetry, calibrated intervals, remaining life, changing wear rates and disk restart tests through 100,000 assets. The 100,000-asset limit requires an explicit profile and sufficient logical memory. The default stays at 1,024.

Reproduce the lab locally with Rust and Python 3 using the repository root. The following Linux commands keep new files under `target/`. Compare fresh CSVs with the decompressed files under `reports/cycle/`. The Python summary command reads the archived CSVs and regenerates their JSON summaries.

```sh
cargo build --release --locked --example lab
target/release/examples/lab freeze > target/frozen.json
target/release/examples/lab study target/frozen.json > target/trials.csv
target/release/examples/lab replicate target/frozen.json > target/replicate.csv
target/release/examples/lab forecast target/frozen.json > target/forecast.json
target/release/examples/lab sustained > target/sustained.json
python3 scripts/study_report.py
```

For independent historical replay, download the original [UCI MetroPT-3 archive](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset). The [replay script](scripts/metro_replay.py) verifies its checksum. Run `python3 scripts/metro_replay.py target/metro.zip > target/metro.json`. The [historical report](reports/cycle/metro.json) includes prior input timestamps, reconstructed forecast times, incomplete days, reported maintenance dates, calibration and warning lead. The duty-based baseline alarmed on 48 of 50 scored later days. One reported failure onset was eligible. No field efficacy follows from that replay.

### One frozen maintenance policy

The [integrated policy](reports/unified/README.md) uses the same estimator, adaptation rules and service limits across [23 synthetic scenarios](reports/unified/integrated.md). On 2,048 fresh nominal pairs it cut mean cost by 0.408 units against independently tuned exposure (95% interval 0.178 to 0.639 lower), with 25 fewer failures, six fewer missed deadlines and unchanged false alarms. It also passed against tuned rate and both condition baselines.

The same policy recovered in all 768 histories for each of four changing wear regimes and beat both exposure and rate on fatigue, transient, creep and fouling. Across the full panel it passed both comparisons on 11 of 23 workloads.

**Uncertainty still has a cost.** Against the same candidate with suppression off, deferring requests under uncertainty reduced cost and missed deadlines but added 23 failures. The matched neural switch also missed. No live defaults changed.

Run `cargo run --release --locked --example lab -- integrated > target/integrated.csv` after building the lab. See the [reproduction guide](reports/unified/README.md#reproduce) and [independent cell, pump and drive tests](reports/unified/measurements.md). The latter include 1,234 eligible disk failures. They cannot establish maintenance savings in service.

### Adaptation, field evidence and fleet scale (M22–M32)

The [results and reproduction guide](reports/next/README.md) includes the [evaluation protocol](reports/next/protocol.md), seed-level trials and memory traces. On 512 synthetic paired seeds the new neural correction beat exposure at a shared 0.97 threshold. It had three more failures than independently tuned exposure. A separate adaptive policy beat tuned rate and exposure on both unseen creep and fouling workloads, but missed gradual recovery. The interval rule increased cost and deadline misses. All live defaults remain unchanged.

Independent wear validation is pending for all six equipment families. The industrial replay had five eligible turbine incidents and one eligible compressor incident. Turbine warning time fell by 2.5 hours at equal recall. These sparse results do not establish field performance.

**Owner-run eight-hour soak on Linux.** Use a disk-backed checkout, keep the machine awake and preserve the output log. Streaming checkpoint verification reduced peak RSS from 1,314,312 to 317,804 KiB in the six-cycle audit. The short smoke test verified two restarts. The full 100,000-asset soak is pending.

```sh
cargo build --locked --release --example fleet_load
TMPDIR="$PWD/target" target/release/examples/fleet_load soak > target/soak.jsonl
```

After a successful exit and 32 verified restarts, the final line must contain `"m23_pass":true`. Only then run the [experimental scale stages](reports/next/README.md#m23-and-m32-handoff) from the repository root.

```sh
sh scripts/m32.sh
```

The command validates `target/soak.jsonl` and attempts 200,000, 500,000 and 1,000,000 assets in separate 100,000-asset shards. It writes `target/stages.jsonl` on success and refuses to overwrite existing results. For other paths use `sh scripts/m32.sh SOAK_LOG OUTPUT_LOG`. No stage above 100,000 assets has been verified here.

### Other lab measurements

**One-step forecasts.** A separate two-step recurrent network uses previous demand, noisy response and service age to predict the next observed wear label. Each family uses 12,000 steps from seed 42 with a chronological 40/20/20/20 split for training, width selection, calibration and testing. Windows cannot cross splits. Missing inputs or labels exclude a window. Widths 1–4 use the same initialization seed and 30 epochs each. A candidate needs a validation mean absolute error improvement above 0.001 to replace the incumbent.

All six selected models beat width one on this single holdout. The nominal 90% absolute-residual intervals covered **80.5% to 94.1%** of held-out labels. Four families missed 90%. The lab counts abstentions whenever the interval contains 0.70. Serial dependence and sparse inspection labels limit interpretation. The original forecast study remains separate from the later M12 policy evaluation.

**Scale.** The [local measurements](reports/scale.json) cover 16, 128, 1,024 and 4,096 motors with 12 updates each. Throughput includes event construction. The p95 timer covers the kernel call. RSS is a Linux process sample before checkpoint serialization and may be unavailable elsewhere. Checkpoint size counts compact JSON bytes.

### Read-only replay and release checks

Supply a CSV with the exact header `asset,unix_seconds,unit,speed,wear`. Use increasing whole UTC hours per motor, nonnegative speed in `rpm` or `rad/s`, and optional wear in [0,1]. Replay converts speed to rpm, rejects malformed observations, counts missing hours and unlabeled rows, and emits an in-memory checkpoint as JSON. Keep this output private if the input contains site data.

For minute compressor telemetry run `cargo run --release --locked --example lab -- compressor compressor.jsonl`. Supply one complete frame per UTC minute per asset, in increasing timestamp order. For example,

```json
{"asset":"air-1","unix_seconds":1735689600,"pressure":9.2,"pressure_unit":"bar","temperature":65,"temperature_unit":"degC","current":2450,"current_unit":"mA"}
```

Absolute pressure supports Pa, kPa and bar. Temperature supports degC, degF and K. RMS current supports A and mA. The read-only adapter feeds hourly means in kPa, °C and A to the existing kernel, counts partial hours and interior gaps, and rejects reversed or duplicate minutes. Empty hours are skipped. No wear label is inferred. This adapter is separate from the retrospective MetroPT script.

The audit accepts `asset,record_id,forecast_utc,outcome_utc,risk,failed`. Give each record a unique ID, UTC epoch seconds exactly 24 hours apart, a probability in [0,1] and `true` or `false` for failure during that window. Supply ordered, non-overlapping windows per asset, including non-failures. The audit reports Brier score and five equal-width calibration bins. Empty bins are null.

**Real-world release remains blocked.** The public MetroPT-3 replay has incomplete service records and only one eligible later failure onset. The audit cannot verify that forecasts were recorded before outcomes or that records cover every eligible period. It always returns `release: false`. Retain the existing schedule and human review. Independent plant validation and prospective risk calibration remain necessary.

## What the kernel can do today

| Your starting point | Command | What you get |
|---|---|---|
| Multiple assets and changing telemetry | [`fleet simulate`, `fleet live`, `fleet inventory` and `fleet status`](#fleet-maintenance) | Per-asset learning, discovery and maintenance schedules |
| Ordered measurements and a known numeric target | [`create` and `run --trace`](#numeric-regression) | A scalar prediction averaged across saved chains, with intermediate values for debugging |
| Named equipment readings with optional outcomes | [`live PROFILE --state FILE`](#persistent-online-learning) | Persistent online corrections and selected sensors |
| Workforce scenarios | [`simulate --workforce`](#workforce-impact-simulator) | Interactive staffing, labor cost and sensitivity analysis by country and industry |
| Worldwide synthetic sample | [`simulate --world`](#global-control-atlas) | Offline HTML5 atlas with country and industry comparisons, model effect and CSV export |
| All catalog controls | [`simulate --compare`](#compare-work-hours-across-industries) | Live progress, work hours recovered by industry and detailed JSON for every control |
| A pump scenario in YAML | [`simulate --report`](#predictive-maintenance) | An offline comparison with alarm hours, servicing, speed, resource use and forecast errors |
| A sequence of hourly pump observations | [`simulate --stream`](#stream-observations-locally) | One JSON recommendation per observation, including predicted wear, active inputs and stability |

### Compare work hours across industries

Run the full comparison from the repository root. This example leaves progress and the final industry table visible in the terminal and saves the complete JSON report to a file.

```sh
cargo run --release --locked -- simulate 720 42 --compare > comparison.json
```

The command runs the dedicated pump experiment under both policies, then compares maintenance policies for **one simulated asset per built-in control** from [controls.csv](controls.csv). Each pair starts with the same state and follows the same seeded demand schedule. The separate pump benchmark retains its original `adaptive` and `fixed` JSON keys. Only the catalog pump contributes to fleet totals. `--config` changes pump settings and can supply the shared duration and seed. The comparison uses the built-in fleet catalog and synthetic service rules below. Use `fleet simulate PROFILE HOURS --all` for extra YAML controls and site-specific schedules.

**During the run**, standard error shows pump progress, then fleet totals after the first hour, roughly every tenth of the run and at completion. Each fleet update includes controls, admitted parameters, work hours for both policies, signed recovered hours and the number of industries ahead, tied or behind. At the end, a table lists every industry and the fleet total. Redirect stderr separately with `2> comparison.log` to keep that text. Standard output contains one JSON document.

**Recovered work hours = adaptive equipment-hours online − fixed equipment-hours online.** One control running for an hour earns one equipment-hour. Two controls running together earn two. Negative values mean additional downtime under the adaptive policy. These are simulated availability differences. They do not measure staff hours saved, output volume or financial returns.

| Comparison rule | Fixed fleet | Adaptive fleet |
|---|---|---|
| Planned maintenance | After 96 running hours | Same interval, with earlier condition-based service |
| Wear observations | No early intervention | Every fourth simulation hour while running, starting at hour zero |
| Early service | None | Measured wear reaches 0.7, or a model review at 0.7 after a full training window and a latest observed wear of at least 0.5 since service |
| Planned downtime | 1 hour | 1 hour |
| Failure at wear 1.0 | 8 repair hours | 8 repair hours |

The [comparison model](src/fleet/compare.rs) starts downtime in the following hour. Failure takes priority over planned service. Completion resets wear and restarts the interval. Only offline hours inside the requested duration count. For each policy, work hours plus planned and repair downtime equal duration times control count. The model assumes independent assets and available service crews. It acts on qualifying model reviews only inside this experiment. Live reviews remain advisory. Gains reflect both the maintenance rules and learning. They cannot be attributed to the predictor alone.

**Parameters** count admitted control–signal pairs once. Each control starts with demand, its feedback field and stress. Drift appears from zero-based hour 12. With sufficient memory the 68 controls grow from 204 to 272 parameters. Shared names count separately across machines. Repeated readings and neural weights do not increase this count.

Selected results for 720 hours and seed 42 with all signals admitted follow. The total includes all 56 industry labels.

| Industry | Controls | Parameters | Fixed hours | Adaptive hours | Recovered hours |
|---|---:|---:|---:|---:|---:|
| Agriculture | 2 | 8 | 1,353 | 1,416 | +63 |
| Automotive | 1 | 4 | 713 | 713 | 0 |
| Spacecraft | 2 | 8 | 1,377 | 1,423 | +46 |
| Water | 1 | 4 | 713 | 711 | −2 |
| **All industries** | **68** | **272** | **46,553** | **48,269** | **+1,716** |

Read `fleet.totals`, `fleet.by_industry` and `fleet.by_control` in `comparison.json`. Each control includes its `industry`, admitted `signals` and `summary`. Summaries contain `controls`, `parameters`, `recovered_work_hours`, `model_service_requests` and the `fixed` and `adaptive` hour breakdowns (`work_hours`, `planned_downtime`, `repair_downtime`). A model request counts when issued, even if its service would begin after the run ends. `fleet.assumptions` records the timing and thresholds.

For the separate pump benchmark, read `alarms` alongside `mean_speed`, `mean_cooling` and `mean_oil`. A lower alarm count may come with slower operation or higher resource use. [Generate the offline pump replay](#predictive-maintenance) to see when those trade-offs occur.

## Workforce impact simulator

**Explore the example.** Download [the 720-hour workforce report](reports/workforce-720.html) with GitHub’s **Download raw file** button. Open the saved file in a browser with JavaScript enabled. The report runs offline. You can change staffing assumptions without installing Rust or rerunning the simulation.

**Run a fresh simulation.** Follow the [setup instructions](#run-the-world-simulation) to install Rust and clone the repository. From the directory containing `Cargo.toml`, run the following on Linux or macOS.

```sh
cargo build --release --locked
./target/release/industry simulate 8760 42 --workforce > my-workforce.html
```

On Windows, run these commands in PowerShell.

```powershell
cargo build --release --locked
cmd.exe /c "target\release\industry.exe simulate 8760 42 --workforce > my-workforce.html"
```

Wait for `World 182/182 economies` and the terminal prompt to return, then open **my-workforce.html**. The terminal reports equipment-hours. The browser calculates person-hours and full-time equivalent (FTE) workloads from the recorded maintenance events.

The standalone `--workforce` mode defaults to 8,760 hours and seed 42. Newly generated `--world` reports also offer **Workforce view** for their own duration. Older reports lack activity counters and need a fresh simulation. Choose a new filename to preserve earlier results.

### What the 720-hour run says

For the linked seed 42 run, the workforce model converts simulated downtime, inspections and model requests into person-hours using the default staffing assumptions. Set the duration to 720 in the commands above to reproduce the example.

| Assumed work, in person-hours | Fixed | Condition checks | Chains |
|---|---:|---:|---:|
| Planned service, one technician per offline hour | 24,020 | 55,389 | 59,249 |
| Repair, two technicians per offline hour | 352,010 | 0 | 0 |
| Inspections, five minutes each | 0 | 15,493.75 | 15,445.75 |
| Model reviews, 15 minutes each | 0 | 0 | 4,974.25 |
| **Total** | **376,030** | **70,882.75** | **79,669** |

Chains requires 296,361 fewer modeled person-hours than fixed scheduling and **8,786.25 more than condition checks**. The fixed policy accounts for 176,005 repair hours. Assuming two technicians throughout every outage drives much of the difference. Adjust crew coverage for waiting time before interpreting the staffing scenario.

### Run a staffing scenario

1. Choose a country, industry and baseline. Compare both fixed scheduling and condition checks alone. The second comparison isolates the effect of adding model reviews.
2. Enter average planned and repair crew coverage, person-minutes per inspection and review, and optional operating support per online hour. Choose **Apply scenario**. These are editable assumptions shared across the sample. Changing them recalculates labor and cost for the same equipment events.
3. Set hours per week and working weeks per year. The [workload calculation](src/fleet/compare/workforce.js) divides person-hours released by weekly hours × weeks × simulated hours / 8,760. For a short run this is an average staffing equivalent over the observed period, sensitive to maintenance timing.
4. Set the share of released capacity reused elsewhere. The default is 100%. Each country × industry cell accounts for released and added workloads separately before aggregation. Unassigned FTE is the unreused share of positive releases. A positive hourly cost values the net workload change in USD at a single user-supplied rate. The default zero disables valuation. This excludes equipment, training and implementation costs.
5. Use **Results explorer** to compare economies and industries. **Export CSV** includes the selected baseline, inputs, event totals and resulting workload for each matching country × industry row. Export before closing the tab to keep your scenario. Reloading the page or choosing **Restore defaults** resets the numeric assumptions.

Positive differences mean labor released. Negative differences mean additional work. This synthetic sample supplies no evidence of headcount reductions or actual layoffs. It assumes tasks add without overlap, unlimited crew availability and no scheduling delays. Before drawing staffing conclusions, measure actual technician time, inspection automation, overtime, travel, minimum shift coverage, unfilled positions, reassignment options and local costs. Employment data sizes the sample only.

## Global control atlas

Follow the [world simulation quick start](#run-the-world-simulation) to build the executable and generate your offline HTML5 report.

`simulate --compare --world` selects the same worldwide comparison. Duration and seed default to 720 and 42. Use `--compare` alone for the original pump and 68-control fleet JSON report. Use `--report` for the pump replay. World mode rejects pump configurations, checkpoint paths and unrelated simulation modes.

### Read the report

- Start with the worldwide totals. Select a country or territory on the map or in the menu, then select an industry. The map keeps all economies visible for comparison. The map baseline switches between fixed and condition-only maintenance.
- Compare **downtime** under three policies. The headline measures the whole Chains policy against fixed maintenance. The separate model comparison measures the incremental effect of adding model decisions to condition checks.
- Open **Results explorer** for totals by economy, industry or country × industry. Select column headings to sort and row names to drill down. Search limits the table. Export CSV downloads the underlying country–industry rows for the current selection, with source year, employment, control mix, parameters, updates, requests and work hours. Use Reset filters for the complete panel.
- Open **Control types and kernel inputs** for the signal definitions and **Methods & sources** for assumptions, attribution and limitations. Countries missing from the generalized map remain selectable in the menu.

### What makes a worldwide sample

The [embedded panel](data/activity.csv) contains 182 economies and 19 sections of [UN ISIC Rev. 4](https://unstats.un.org/unsd/classifications/Econ/Download/In%20Text/ISIC_Rev_4_publication_English.pdf), from agriculture to other services. It omits households and extraterritorial organizations. Each positive country–sector cell receives one control plus one for each full million employed people. The floor gives small sectors visible coverage and overweights them relative to proportional sampling. Countries without data are excluded.

The 3,458 cells produce **6,269 synthetic controls**. The scenario cycles through [curated equipment lists](data/sectors.csv) with a seeded starting point. It combines the 68 [base controls](controls.csv) with [45 world-only profiles](data/extra-controls.csv). Aerospace systems appear as research equipment analogues. No catalog assignment asserts a particular country operates a specific device.

The input is [ILOSTAT modeled employment](https://ilostat.ilo.org/data/bulk/) by activity, including imputed estimates. Employment determines sample size only. These figures cannot establish an installed control count, national productivity, market share, labor hours saved or actual worldwide economic impact. Countries use the latest complete year through 2024. Seven use older data, including Syria in 2012 and South Sudan in 2014. The outcomes reflect scenario composition and demand phases. Comparisons across economies are illustrative.

### Kernel handling and common denominator

The [world runner](src/fleet/compare/world.rs) processes countries in small batches on two workers. Each control gets an independent instance of the live fleet engine, a matched demand phase across policies and a distinct history. Only summary data survives the trial. Memory for model history stays bounded as the duration grows. World mode uses its own fixed limits and does not reuse production checkpoints or fleet YAML limits.

Each control starts with 16 shared channels and eight family-specific transforms. At zero-based hour 12 the kernel admits eight drift channels without discarding its learned state. Each complete model handles 32 inputs. They include demand, feedback, stress, tracking error, rates of change, service age and family-specific proxies. These are dimensionless engineered features, many correlated, not individual readings from physical devices. The report counts each input once per model. It separately counts label updates and final active neurons.

The fixed baseline runs 96 hours between one-hour services. Failure at full wear instead takes eight repair hours. The condition-only policy also inspects every 24 simulation hours while running and services at 70% measured wear. Chains adds online predictions with a four-label scoring window, eight active neurons maximum and a learning rate of 0.35. After four labels, an early model request needs at least 50% measured wear since service and predicted wear of 70% or more. These experiment settings differ from the four-hour observations in the standard catalog comparison.

**Recovered hours per 1,000 scheduled equipment-hours** equals 1,000 × (Chains work hours − baseline work hours) / (controls × duration). The denominator uses the sum of scheduled equipment-hours. It does not average national percentages. Positive and negative changes are both retained.

| Default scenario, 720 hours and seed 42 | Work hours | Offline hours |
|---|---:|---:|
| Fixed schedule | 4,313,655 | 200,025 |
| Condition checks | 4,458,291 | 55,389 |
| Chains with learned reviews | 4,454,431 | 59,249 |

The sample has 4,513,680 scheduled equipment-hours, 200,608 admitted inputs and 185,349 learning updates. Chains recovers 140,776 hours over fixed scheduling (31.19 per 1,000) and loses 3,860 hours compared with condition checks alone. This example shows why the model needs its own baseline. No field performance is implied.

### Data provenance and refresh

- ILO, ILOSTAT, [EMP_2EMP_SEX_ECO_NB_A](https://rplumber.ilo.org/data/indicator/?id=EMP_2EMP_SEX_ECO_NB_A), both sexes (`SEX_T`), `ECO_ISIC4_A` through `ECO_ISIC4_S`. Adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The extract converts thousands to persons, excludes regional aggregates and selects the latest complete year per economy through 2024. The ILO has not endorsed the scenario. See [ILO terms](https://www.ilo.org/rights-and-permissions).
- [World Bank metadata](https://data.worldbank.org/indicator/NV.IND.MANF.CD) supplies country names and a nonaggregate filter. Taiwan is included separately. [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) supplies public-domain 1:110m boundaries rounded into offline SVG paths.
- The source snapshot was prepared on 2026-12-25. To rebuild the data files, run `python3 scripts/world_data.py /tmp/chains-source-cache` from the repository root. The script downloads missing files and reuses cached files. Upstream revisions can change coverage, totals and tests. Review the data changes, rerun verification and regenerate the HTML. No download is needed for ordinary builds or simulations.

## Fleet maintenance

Build with `cargo build --release --locked` and run from the repository root.

```sh
./target/release/industry fleet catalog
./target/release/industry fleet simulate fleet.yaml 120 --all > fleet-run.jsonl
./target/release/industry fleet live fleet.yaml --state fleet.ckpt < fleet.jsonl
./target/release/industry fleet status fleet.yaml --state fleet.ckpt
```

The built-in catalog contains 68 examples, including water treatment, machine tools, power systems, transport, orbital habitats and planetary equipment. The [example profile](fleet.yaml) pairs a pump with an orbital reaction wheel. Omit `--all` to simulate only configured assets. With it, Chains adds one example per [catalog entry](controls.csv), each with a synthetic 96-hour inspection interval and 0.7 wear threshold. These values are for experiments only. Fleet mode never connects to equipment or sends commands.

### Model a control

The catalog maps examples to six families. Each synthetic asset follows a changing demand with a first-order lag. Wear reduces response and accumulates with stress from speed, flow, temperature error, travel, electrical load or sensor activity. At hour 12 a noisy drift input appears. Service on the hour after a task becomes due resets the whole asset's simulated wear. This simplification includes inspections. The simulation assumes unlimited service capacity.

Set `observe_every` to the number of hours between wear labels (default 1). Compare `predicted_wear` with `true_wear` on rows where `wear` is null to evaluate estimates between observations. Both wear and plant signals are dimensionless. Equipment names share family equations. Validate a separate model and schedule for each real installation.

For a new type, add a top-level list like this to a profile. Choose `rotary`, `thermal`, `motion`, `fluid`, `power` or `sensing`. Use the new control name in an asset or run with `--all`.

```yaml
controls:
  - {control: reel, industry: cable, family: rotary, feedback: speed, inspection: tensioner}
```

### Automatic control discovery

Start with an empty YAML object and a new state path. The following example needs no training CSV, catalog edits or preconfigured asset. The sample task and measurements are synthetic.

```sh
work=$(mktemp -d)
printf '{}\n' > "$work/profile.yaml"
./target/release/industry fleet live "$work/profile.yaml" --state "$work/site.ckpt" <<'JSONL'
{"asset":"rack-1","hour":0,"inputs":{"flow_lpm":10},"wear":0.1}
{"asset":"rack-1","hour":1,"inputs":{"flow_lpm":12,"pressure_kpa":120},"wear":0.15}
{"asset":"rack-1","hour":2,"control":"pump","add_tasks":{"seal":{"interval":24,"threshold":0.7,"limit":{"input":"pressure_kpa","high":150}}},"inputs":{"pressure_kpa":155}}
{"asset":"deck-2","hour":0,"inputs":{"capstan.speed":5,"capstan.load":2}}
JSONL
./target/release/industry fleet inventory "$work/profile.yaml" --state "$work/site.ckpt"
./target/release/industry fleet status "$work/profile.yaml" --state "$work/site.ckpt"
```

The first row yields `auto-fluid`. The second adds a pressure signal, identifies a possible `pump` and suggests `seal` as an inspection topic. The third confirms the control and adds a task. The reading crosses its high limit, so `seal` is due immediately even though its interval deadline is hour 26. The fourth discovers a new type named `capstan` from a shared prefix. Both assets have independent learned state.

To record completed work later, reopen the same state with the same profile. A fresh measurement can immediately retrigger an alarm if the condition persists.

```sh
printf '%s\n' '{"asset":"rack-1","hour":3,"completed":["seal"],"inputs":{"pressure_kpa":125}}' |
  ./target/release/industry fleet live "$work/profile.yaml" --state "$work/site.ckpt"
```

The new deadline is hour 27. A completion updates the schedule only. Supply a measured `wear` value to teach the live model about a change in condition.

#### How the kernel assigns a type

1. A catalog or YAML control explicitly supplied by the operator has priority. The assignment is fixed. Omit `control` for automatic discovery. A new unrecognized control name is retained as a local alias when accompanied by telemetry.
2. The kernel uses admitted signal names accumulated for this asset. Two or more keys that all start with the same `type.` prefix identify the type. A catalog prefix selects the corresponding definition. An unknown prefix creates a provisional name and the following rules can still suggest a family. A supplied alias takes precedence over the generated name.
3. The [classifier](src/fleet/discovery.rs) splits names at non-ASCII-alphanumeric separators and lowercases the tokens. Exactly one matching token pair identifies a candidate catalog control. Tokens may come from separate fields. For example `rpm` and `current_a` suggest a motor.
4. With zero or multiple pair matches, the family with the most distinct recognized tokens wins. A tie or absent evidence leaves the inferred family null and the fallback name `generic`. A unique family yields `auto-rotary`, `auto-fluid`, `auto-thermal`, `auto-motion`, `auto-power` or `auto-sensing` unless a prefix or alias supplies the name.

| Candidate | Tokens | Candidate | Tokens |
|---|---|---|---|
| pump | flow + pressure | compressor | suction + discharge |
| motor | rpm + current | reaction-wheel | momentum + rpm |
| servo | position + torque | valve | opening + flow |
| inverter | dc + ac | chiller | coolant + temperature |
| conveyor | belt + speed | thruster | thrust + rpm |
| gripper | grip + force | transformer | primary + secondary |

| Family | Recognized tokens |
|---|---|
| Rotary | rpm, speed, torque, vibration, momentum |
| Fluid | flow, pressure, psi, bar, level, permeate, airflow |
| Thermal | temperature, temp, heat, coolant, humidity |
| Motion | position, angle, travel, force, azimuth, opening |
| Power | voltage, current, power, watts, amps, kw |
| Sensing | reading, latency, signal, counts |

Classification is provisional until confirmed. Each new admitted key can change the evidence, including breaking a shared prefix. Send a known `control` on a later row to confirm or correct a provisional result without losing samples, signals, tasks or learned weights. A declared control cannot subsequently change for that asset. Use a new asset ID when replacing equipment. Check for spelling mistakes in unfamiliar names.

These are name-based heuristics. They cannot identify hardware from an opaque tag or establish physical units. An inspection hint creates no job. Automatic types belong to the asset's checkpoint and do not edit the global catalog. To reuse a definition in simulations, add it to the profile's `controls` list with a chosen family and start a fresh experiment.

#### How parameters enter the model

Each admitted signal gets a permanent input index and three candidate tanh offsets. Its first reading sets its center. Missing values contribute a centered zero. For signals acquired during discovery, the first change fixes the scale to the greatest of the absolute change, one millionth of the absolute center and 1e-12. Until then, the centered value remains zero. This lets a small change around a large baseline influence learning. A noisy first change can distort the scale. Inspect it in `fleet inventory`.

Signals acquired with a declared type use `max(1, abs(center))`. Confirmation keeps existing calibration. Inventory reports `scale: null` for the declared default and `scale: 0` for a pending calibration. Send stable units for each key. Changing a key's units silently changes the meaning of its model.

When a new parameter arrives partway through a learning window, the kernel treats earlier missing observations as centered values. It preserves the existing candidate scores, active neurons, bias, weights and sample count. A continuous stream of new keys can therefore complete scoring windows. The learner scores usefulness from labeled residuals. Family suggestions never supply wear labels, transfer another machine's weights or impose maintenance deadlines.

### Stream observations and schedule work

Start `fleet live` without input redirection for a continuous JSON Lines feed. The [sample feed](fleet.jsonl) registers a servo, detects an excursion and records a pump calibration. Use a fresh checkpoint for a replay. The final queue shows alignment due on line-3 and the next pump calibration at hour 121.

- Each row needs an `asset` and a nonnegative integer `hour` strictly increasing for that asset. Combine same-hour events. For automatic discovery, supply at least one numeric input on the first row.
- Supply numeric `inputs` with stable names and units. Optional `wear` from 0 to 1 trains the model after prediction. Without labels, the asset can acquire new signals and track scheduled work but cannot learn a wear mapping.
- Use profile `tasks` or live `add_tasks` to define up to 32 unique jobs per asset. Each needs a positive hourly `interval`. The first deadline is one interval from hour zero for configured jobs or from registration for live jobs. Optional `first_due` specifies an absolute hour.
- A measured wear `threshold` or raw input `limit` with `low`, `high` or both triggers at equality or beyond. The model's input budget does not restrict these checks. `unchecked` identifies tasks missing their limit input. Alarms persist until `completed` lists the job. Completion restarts its interval before evaluating that row's readings.
- `due` lists mandatory work under the supplied rules. After at least one window of labels, `review` flags predicted threshold crossings on unlabeled input rows for human review. Estimates alone never trigger service. `status` sorts the saved schedule by alarm, due state, overdue hours and deadline. It uses each asset's last reported hour. Send periodic rows to advance time.
- Use one writer per checkpoint. Every accepted row atomically saves the fleet before acknowledgment. Invalid rows produce an `error` response and streaming continues. Storage failures stop the process. A changed profile requires a new checkpoint.

### Fleet reference

An empty `{}` profile uses the following defaults. Rejecting unknown configuration fields helps catch misspellings. The example [fleet.yaml](fleet.yaml) overrides several limits and learning settings.

| Profile key | Default | Meaning and accepted values |
|---|---|---|
| `assets` | `{}` | Asset IDs mapped to a known `control` and optional `tasks` map |
| `controls` | `[]` | Extra catalog definitions with unique names, industry, family, feedback and inspection. Feedback names `demand`, `stress` and `drift` are reserved |
| `observe_every` | 1 | Positive integer interval for exposing synthetic wear labels, starting at hour 0 |
| `budget_kib` | 16384 | Estimated fleet storage allowance from 1 to 1,048,576 KiB |
| `reserve_mib` | 64 | Available memory to leave free from 0 to 1,048,576 MiB |
| `max_assets` | 1024 | Fleet size from 1 to 100,000, including configured assets |
| `max_inputs` | 256 | Admitted signals per asset from 1 to 4,096 |
| `growth` | shared defaults | [Learning settings](#how-neurons-grow-and-retire) for independent per-asset models |

**Live input.** Each object requires `asset` and `hour`. Optional fields are `control`, `inputs`, `wear`, `add_tasks` and `completed`. Names must have non-whitespace content and no control characters. Supply numeric readings with absolute value at most 1e100. Hours, deadlines and intervals are integers capped at 2⁶³ − 1. Deadlines may be zero. Intervals must be positive. A `limit` takes an `input` and at least one finite bound. When both are present `low` must be below `high`. Wear thresholds are inclusive from 0 to 1. Job names must be unique within the asset. You can add jobs during a run. Editing or removing a job requires a new plan. Complete only previously registered jobs, once per row.

**Output.** Fleet commands write one JSON object per line. These fields distinguish a forecast from a measurement and scheduled work from model suggestions.

| Live or simulation fields | Interpretation |
|---|---|
| `asset`, `control`, `hour`, `classification` | Identity and type source. Inferred records include family, matched catalog ID if any, evidence and optional inspection hint |
| `wear`, `predicted_wear` | Optional observed wear and estimate before learning, clipped to [0, 1]. Cold-start prediction is zero |
| `trained`, `samples`, `window_rmse` | Whether this row supplied wear, cumulative label count and last completed window's root mean squared error on raw model residuals. Null until a window completes |
| `inputs`, `discovered`, `skipped`, `selected` | Number of retained keys, keys admitted this row, keys deferred for capacity and inputs with active neurons after training |
| `due`, `next_due`, `completed` | Currently due jobs, earliest interval deadline or null and accepted completions. An alarm can make a job due before that deadline |
| `review`, `unchecked` | Tentative wear-based review list and jobs whose raw limit input was missing. Review requires an admitted reading, no wear label, enough previous labels and a job not already due |
| `estimated_bytes`, `available_bytes`, `pressure` | Estimated fleet usage, sampled free capacity when known and whether the reserve has been reached |
| `true_wear`, `demand`, `feedback` | Simulation-only ground truth, requested level and synthetic response |
| `error` | A rejected live event. No changes are saved for that event |

`fleet catalog` prints the built-in entries, sorted by name. `fleet inventory` reads a saved fleet and prints each asset's identity, classification, signal keys and calibration, sample count, last hour and window RMSE. `fleet status` reads the same checkpoint and prints one row per task with `asset`, `task`, `due_hour`, `due`, `condition_alarm`, `overdue_hours` and `last_hour`. A fleet with no jobs has an empty status list. Both commands require a saved checkpoint and leave it unchanged.

### Memory and throughput

`budget_kib` limits estimated persistent model and schedule storage. Accounting reserves 2 KiB per asset, 64 bytes per permitted neuron and 512 bytes per signal or job. Set `max_assets` and per-asset `max_inputs` to bound discovery. New keys compete in lexical order within each row. `skipped` keys can be retried. Names are limited to 96 bytes and input lines to 64 KiB including the newline.

Chains samples Linux MemAvailable and visible cgroup v2 root headroom when available. At or below `reserve_mib`, new assets and tasks are rejected, new inputs are skipped and neuron growth pauses. Existing models can still learn. When `available_bytes` is null only configured bounds apply. `estimated_bytes` excludes temporary buffers, profiles, allocator overhead and other process memory. It cannot guarantee uptime. Checkpoint writes scale with the entire fleet. For high rates, partition assets across independent processes and checkpoint paths.

## Parallel inference and automatic saves

The [stream pipeline](src/checkpoint.rs) has one inference worker and one ordered writer. The worker computes the current prediction with the prior model, applies any learning, then hands over an immutable snapshot and reply. While the writer saves that snapshot the worker can process the next row. That next prediction already sees the previous update. The handoff has no queue, so a slow disk or output consumer limits intake to one event ahead.

| Command | Save point | State retained |
|---|---|---|
| `fleet live` | Every accepted row, including unlabeled readings and completions | All asset models, calibration, inferred types, pending windows, hours and jobs |
| `live` | Every row with `actual` | Frozen base chains and adaptive layer. Prediction-only rows leave the file unchanged |
| `simulate --stream --state FILE` | Every valid row | Pump session, previous forecast model, feature selection and stability |
| `simulate --state FILE` with CSV output | End of each successfully written chunk | Session, simulated plant, hour and random generator |
| `create` | End of each training run | A new chain file with the best training epoch and normalization |
| `fleet simulate`, `simulate --compare`, `simulate --world`, `simulate --workforce`, `simulate --report`, `run`, `inventory` and `status` | No model writes | Redirect results if you want to keep them |

The first three modes overlap saving and inference when input is already available. A client that waits for each reply before sending another row sees the full save latency. The pump also runs planning and learning on a separate two-worker pool. Fleet snapshots share unchanged assets through reference counting and copy the asset being edited. Scalar snapshots share the frozen ensemble. The memory budget excludes the extra index and temporary copies.

The writer serializes each complete checkpoint into a temporary file beside its destination, flushes it, synchronizes the file and installs it atomically. It acknowledges rows in order after any required write succeeds. No training updates are coalesced. End-of-input drains the final handoff. Only the latest checkpoint is retained. There is no built-in checkpoint history, multi-writer coordination or guarantee of exactly-once delivery after a crash. A process can stop between installing a file and delivering its response. Check the saved hour or label count before replaying uncertain input.

## Persistent online learning

Build with `cargo build --release --locked`. The [motor profile](motor.yaml) predicts bearing temperature from three named inputs. It starts at the configured target center and needs no CSV. Run these two processes from the same directory.

```sh
printf '%s\n' '{"inputs":{"load_pct":75,"ambient_c":22,"vibration_mm_s":3},"actual":70}' |
  ./target/release/industry live motor.yaml --state motor.adaptive.json
printf '%s\n' '{"inputs":{"load_pct":75,"ambient_c":22,"vibration_mm_s":3}}' |
  ./target/release/industry live motor.yaml --state motor.adaptive.json
```

With a new checkpoint the first prediction is 60 °C. The next is 61.2 °C. Each JSON line returns the prediction **before** learning from that row. Supply `actual` for the corresponding inputs to train. Omit it for read-only prediction. Statistics and neuron lists reflect the completed update. For delayed labels, resubmit the original inputs with their outcome once. Duplicate labeled records train twice.

The scalar YAML profile requires `asset`, an ordered list of `inputs` and a `target`. Each signal has a unique nonempty `name`, finite `center` and positive finite `scale`. Optional `ensemble` selects a numeric configuration and requires at least two inputs. Optional `growth` overrides the settings below. Response fields include `asset`, `target`, `baseline`, `prediction`, `trained`, `samples` and the layer diagnostics. Input normalization must remain finite. Normalized target errors above 1e12 in magnitude stop the stream.

### Choose the starting model

- **New equipment** — copy [motor.yaml](motor.yaml), choose a unique asset ID and define 1–1024 inputs and one target in consistent units. The layer uses (reading − center) / scale. Scales must be positive. Each row must have exactly the configured inputs. Start a fresh checkpoint when changing the schema or settings.
- **Existing numeric chains** — [live.yaml](live.yaml) references the ensemble configuration relative to the profile. Names, order and target must match. The first labeled update saves the frozen ensemble with its adaptive correction. Subsequent launches use that copy even if new chains have been created. The original chain files remain unchanged.
- **Simulated pump** — [pump-live.yaml](pump-live.yaml) enables a separate growing correction for temperature, vibration and wear. The existing pump physics and hourly input contract still apply. Other pump profiles can opt in with `growth: {}`. Ordinary numeric `run` and default pump experiments retain their earlier behavior.

```sh
./target/release/industry create industry.yaml
printf '%s\n' '{"inputs":{"a":0.8,"b":0.6,"c":0.9,"d":0.7,"e":0.3,"f":0.5},"actual":0.7}' |
  ./target/release/industry live live.yaml --state chains.adaptive.json

# Continue the same synthetic experiment in two chunks
./target/release/industry simulate 181 --config pump-live.yaml --state sim.adaptive.json > first.csv
./target/release/industry simulate 539 --config pump-live.yaml --state sim.adaptive.json > next.csv

# Replay hourly observations with a separate checkpoint
printf '%s\n' '[43,1.6,0.04,1,0,0,0]' '[49,2,0.05,1,0.8,0.4,0.6]' |
  ./target/release/industry simulate --stream --config pump-live.yaml --state pump.adaptive.json
```

### How neurons grow and retire

The [shared layer](src/adaptive.rs) starts with a trainable bias. Normalized updates adjust its weights at each labeled observation. Every `window` samples it scores three tanh offsets per input against the residual error. When normalized RMSE exceeds `grow_rmse` and estimated mean squared error improvement exceeds `min_gain`, it can add one neuron. It keeps at most one per input up to `capacity`. A neuron retires when its estimated removal cost stays below one quarter of `min_gain` for `patience` windows. The `rate` controls weight updates. Selected inputs indicate predictive usefulness on recent data, not causation.

For scalar streams, inspect `selected_inputs`, `neurons` (input and offset), `added`, `retired` and `window_rmse` in target units. Pump stream responses and simulation summaries expose `growth` in temperature, vibration, wear order. Growth thresholds use scales of 1.2 °C, 0.24 mm/s and 0.001 wear fraction. The original pump feature mask and replay input count describe the original correction only. Growth changes clear forecast stability.

All fields of `growth` are optional. The defaults below apply to fleet and scalar learning. In pump profiles the extra layer is disabled until `growth` is supplied. Pump `window` and `growth.window` control separate calculations.

| Key | Default | Inclusive range | Purpose |
|---|---:|---:|---|
| `window` | 32 | 4–100000 | Labels per scoring window |
| `capacity` | 16 | 1–512 | Active neuron limit per layer |
| `rate` | 0.12 | 0.00001–1 | Normalized update step |
| `grow_rmse` | 0.12 | 0.000001–100 | Error threshold for adding a candidate |
| `min_gain` | 0.001 | 1e-12–100 | Minimum estimated reduction in normalized squared error |
| `patience` | 3 | 1–10000 | Consecutive low-contribution windows before retirement |

The candidates use offsets 0, −1 and +1. Training clips normalized residuals to ±10 for weight and candidate updates. Window RMSE uses the unclipped residual. Constant sensors cannot qualify on bias alone. Tune with chronological holdout data. Compare estimates computed before the label was learned, and monitor both error and how often input selection changes.

### Restart behavior

Use a separate private state path per asset and mode, with one writer per file. Paths resolve from the working directory. The [checkpoint writer](src/checkpoint.rs) replaces the file atomically after each labeled scalar observation, each accepted pump stream reading or each successfully completed CSV chunk. A stream restart retains the pending forecast. Send zero controls after a break to skip learning across the gap. A CSV restart retains plant state, hour and random generator position. Each chunk has its own header and summary. Only its duration can change. Paired comparisons and reports always start fresh.

Checkpoints contain model data and are distinct from portable numeric snapshots. Reusing a path with an incompatible profile or version fails. Keep backups. The full state is rewritten on each save, so measure storage latency for large ensembles. These CPU experiments provide no hard real-time scheduling or device actuation.

## Kernel architecture

[The CLI](src/main.rs) dispatches to three prediction paths. All three use shared adaptive correction and checkpoint code. Each path has its own model, training cycle and state.

```mermaid
flowchart TD
    CLI["industry CLI"] --> N["Numeric regression"]
    CLI --> P["Pump simulation"]
    CLI --> A["Fleet observations or synthetic plants"]
    A --> B["Classify control and admit parameters"]
    B --> G["Per-asset wear model and jobs"]
    G --> H["Live fleet checkpoint and replies"]
    N --> C["Two inputs to one scalar per stage"]
    C --> E["Average saved chains"]
    E --> L["Optional live correction"]
    CLI --> L
    L --> K["Per-asset checkpoint"]
    F --> K
    P --> S["Hourly observations"]
    S --> F["Forecast and adapt"]
    F --> D["Simulated action or JSON advice"]
```

- **Fleet maintenance** combines [schema discovery](src/fleet/discovery.rs), [synthetic plant models](src/fleet/simulation.rs) and [per-asset learning and scheduling](src/fleet.rs).
- **Numeric chains** combine two inputs, then pass the result and the next parameter to another network. This keeps each [stage](src/net.rs) small. Input order matters because each stage passes only one number forward.
- **Predictive maintenance** starts with a [nominal pump model](src/maintenance.rs) and learns corrections while the simulation runs. It can change which inputs contribute to those corrections without rebuilding the executable or retraining a saved numeric chain.

[Save and restore](#save-and-restore-from-the-cli) preserves the numeric ensemble. Use `--state` to resume pump learning. All paths run on the CPU. The pump uses two workers to plan and learn in parallel.

### Inside one pump hour

```mermaid
flowchart TD
    A["Read sensors, demand and previous controls"] --> B["Plan with the current model"]
    A --> C["Score the prior forecast against the observation"]
    B --> D["Compare 27 actions over 12 hours"]
    C --> E["Update weights and evaluate input subsets"]
    D --> F["Issue this hour's decision"]
    E --> G["Prepare the next model"]
    F --> H["Apply in simulation or return advice"]
    G --> I["Next hour"]
    H --> I
    I --> A
```

Planning and learning run in parallel. The planner uses a fixed model for the entire decision. The learner scores the previous prediction using the controls **actually applied**, even if they differ from the recommendation. Updated weights enter the next hour's plan. This makes it possible to replay an operator's decisions without pretending the operator followed the model.

The [input selector](src/maintenance/adaptation.rs) can add or remove neural corrections as conditions change. Its 256 candidates are subsets of eight optional inputs with a shared set of weights. The underlying regressors still use all nine terms. The [scenario configuration](maintenance.yaml) sets the cost of extra inputs and the improvement needed to switch.

## Industry pilots

**Water and wastewater pumping is the closest first pilot** because the simulator already models rotating equipment under changing demand. Start with one pump and its maintenance history. Check whether projected wear rises before documented interventions and how often the same warning would have appeared during healthy operation.

| Potential users | Signals worth collecting | Question for a pilot |
|---|---|---|
| Water utility reliability teams | Pump vibration, bearing temperature, flow, pressure, speed | How much warning precedes a bearing inspection while required flow is maintained? |
| Manufacturing maintenance teams | Conveyor motor current, vibration, line rate, stoppages | Can the model distinguish a heavier production run from a developing fault? |
| Building and district energy operators | Chiller power, supply and return temperatures, ambient conditions | Does rising power reflect weather, higher demand or declining efficiency? |
| Mining and mobile equipment fleets | Hydraulic pressure, oil temperature, engine load, service records | Can a local gateway flag a machine for inspection before it leaves a remote site? |
| Agricultural irrigation operators | Pump pressure, flow, energy use, valve state | Which stations deliver less water per unit of energy under comparable conditions? |

These are proposed evaluations. The dedicated pump stream requires hourly data and **directly observed wear**. Fleet mode accepts intermittent inspection labels. Validate its estimates against withheld observations before interpreting reviews. A useful first experiment is to train [numeric regression](#numeric-regression) on historical measurements, hold out later dates, and compare its errors with a simple baseline. Do not substitute an unrelated sensor for wear.

## Industrial IoT adoption

Industrial Internet of Things (IIoT) devices could supply observations while Chains runs locally on a gateway. The existing boundary is a line of JSON on standard input and a recommendation on standard output. Local fleet scheduling is available now. Protocol adapters, device management and cross-site coordination remain proposed additions.

```mermaid
flowchart TD
    A["Sensors and existing controllers"] --> B["Proposed read-only MQTT or OPC UA adapter"]
    B --> C["Check timestamp, asset ID, units and missing data"]
    C --> L["industry fleet live with interleaved assets"]
    L --> F
    C --> D["One hourly pump stream per asset"]
    D --> E["Existing industry simulate --stream"]
    E --> F["Proposed local event log"]
    F --> G["Operator review"]
    F --> H["Optional fleet reporting after reconnect"]
```

**One machine.** Replay recorded observations first. Align each reading with the previous interval's applied controls. Mark a break after service or missing observations. Keep recommendations separate from equipment commands and compare them with the operator's actual decisions.

**One site.** A gateway can feed multiple assets to `fleet live` and read the queue through `fleet status`. For pump-specific planning, run a separate `simulate --stream` session per pump. A shared queue must keep machines separate so one pump's readings never train another pump's session.

**Multiple sites or mobile assets.** Local inference could continue through network outages while a gateway buffers records. After reconnection, a fleet service could compare similar equipment by duty cycle, model version and maintenance history. Reuse the transport and reporting layer across industries while keeping units, failure definitions and operating constraints specific to each asset type.

> [!IMPORTANT]
> The simulator has no hardware driver, actuator interface or hard real-time scheduler. Its stability flag describes recent forecast accuracy. It cannot certify equipment health or authorize a control change. A field pilot should begin with read-only monitoring and independent operator review.

## Where the kernel could grow

| Proposed extension | Why it matters | How to evaluate it |
|---|---|---|
| Checkpoint rotation | Recover a previous model after bad observations | Replay the same data after rollback and compare errors |
| Sub-hour timestamps and unit metadata | Support different sampling rates, sensor sets and units without mixing machines | Replay delayed, duplicate and missing readings across two assets |
| Calibrated uncertainty intervals for wear | Make uncertainty visible when damage cannot be observed every hour | Measure interval coverage and warning lead time against later inspections |
| Cost and production constraints | Prevent a policy from looking successful simply because it slows the machine | Compare alarm hours and maintenance cost at equal delivered output |
| Scalable input selection | Keep adaptation practical as the number of sensors grows | Compare a shortlist against exhaustive selection on accuracy, input changes and time per tick |

The most useful next milestone is a **read-only replay of one real asset** with dated service records. Track missed events, false alerts per operating month, warning lead time and delivered output alongside forecast error. That would show whether a better prediction changes a maintenance decision.

## Predictive maintenance

Build with Rust 1.88 or newer. Open `pump.html` in a browser to replay both control policies offline. Select a metric, scrub through the hours or jump to the next fault or event. The dashed forecast aligns with the hour it predicts.

```sh
cargo build --release --locked
./target/release/industry simulate --report --config maintenance.yaml > pump.html
./target/release/industry simulate --compare
./target/release/industry simulate 720 42 > adaptive.csv
./target/release/industry simulate 720 42 --fixed > fixed.csv
```

The default experiment runs 720 hours with seed 42. Demand varies with a noisy cycle. Heat, vibration and damage rise during hours 65–99 of every 180 hours. The optional [maintenance.yaml](maintenance.yaml) scenario instead ramps up heat, then overlaps vibration and accelerated wear. Positional hours and seed override YAML. Set `faults: []` for a healthy reference. Faults repeat every `period` hours. Each effect adds to the normalized heat and vibration targets and the hourly wear fraction. A zero ramp applies full strength immediately. The planner receives sensor readings and demand without the fault schedule.

### Compare outcomes

The pump section of [`--compare`](#compare-work-hours-across-industries) reports both policies with the same demand and noise even when service times diverge. Fixed mode holds 85% speed, 45% cooling and 45% oil feed and retains predictive servicing. CSV runs print a JSON summary to stderr. HTML reports support up to 10,000 hours.

| Default run, seed 42 | Adaptive | Fixed |
|---|---:|---:|
| Alarm hours | 0 | 164 |
| Services / failures | 2 / 0 | 3 / 0 |
| Mean speed including downtime | 78.5% | 84.6% |
| Temperature forecast RMSE | 0.623 °C | 0.564 °C |
| Stable hours | 350 | 171 |

Results are scenario dependent. In this run adaptive control reduced alarms at lower mean speed, with more cooling and oil and larger forecast errors. Availability measures the fraction of hours running. Alarm hours include simultaneous service events. Forecast RMSE covers one-hour running transitions in °C, mm/s and wear fraction, in that order.

### Learning and stability

At startup three recursive least squares regressors fit 128 nominal synthetic transitions. Two CPU workers then plan and learn in parallel. Each new measurement scores the previous model using the actual controls applied. Updates to regression weights and the neural correction take effect on the next tick. Without a checkpoint, state stays in memory for one run.

The regressors keep all nine terms. A tanh layer with trainable readouts starts with bias and three sensor terms active. Every `window` observations, the simulator compares all 256 subsets of the eight optional corrections using their errors before training on each target. The score sums mean squared errors in normalized units plus `feature_cost` per optional term. A change must improve the score by more than `switch_margin`. Inactive readouts keep learning. `learning_rate` controls the normalized readout updates and `forgetting` discounts older regression data.

By default, stability requires two consecutive 12-observation windows with unchanged inputs and RMSE at most 1.2 °C, 0.22 mm/s and 0.0008 wear fraction. A missed window, any error over three times its limit, an input change, alarm, service or stream break clears stability. Learning continues. This measures recent prediction quality on synthetic data with directly observed wear. It gives no guarantee of physical stability.

Each CSV row shows current observations, controls for the coming hour, predictions for the next row, active input count and bit mask, stability, last completed window errors when available and injected faults. Bit zero represents bias, followed by the inputs listed below.

The controller evaluates 27 combinations of holding or changing speed, cooling and oil by up to `slew` (default 10 percentage points). Speed stays within 50–100% and cooling and oil within 20–100% while running. Each candidate runs forward for 12 hours at constant load. The score balances 64 °C, 3.84 mm/s and 90% speed targets against wear, high readings, resource use and control changes. Only the first action is applied. Alarms start at 85 °C or 8 mm/s. Current or projected wear at `service_at` (default 90%) triggers one hour offline and a reset. Wear of 100% counts as failure. On service rows the 12-hour wear forecast assumes continued operation while the one-hour CSV forecast reflects the reset. Reset transitions are excluded from learning.

### Pump configuration reference

The [pump profile](maintenance.yaml) overrides a subset of these defaults. Unrecognized keys are rejected. All triples follow temperature, vibration and wear order.

| YAML key | Default | Constraint or role |
|---|---|---|
| `asset`, `growth` | pump, disabled | Nonempty checkpoint identity and optional adaptive layers |
| `hours`, `seed` | 720, 42 | Positive duration and unsigned random seed |
| `period`, `faults` | 180, one fault | Positive repeat period. Default fault starts at 65, lasts 35 hours and adds [0.24, 0.24, 0.00072] |
| `noise` | 1 | Synthetic disturbance multiplier from 0 to 5 |
| `service_at` | 0.9 | Wear threshold from 0.5 to 1 |
| `slew` | 0.1 | Maximum movement per running step from 0.001 to 0.1 |
| `window`, `stable_windows` | 12, 2 | At least two observations per window and one passing window |
| `max_rmse` | [1.2, 0.22, 0.0008] | Three positive finite bounds in output units |
| `feature_cost`, `switch_margin` | 0.000002, 0.00005 | Selection penalty and improvement margin, each from 0 to 1 |
| `learning_rate`, `forgetting` | 0.35, 0.995 | Readout rate from 0.001 to 1 and regression forgetting factor from 0.95 to 1 |

Each fault needs a zero-based `start`, a positive `duration` ending within its period and an `effect` triple. The first two magnitudes range from 0 to 1 and the last from 0 to 0.2. Optional `ramp` ranges from zero through the duration. Overlapping effects add. `--stream` takes no positional hours or seed. `--compare` and `--report` reject `--state`.

**Reading a run.** CSV includes `hour`, `load`, `speed`, `cooling`, `oil`, `temp_c`, `vibration_mm_s`, `wear`, three `pred_*` fields, `wear_12h`, `event`, `stable`, `active_units`, `active_mask`, three `window_*_rmse` fields and the three injected `fault_*` values. Summary fields include service and failure totals, alarm hours, peaks, resource means, availability, forecast errors, stable hours, first stable hour, stability losses, feature switches, mean active units and optional growth data.

Stream replies give `alarm`, `service`, `controls` in speed, cooling, oil order, `if_running_next` in °C, mm/s and wear, `wear_12h`, `neural_features`, `active_units` as names, `stable`, `window_rmse` and optional `growth`. Feed the actual preceding controls even when they differ from the last recommendation.

### Stream observations locally

```sh
printf '%s\n' '[43,1.6,0.04,1,0,0,0]' '[49,2,0.05,1,0.8,0.4,0.6]' | ./target/release/industry simulate --stream
```

Send one JSON array per line in hourly order. Use temperature (25–145 °C), vibration (0–16 mm/s), wear fraction (0–1), current load (0–2), then speed, cooling and oil fractions actually applied over the preceding interval. Three zero controls mark startup or a break in observations such as maintenance. Invalid input stops the stream. Each line immediately returns a JSON recommendation with active input names, stability and the last available window RMSE. Pass --config maintenance.yaml to customize learning and stability thresholds. Controls are null when service is recommended. Forecasts assume continued operation. The neural feature mask follows bias, normalized temperature, normalized vibration, wear, speed² × load, cooling, oil, power × oil and temperature excess above 73 °C, where power is speed² × load.

This command requires no network and has no hardware interface. It assumes hourly dynamics and provides no hard real-time scheduling. Use it for simulation and replay only.

## Numeric regression

Industry is a Rust command-line kernel for scalar regression. Each call to `create` trains a new sequence of small neural networks and saves it to one JSON file. Each call to `run` loads every saved chain from the configured directory and returns the arithmetic mean of their predictions.

### Try it

With Rust and Cargo installed (tested on Rust 1.88), run these commands from the repository root.

```sh
cargo build --release --locked
./target/release/industry create
./target/release/industry create
./target/release/industry run --trace
```

The supplied configuration has six parameters. Two calls to create produce two independent chains with five networks each. The synthetic CSV uses the mean of the six inputs plus 0.1 times the square of the last input. For the example inputs the formula gives 0.65833. Predictions vary with initialization.

### Configure an industry

Copy industry.yaml and pass the copy as the first argument after the trigger, for example `industry run my.yaml --trace`. Paths resolve relative to that YAML file.

```yaml
parameters: [a, b, c, d, e, f]
epochs: 600
learning_rate: 0.01
hidden: 8
csv: example.csv
target: score
models: models
inputs: {a: 0.8, b: 0.6, c: 0.9, d: 0.7, e: 0.3, f: 0.5}
# seed: 42
```

- Set parameters to an ordered list of at least two unique names. CSV column order and input map order do not matter. Supply a header and at least two finite numeric rows with all parameters and a distinct target column. Extra CSV columns are ignored.
- Set epochs to the number of full training passes and hidden to the number of tanh units per stage (1–4096). A fixed seed repeats initialization. Omit it for a fresh random seed each time.
- Edit inputs for each prediction. Run needs no CSV. It uses each file's saved weights and normalization, so changes to training settings apply to future creations only.
- Use a new models directory when changing input order, names, target or units. Run reads every chain-*.json in filename order and fails on unreadable data or a mismatched schema. Move a file out to retire that chain. Only the default models directory is ignored by Git.

`create` reports the new file, number of networks, initialization seed, epochs, best epoch and training RMSE. Use positive epochs and a positive finite learning rate. `run` reports the target, mean prediction, total networks and each chain's filename and prediction. The optional trace adds intermediate states per chain. Keep the exact input keys in the YAML. Training loads the CSV into memory. Fleet admission limits do not apply to numeric training, pump experiments or scalar ensembles.

### How values flow

For inputs a, b, c, d the kernel computes s1 = net1(a, b), s2 = net2(s1, c), then s3 = net3(s2, d). Each stage has its own weights and combines a linear path with a single hidden layer. The linear paths start as a running mean. Training normalizes columns and propagates the final squared error through every stage using full-batch Adam. No intermediate labels are required.

The saved checkpoint has the lowest training error observed, including the initial state at epoch zero. Train RMSE is in target units. Evaluate on held-out data before relying on a trained ensemble. Trace states are internal scalars before final conversion to target units. One scalar between stages limits how much earlier information can survive. Long chains can lose early signals even when every stage runs.

## Save and restore from the CLI

After training one or more numeric chains, save the whole ensemble in one portable JSON Lines file. Copy the snapshot and a compatible YAML configuration to the destination machine. The training CSV is optional for prediction.

```sh
./target/release/industry save numeric.chains industry.yaml

# On the destination machine
./target/release/industry restore numeric.chains industry.yaml
./target/release/industry run industry.yaml --trace
```

The YAML argument defaults to `industry.yaml`. Snapshot paths resolve from the working directory. The models directory resolves from the YAML file. Keep the snapshot private because it contains the trained weights and normalization data.

Save refuses to overwrite an existing file. Restore validates the parameter order, target and snapshot members before installing the ensemble. Identical files can stay in place. If the directory has conflicting or extra chains, choose a fresh `models` directory in the YAML. Running `create` again trains a new ensemble member from scratch.

## Troubleshooting and recovery

| Symptom | What to check |
|---|---|
| An asset has no type match | Inspect `classification.evidence` and `skipped`. Supply a known control explicitly or use consistent dotted prefixes. Opaque keys can still train the model |
| `Hour must increase per asset` | Check `fleet inventory`. Combine readings for the same hour and resume after the last accepted hour. Fleet mode does not backdate labels |
| No neurons yet | Check `trained`, sample count, window size, signal variation, growth thresholds and available memory. A bias alone may explain the labels |
| No tasks or unexpected deadlines | Use `fleet status`. Only supplied jobs are installed live. Calendar time does not advance an asset. Check last hour, first deadline, completions and latched alarms |
| Skipped readings or rejected additions | Review the fleet budget, asset and input ceilings and available memory. Retry deferred readings on a later event. To change limits, start a new state path and replay retained source data |
| Missing models or schema mismatch | Confirm the YAML directory, ordered parameter list, target and saved chain files. Run `create` or restore a compatible snapshot |
| Checkpoint mismatch or corruption | Keep the original file untouched. Recover with the original mode and profile or a trusted backup. Model snapshots restore numeric ensembles only |
| Stream stops | Read stderr. Check the parent directory, free disk space and write permissions. Scalar and pump modes stop on invalid input. Fleet mode reports individual input errors and continues |
| Save latency dominates | Measure write and response times with realistic input bursts. Partition independent fleets into separate files and processes. Never point concurrent writers at one file |

Back up the profile, executable version, retained telemetry, service records and latest checkpoint together. Store them privately. The files are ordinary local data. Limit filesystem access and use trusted input sources. The program does not supply a network service, authentication, encryption, a historian or a background scheduler.

### Evaluate a new deployment

1. Use a separate asset ID per machine and define what wear 0 and 1 mean. Keep units consistent. Reserve later observations for evaluation.
2. Replay records chronologically into a fresh state path. Compare the pre-update estimate with each measured label and with a simple baseline such as the previous measurement.
3. Count missed and false review alerts, time from first alert to inspection, overdue hours and missing limit inputs. Compare similar operating loads and service policies.
4. Repeat with gaps, additional sensors, low memory and restarts. Check the resulting inventory and saved task queue. For a simulated benchmark, score only hidden-label rows against `true_wear`.
5. Review suggested controls and tasks with the equipment owner before adopting a maintenance plan. Synthetic coefficients, catalog inspection hints and model confidence proxies are experimental.

## Verify

Run `node tests/workforce.cjs` to check the interactive workforce calculations with Node.js. The report itself needs only a browser.

The test suite exercises catalog coverage, industry totals, downtime accounting, discovery and confirmation, dynamic parameter windows, checkpoint equivalence across restarts, overlapping inference and save failure, service scheduling, memory pressure, pump forecasts, numeric training and snapshot validation.


```sh
cargo fmt --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --locked
cargo test --locked --example lab --example fleet_load
python3 tests/research.py
node tests/workforce.cjs
```
