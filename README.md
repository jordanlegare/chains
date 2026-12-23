# Chains

**A Rust prediction kernel for numeric regression and adaptive maintenance experiments.**

Chains builds one executable, `industry`. You can train a sequence of small neural networks on a CSV or watch a simulated pump learn from the difference between its forecasts and the next sensor readings.

The pump experiment asks a practical question. **Can a machine spend fewer hours in alarm without giving up too much output or using too much cooling and oil?** Replay the same disturbances under two policies, inspect what the model knew at each hour, and judge the trade-off yourself.

[Run the simulator](#predictive-maintenance) · [Explore the architecture](#kernel-architecture) · [Find an industry use case](#industry-pilots) · [Plan an IoT pilot](#industrial-iot-adoption) · [See the roadmap](#where-the-kernel-could-grow)

## What the kernel can do today

| Your starting point | Command | What you get |
|---|---|---|
| Ordered measurements and a known numeric target | [`create` and `run --trace`](#numeric-regression) | A scalar prediction averaged across saved chains, with intermediate values for debugging |
| A pump scenario in YAML | [`simulate --compare` or `--report`](#predictive-maintenance) | A paired experiment with alarm hours, servicing, speed, resource use and forecast errors |
| A sequence of hourly pump observations | [`simulate --stream`](#stream-observations-locally) | One JSON recommendation per observation, including predicted wear, active inputs and stability |

### Try a paired experiment

From the repository root with Rust 1.88 or newer, run the same 720 simulated hours under adaptive and fixed controls.

```sh
cargo run --release --locked -- simulate 720 42 --compare
```

Read `alarms` alongside `mean_speed`, `mean_cooling` and `mean_oil`. A lower alarm count may come with slower operation or higher resource use. [Generate the offline replay](#predictive-maintenance) to see when those trade-offs occur.

## Kernel architecture

[The CLI](src/main.rs) dispatches to two prediction paths. They share a Rust executable and configuration conventions. Each path has its own model, training cycle and state.

```mermaid
flowchart TD
    CLI["industry CLI"] --> N["Numeric regression"]
    CLI --> P["Pump simulation"]
    N --> C["Two inputs to one scalar per stage"]
    C --> E["Average saved chains"]
    P --> S["Hourly observations"]
    S --> F["Forecast and adapt"]
    F --> D["Simulated action or JSON advice"]
```

- **Numeric chains** combine two inputs, then pass the result and the next parameter to another network. This keeps each [stage](src/net.rs) small. Input order matters because each stage passes only one number forward.
- **Predictive maintenance** starts with a [nominal pump model](src/maintenance.rs) and learns corrections while the simulation runs. It can change which inputs contribute to those corrections without rebuilding the executable or retraining a saved numeric chain.

[Save and restore](#save-and-restore-from-the-cli) preserves the numeric ensemble. The pump learns in memory and starts fresh on each launch. Both paths run on the CPU. The pump uses two workers to plan and learn in parallel.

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

These are proposed evaluations. The current simulator assumes hourly data and **directly observed wear**. If a site only records wear during inspections, it needs a validated estimate or a different prediction target. A useful first experiment is to train [numeric regression](#numeric-regression) on historical measurements, hold out later dates, and compare its errors with a simple baseline. Do not substitute an unrelated sensor for wear.

## Industrial IoT adoption

Industrial Internet of Things (IIoT) devices could supply observations while Chains runs locally on a gateway. The existing boundary is a line of JSON on standard input and a recommendation on standard output. Protocol adapters, device management and fleet coordination are proposed additions.

```mermaid
flowchart TD
    A["Sensors and existing controllers"] --> B["Proposed read-only MQTT or OPC UA adapter"]
    B --> C["Check timestamp, asset ID, units and missing data"]
    C --> D["One hourly stream per asset"]
    D --> E["Existing industry simulate --stream"]
    E --> F["Proposed local event log"]
    F --> G["Operator review"]
    F --> H["Optional fleet reporting after reconnect"]
```

**One machine.** Replay recorded observations first. Align each reading with the previous interval's applied controls. Mark a break after service or missing observations. Keep recommendations separate from equipment commands and compare them with the operator's actual decisions.

**One site.** A gateway could run an independent session for each asset, store forecasts alongside inspection outcomes and show technicians which forecasts became unreliable. A shared queue must keep machines separate so one pump's readings never train another pump's session.

**Multiple sites or mobile assets.** Local inference could continue through network outages while a gateway buffers records. After reconnection, a fleet service could compare similar equipment by duty cycle, model version and maintenance history. Reuse the transport and reporting layer across industries while keeping units, failure definitions and operating constraints specific to each asset type.

> [!IMPORTANT]
> The simulator has no hardware driver, actuator interface or hard real-time scheduler. Its stability flag describes recent forecast accuracy. It cannot certify equipment health or authorize a control change. A field pilot should begin with read-only monitoring and independent operator review.

## Where the kernel could grow

| Proposed extension | Why it matters | How to evaluate it |
|---|---|---|
| Versioned pump checkpoints | Preserve learned behavior across gateway restarts | Compare a resumed run with an uninterrupted replay, including forecasts and input selection |
| Timestamped telemetry and asset profiles | Support different sampling rates, sensor sets and units without mixing machines | Replay delayed, duplicate and missing readings across two assets |
| Wear estimation and forecast intervals | Make uncertainty visible when damage cannot be observed every hour | Measure interval coverage and warning lead time against later inspections |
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

`--compare` prints JSON for both policies with the same demand and noise even when service times diverge. Fixed mode holds 85% speed, 45% cooling and 45% oil feed and retains predictive servicing. CSV runs print a JSON summary to stderr. HTML reports support up to 10,000 hours.

| Default run, seed 42 | Adaptive | Fixed |
|---|---:|---:|
| Alarm hours | 0 | 164 |
| Services / failures | 2 / 0 | 3 / 0 |
| Mean speed including downtime | 78.5% | 84.6% |
| Temperature forecast RMSE | 0.623 °C | 0.564 °C |
| Stable hours | 350 | 171 |

Results are scenario dependent. In this run adaptive control reduced alarms at lower mean speed, with more cooling and oil and larger forecast errors. Availability measures the fraction of hours running. Alarm hours include simultaneous service events. Forecast RMSE covers one-hour running transitions in °C, mm/s and wear fraction, in that order.

### Learning and stability

At startup three recursive least squares regressors fit 128 nominal synthetic transitions. Two CPU workers then plan and learn in parallel. Each new measurement scores the previous model using the actual controls applied. Updates to regression weights and the neural correction take effect on the next tick. State stays in memory for one run.

The regressors keep all nine terms. A tanh layer with trainable readouts starts with bias and three sensor terms active. Every `window` observations, the simulator compares all 256 subsets of the eight optional corrections using their errors before training on each target. The score sums mean squared errors in normalized units plus `feature_cost` per optional term. A change must improve the score by more than `switch_margin`. Inactive readouts keep learning. `learning_rate` controls the normalized readout updates and `forgetting` discounts older regression data.

By default, stability requires two consecutive 12-observation windows with unchanged inputs and RMSE at most 1.2 °C, 0.22 mm/s and 0.0008 wear fraction. A missed window, any error over three times its limit, an input change, alarm, service or stream break clears stability. Learning continues. This measures recent prediction quality on synthetic data with directly observed wear. It gives no guarantee of physical stability.

Each CSV row shows current observations, controls for the coming hour, predictions for the next row, active input count and bit mask, stability, last completed window errors when available and injected faults. Bit zero represents bias, followed by the inputs listed below.

The controller evaluates 27 combinations of holding or changing speed, cooling and oil by up to `slew` (default 10 percentage points). Speed stays within 50–100% and cooling and oil within 20–100% while running. Each candidate runs forward for 12 hours at constant load. The score balances 64 °C, 3.84 mm/s and 90% speed targets against wear, high readings, resource use and control changes. Only the first action is applied. Alarms start at 85 °C or 8 mm/s. Current or projected wear at `service_at` (default 90%) triggers one hour offline and a reset. Wear of 100% counts as failure. On service rows the 12-hour wear forecast assumes continued operation while the one-hour CSV forecast reflects the reset. Reset transitions are excluded from learning.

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

## Verify

```sh
cargo fmt --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --locked --release
```
