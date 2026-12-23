# Chains

**A Rust prediction kernel for numeric data, text completion and adaptive maintenance experiments.**

Chains builds one executable, `industry`. You can train a sequence of small neural networks on a CSV, suggest words from a partial prefix, or watch a simulated pump learn from the difference between its forecasts and the next sensor readings.

The pump experiment asks a practical question. **Can a machine spend fewer hours in alarm without giving up too much output or using too much cooling and oil?** Replay the same disturbances under two policies, inspect what the model knew at each hour, and judge the trade-off yourself.

[Run the simulator](#predictive-maintenance) · [Explore the architecture](#kernel-architecture) · [Find an industry use case](#industry-pilots) · [Plan an IoT pilot](#industrial-iot-adoption) · [See the roadmap](#where-the-kernel-could-grow)

## What the kernel can do today

| Your starting point | Command | What you get |
|---|---|---|
| Ordered measurements and a known numeric target | [`create` and `run --trace`](#numeric-regression) | A scalar prediction averaged across saved chains, with intermediate values for debugging |
| A text corpus or Google Books n-grams | [`words` and `assist`](#context-aware-predictions-and-the-desktop-app) | Ranked completions that can use a character GRU, sentence context and feedback |
| A pump scenario in YAML | [`simulate --compare` or `--report`](#predictive-maintenance) | A paired experiment with alarm hours, servicing, speed, resource use and forecast errors |
| A sequence of hourly pump observations | [`simulate --stream`](#stream-observations-locally) | One JSON recommendation per observation, including predicted wear, active inputs and stability |

### Try a paired experiment

From the repository root with Rust 1.88 or newer, run the same 720 simulated hours under adaptive and fixed controls.

```sh
cargo run --release --locked -- simulate 720 42 --compare
```

Read `alarms` alongside `mean_speed`, `mean_cooling` and `mean_oil`. A lower alarm count may come with slower operation or higher resource use. [Generate the offline replay](#predictive-maintenance) to see when those trade-offs occur.

## Kernel architecture

[The CLI](src/main.rs) dispatches to three separate prediction paths. They share a Rust executable and configuration conventions. Each path has its own model, training cycle and state.

```mermaid
flowchart TD
    CLI["industry CLI"] --> N["Numeric regression"]
    CLI --> W["Word completion"]
    CLI --> P["Pump simulation"]
    N --> C["Two inputs to one scalar per stage"]
    C --> E["Average saved chains"]
    W --> G["Vocabulary and neural predictors"]
    G --> R["Ranked suggestions"]
    P --> S["Hourly observations"]
    S --> F["Forecast and adapt"]
    F --> D["Simulated action or JSON advice"]
```

- **Numeric chains** combine two inputs, then pass the result and the next parameter to another network. This keeps each [stage](src/net.rs) small. Input order matters because each stage passes only one number forward.
- **Word completion** uses a [separate prediction engine](src/words/assist.rs) to combine several sources of evidence. The [GRU](src/words/gru.rs) carries context as a prefix grows. The word assistant also exposes a [Rust API](examples/predict.rs).
- **Predictive maintenance** starts with a [nominal pump model](src/maintenance.rs) and learns corrections while the simulation runs. It can change which inputs contribute to those corrections without rebuilding the executable or retraining a saved numeric chain.

[Save and restore](#save-and-restore-from-the-cli) covers numeric and word models. A pump session currently lives in memory and starts fresh on each launch. The pump uses two CPU workers. Optional CUDA acceleration applies to GRU word training only.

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

## Context-aware predictions and the desktop app

Build with Rust 1.88 or newer. This demo uses the included small English and French text sample and synthetic context records. Run commands from the repository root.

```sh
cargo build --locked --release
./target/release/industry words create words-gru.yaml
./target/release/industry assist words-gru.yaml context examples/context
./target/release/industry assist words-gru.yaml predict "open the ter"
./target/release/industry assist words-gru.yaml bench examples/evaluation.txt
python3 desktop.py words-gru.yaml
```

The desktop writing pad requires Python 3 with Tk. It sends the current line up to the cursor to the local Rust process through a private pipe. Tab accepts the first suggestion. Buttons replace the current token and insert a space. Copy text before closing. The editor does not hook other applications. Learning from accepted selections starts off. Reject, teach and correct always submit explicit feedback.

For Google Books, use `books-gru.yaml` throughout and put English v3 unigrams under `ngrams/`. Training accepts partial sets. Verify the progress log shows 24 files for the full English collection. Context is optional and requires separate bigram and trigram records.

```sh
./target/release/industry words create books-gru.yaml
./target/release/industry assist books-gru.yaml context context-shards 100 250000
./target/release/industry assist books-gru.yaml predict "install the app"
./target/release/industry words save english.chains books-gru.yaml
python3 desktop.py books-gru.yaml
```

### How the assistant ranks suggestions

The original `words run` and `words predict` commands use the base ensemble. The `assist` commands and desktop app use the combined ranker. The assistant combines neural rank, dictionary frequency, sentence context, personal preferences, keyboard edits and a specialist. It looks up vocabulary prefixes in a compact finite-state map. The GRU caches the last prefix state and recomputes after a divergent edit. Novel generation is a fallback when other sources have no candidates. Spelling candidates cover QWERTY neighbors, adjacent transpositions and doubled keys. This is a limited edit model. A trailing space requests a next word from context.

The context builder reads a directory of `2-*.gz`, `3-*.gz` or matching .tsv files. Use English Google Books v3 records with a space-separated phrase then tab-separated year,match,volume triples. It skips tagged tokens, uses the configured year range and filters per-row counts before merging. Optional arguments set the minimum row count and approximate maximum number of phrases. It periodically prunes the lowest counts, so ranking can depend on shard order. Building replaces context.json in the model directory. The included tiny fixtures illustrate the format.

### Learning and rollback

```sh
./target/release/industry assist words-gru.yaml feedback manual "my proj" project
./target/release/industry assist words-gru.yaml feedback accept "my proj" project
./target/release/industry assist words-gru.yaml feedback reject "my proj" projection
./target/release/industry assist words-gru.yaml feedback correct "my proj" projector
./target/release/industry assist words-gru.yaml status
./target/release/industry assist words-gru.yaml rollback
```

Explicit labels adjust personal word scores and train a softmax gate using prefix length, available history, capitalization and underscores. An accepted first choice receives +1, another accepted choice +0.8, manual input +0.3 and rejection −0.5. Correction rewards the supplied word and penalizes a different first choice. Rejection alone provides no correct label for specialist evaluation.

After eight labeled misses for the same initial characters, the engine fits a small classifier on fixed nonlinear features of the last two words and prefix. It scores that frozen candidate alongside the base ranker on the next six labeled events before updating feedback. A positive net gain in first-choice hits activates it. Every six further labels it must still beat the base or it is retired. These thresholds are starting heuristics. Later feedback is a small online comparison, not a statistically independent test set.

Use one feedback writer at a time. Close the desktop app before CLI edits and reopen after changing models or context. Each feedback update saves the previous profile for one-step rollback. Profile files can contain words and fragments of preceding text. Keep the directory private. Base snapshots exclude profile.json, rollback.json, context.json and training checkpoints. Copy these separately only if you want them on the destination.

### Training, CPU threads and CUDA

Google Books gzip decoding runs across shards with Rayon. The default native trainer parallelizes mini-batches with deterministic reductions for a fixed thread count. CPU thread count 0 uses Rayon's default. The optional Candle backend batches masked variable-length sequences on CPU or CUDA, using FP32 for the tensor pass and host-side Adam. Mixed precision uses FP16 projection products on CUDA. The model file format stays the same. Device selection affects GRU training only.

```sh
cargo build --release --locked --features tensor
# Linux with an NVIDIA driver and CUDA Toolkit 12.9
bash scripts/build-cuda.sh
```

The Linux helper selects /usr/local/cuda-12.9 for this build, even if another nvcc comes first in your shell. For another installation location use `CHAINS_CUDA_ROOT=/path/to/cuda-12.9 bash scripts/build-cuda.sh`. The locked cudarc 0.16.6 rejects CUDA 13.5.

If nvcc reports an incompatible exception specification for sinpi or cospi with newer glibc headers, the helper copies the toolkit headers to a private temporary directory. It adds noexcept to the four conflicting declarations in the copy, repeats the compiler check and passes the temporary include path to Candle via NVCC_PREPEND_FLAGS. The helper removes the copy on exit. It leaves the system and Cargo registry unchanged. Other compiler errors stop the build and print the probe output.

Use the helper for subsequent CUDA builds as well. On a compatible system the underlying command is `cargo build --release --locked --features cuda`. For a machine with multiple toolkits, select the matching runtime when launching training with `LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/release/industry words create books-gru.yaml`.

Set the following in a copy of books-gru.yaml, replacing its existing compute section.

```yaml
compute:
  backend: auto
  device_index: 0
  cpu_threads: 4
  fallback_cpu: true
  mixed_precision: false
  checkpoint: english.ckpt
  resume: false
  validation: examples/validation.txt
  patience: 2
```

The backends are auto, cpu, tensor and cuda. Auto tries CUDA only in a CUDA build. For a strict hardware run, select cuda and disable fallback. Device initialization and kernel preflight failures can fall back to native CPU. Errors after training starts stop the run. For CPU tensor tests, use the tensor build and backend. Use RAYON_NUM_THREADS to control Candle's global CPU pool. The CUDA path needs testing on your own hardware. Reduce batch size for limited device memory.

#### Check the GPU before importing a corpus

```sh
nvidia-smi --query-gpu=name,driver_version --format=csv
./target/release/industry words check books-gru.yaml
```

For a strict check set `backend: cuda` and `fallback_cpu: false` inside the existing compute block. Look for `"backend":"cuda"`. A CPU result means the CPU was selected. The check uses a synthetic GRU batch with the selected tensor backend and reads gradients back to the host. It does not open the corpus or write models. Native CPU selection only checks configuration. Create also performs this check before opening the corpus and reuses the selected device. A successful small probe cannot guarantee sufficient memory for your full batch.

If you see `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, check the **loaded NVIDIA driver**. A CUDA device may open successfully before the driver attempts to compile embedded PTX. For the CUDA 12.9 Update 1 build, use a Linux driver at least 575.57.08 or a newer compatible branch. Alternatively, rebuild with a toolkit supported by the loaded driver. Merely changing PATH cannot change the PTX embedded in an existing binary. See [NVIDIA release notes](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html) and [PTX compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

A configured checkpoint is replaced after each completed epoch. Use a distinct .ckpt path per job. Set resume to true and increase epochs to the desired total to continue. Keep the same source data, validation, seed, shape, batch size, learning rate and frequency settings. Input is reread for verification. The checkpoint includes weights, Adam moments, bias correction, best validation state and training vocabulary. Shuffling derives from seed and epoch. A resumed create adds a new ensemble member when it finishes. Move an earlier completed member out first if only the resumed version should be used.

With validation enabled, model export uses the best validation epoch. The validation metric is mean next-character loss over encodable words within the configured limit. Patience counts consecutive non-improving epochs. Use a separate representative text file for validation and a third source for benchmarking.

### Benchmark and SDK

Each evaluation line ends with the target word, without trailing punctuation. The harness evaluates words of at least four characters, simulating every nonempty proper prefix. It measures top-1 and top-5 at three characters, estimated key savings with one Tab for the first correct top suggestion, and warm prediction latency percentiles. Use at least five suggestions for top-5. Timings exclude loading. The provided evaluation is a smoke test with vocabulary and context overlap. Use unseen sentences for real accuracy estimates and keep the model and profile fixed.

The Rust library exposes `industry::words::assist::Engine` with open, predict, feedback and status. See [the Rust example](examples/predict.rs). Use `cargo run --release --example predict` after training. For other languages, `industry assist words-gru.yaml serve` accepts one JSON object per line and returns one JSON response per line. Send `{"line":"open the ter"}` or `{"line":"open the ter","event":"accept","word":"terminal"}`. Close stdin to exit.

```sh
cargo test --release --locked
cargo test --release --locked --features tensor
python3 tests/desktop_smoke.py
```

## Adaptive word completion with a GRU

Build with Rust 1.88 or newer. The GRU uses the previous hidden state and the current character to produce the next state. Every step shares the same weights. A three-character word takes four predictions including the end marker. A ten-character word takes eleven. State resets between words.

```sh
cargo build --release --locked
./target/release/industry words create words-gru.yaml
./target/release/industry words predict hel words-gru.yaml
./target/release/industry words run words-gru.yaml
```

For Google Books, put the English 2020 shards in ngrams/ and use the Books profile for every command.

```sh
./target/release/industry words create books-gru.yaml
./target/release/industry words save english-gru.chains books-gru.yaml
./target/release/industry words predict comp books-gru.yaml
./target/release/industry words run books-gru.yaml
```

On another machine, copy the snapshot and YAML, then run `./target/release/industry words restore english-gru.chains books-gru.yaml` before prediction. No corpus is needed for restore. GRU models use format version 2 and their own directories. Existing version 1 models still run with words.yaml or books.yaml. To switch architectures train a fresh model. Keep the model types in separate directories.

### Adjust the GRU

- Adding the `gru` block selects recurrent training. The existing `hidden` key controls state size, and `embedding_size` controls the learned character vector size. These profiles use 32 and 16 to keep CPU training manageable. The default build runs on CPU.
- Each epoch shuffles distinct words and updates weights with Adam and gradient clipping after each `batch_size` group. Backpropagation covers the entire word and its end marker. Each word contributes according to its count, raised to the configured power for Google Books. The reported loss is weighted training cross-entropy per predicted token, not held-out accuracy.
- `max_word_length` counts Unicode scalar values. Longer words are excluded from training and generation. The native path uses actual lengths and the tensor path masks padding. Google Books still uses English ASCII filtering.
- Prediction averages next-character probabilities across compatible models that recognize all characters in the current prefix. The full prefix is processed again after edits. A prefix containing an unseen character has no completions. The model has no sentence context.
- `beam_width` limits how many continuations survive each step. Larger beams search more alternatives and cost more per keystroke. `suggestions` limits returned results. With `length_normalization` enabled, the log probability of the suffix including its end marker is divided by its token count raised to 0.65.
- Dictionary completions come first. With `allow_unknown_words: true`, a second search fills remaining slots with generated spellings, which can include nonsense. Set it to false for dictionary-only completion.

## Two-character word completion (original profiles)

Build with Rust 1.88 or newer, then train on the included English and French sample vocabulary and start typing in the terminal.

```sh
cargo build --release --locked
./target/release/industry words create
./target/release/industry words run
```

Try typing `hel` or `écr`. Tab accepts the first suggestion and adds a space. Backspace removes a character, Enter clears the line, and Esc or Ctrl+C exits. For a single query, use `./target/release/industry words predict "my keyb"`. It returns JSON for the last prefix. A shell may retain command arguments in its history.

Only the active terminal receives input. Live typing stays in memory and does not train the model or produce a keystroke log. The model uses characters after keyboard layout and modifier processing. Letters and digits count as word characters. Add punctuation like `+` to `extra` in words.yaml for terms such as C++. Other punctuation and spaces end the prefix. Modifier and function keys are not vocabulary.

### Train on your own writing

1. Put your plain UTF-8 training text in private-words.txt. Repeat common words to give them more weight.
2. Copy words.yaml to personal.yaml. Set `corpus: private-words.txt` and `models: word-models/personal`. Adjust epochs, hidden size, learning rate and suggestion count as needed.
3. Run `./target/release/industry words create personal.yaml` and then `./target/release/industry words run personal.yaml`.

Every create saves a new model. Run combines all words-*.json files in that directory. Use a separate directory if you change token rules. Models contain vocabulary and counts in plain text. The default word-models directory and private*.txt in the repository root are ignored by Git. Keep sensitive material out of training.

### From two keys to a word

In `chain`, the previous and current characters `ch` help predict `a`, then `ha` helps predict `i`, and `ai` helps predict `n`. A boundary marker fills missing positions at the beginning and marks the end. Each pair selects a trainable vector, followed by tanh and a softmax over the next character. This classification model is separate from the numeric regression kernel.

At startup, the program scores each vocabulary word by the geometric mean of its frequency and the product of its neural transition probabilities, including the end marker. It normalizes scores per model and combines them with equal weight. While typing it filters these cached scores by the entire current prefix, ignoring case. Only words seen during training can appear. An unknown prefix gives an empty list. Previous words in the sentence are not used.

## Train with Google Books English 1-grams (original profile)

Place the downloaded [2020 English unigrams](https://storage.googleapis.com/books/ngrams/books/20200217/eng/eng-1-ngrams_exports.html) under `ngrams/` beside `books.yaml`. For the complete dataset use shards 00000 through 00023. A subset is allowed. The program prints each file it reads, so check that it sees all 24 before relying on full coverage.

```sh
cargo build --release --locked
./target/release/industry words create books.yaml
./target/release/industry words predict hel books.yaml
./target/release/industry words run books.yaml
```

- The `corpus` path accepts a directory of `1-*.gz` files or one individual gzip or uncompressed v3 file. Use a dedicated directory without duplicate downloads. Yearly fields follow the word, separated by tabs. Each field contains year, match count and volume count separated by commas.
- The English profile keeps ASCII letters with internal apostrophes or hyphens, up to 48 bytes. It skips numbers, tagged copies such as `book_NOUN`, and accented words. Use the standard text profile for multilingual data.
- By default, training adds match counts from 1980 through 2019 inclusive, combines case variants across shards, removes totals below 100 and selects up to 100,000 words. Adjust `from_year`, `to_year`, `min_count` and `max_words` in books.yaml. Numeric metadata never enters the vocabulary.
- Input streams through 64 temporary disk partitions. Allow space for filtered word/count pairs in your system temporary directory. On Linux, set `TMPDIR` to a large writable disk if needed. Peak ingestion memory depends on the largest partition and vocabulary limit. Inference holds the selected vocabulary in memory.
- For each two-character context, the trainer sums count raised to `power` for each observed next character, then normalizes the distribution. Each epoch performs one cross-entropy update per context in shuffled order. The default 0.75 softens very high counts. Set it to 1 for raw counts. The original plain text profile also uses grouped updates with power 1. Ranking keeps original word counts. Training cost per epoch depends on distinct contexts and alphabet size rather than total occurrences.

## Save and restore from the CLI

Create already persists a new model. Save packs every compatible model of the selected type in the configured directory into one portable snapshot. Run save after training finishes. Copy the snapshot and YAML together to your destination.

```sh
./target/release/industry words save english.chains books.yaml
# On the destination machine, after building
./target/release/industry words restore english.chains books.yaml
./target/release/industry words predict hel books.yaml
```

For plain text use `words save vocabulary.chains` and `words restore vocabulary.chains` with the default words.yaml. For numeric regression use `save numeric.chains` and `restore numeric.chains` with the default industry.yaml. A custom YAML path can follow the snapshot filename in every command.

Snapshot paths are relative to the working directory. Model and corpus paths are relative to the YAML. Restore checks word token rules or numeric parameter order and target. It validates the entire snapshot before installing files. Existing identical files are accepted. If there are conflicting or extra models, change the YAML models path to a fresh directory. Save refuses to overwrite a snapshot.

Snapshots contain the original trained weights and vocabulary or normalization data in readable JSON Lines. Keep them private. Inference requires no corpus or CSV. Restore recovers completed models for prediction. A subsequent create trains a new ensemble member from scratch.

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

## Verify

```sh
cargo fmt --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --locked --release
```
