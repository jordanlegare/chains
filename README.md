# Chains

Industry is a Rust command-line kernel for scalar regression. Each call to `create` trains a new sequence of small neural networks and saves it to one JSON file. Each call to `run` loads every saved chain from the configured directory and returns the arithmetic mean of their predictions.

## Try it

With Rust and Cargo installed (tested on Rust 1.88), run these commands from the repository root.

```sh
cargo build --release --locked
./target/release/industry create
./target/release/industry create
./target/release/industry run --trace
```

The supplied configuration has six parameters. Two calls to create produce two independent chains with five networks each. The synthetic CSV uses the mean of the six inputs plus 0.1 times the square of the last input. For the example inputs the formula gives 0.65833. Predictions vary with initialization.

## Configure an industry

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

## How values flow

For inputs a, b, c, d the kernel computes s1 = net1(a, b), s2 = net2(s1, c), then s3 = net3(s2, d). Each stage has its own weights and combines a linear path with a single hidden layer. The linear paths start as a running mean. Training normalizes columns and propagates the final squared error through every stage using full-batch Adam. No intermediate labels are required.

The saved checkpoint has the lowest training error observed, including the initial state at epoch zero. Train RMSE is in target units. Evaluate on held-out data before relying on a trained ensemble. Trace states are internal scalars before final conversion to target units. One scalar between stages limits how much earlier information can survive. Long chains can lose early signals even when every stage runs.

## Verify

```sh
cargo fmt --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --locked --release
```
