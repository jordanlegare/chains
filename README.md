# Chains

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

- Adding the `gru` block selects recurrent training. The existing `hidden` key controls state size, and `embedding_size` controls the learned character vector size. These profiles use 32 and 16 to keep CPU training manageable. Training runs on CPU without CUDA.
- Each epoch shuffles distinct words and updates weights with Adam and gradient clipping after each `batch_size` group. Backpropagation covers the entire word and its end marker. Each word contributes according to its count, raised to the configured power for Google Books. The reported loss is weighted training cross-entropy per predicted token, not held-out accuracy.
- `max_word_length` counts Unicode scalar values. Longer words are excluded from training and generation. Shorter sequences need no padding. Google Books still uses English ASCII filtering.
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
