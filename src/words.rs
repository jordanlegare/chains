//! Character prediction from the two most recent keys. A shared network
//! scores each successive character until the word boundary.
use crate::snapshot;
pub mod assist;
mod books;
mod gru;
use anyhow::{ensure, Context, Result};
use crossterm::{
    cursor::MoveTo,
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{self, Clear, ClearType},
};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    corpus: PathBuf,
    models: PathBuf,
    epochs: usize,
    hidden: usize,
    learning_rate: f64,
    suggestions: usize,
    extra: String,
    seed: Option<u64>,
    google_books: Option<books::Settings>,
    gru: Option<gru::Settings>,
    #[serde(default)]
    compute: gru::Compute,
}
impl Options {
    fn load(path: &Path) -> Result<Self> {
        let mut c: Self = serde_yaml::from_str(&fs::read_to_string(path)?)?;
        let root = path.parent().unwrap_or(Path::new("."));
        c.models = root.join(c.models);
        c.corpus = root.join(c.corpus);
        c.compute.resolve(root)?;
        ensure!(
            c.epochs > 0
                && (1..=1024).contains(&c.hidden)
                && c.learning_rate.is_finite()
                && c.learning_rate > 0.
                && c.suggestions > 0,
            "Invalid word training settings"
        );
        ensure!(
            !c.extra
                .chars()
                .any(|ch| ch.is_control() || ch.is_whitespace()),
            "Invalid extra characters"
        );
        if let Some(s) = &c.gru {
            s.check()?;
        }
        Ok(c)
    }
    fn accepts(&self, k: char) -> bool {
        k.is_alphanumeric() || self.extra.contains(k)
    }
    fn prepare(&self) -> Result<gru::Backend> {
        if self.gru.is_some() {
            self.compute.prepare()
        } else {
            Ok(gru::Backend::Native)
        }
    }
    fn create(&self) -> Result<()> {
        let backend = self.prepare()?;
        eprintln!("Selected word training backend: {}", backend.name());
        let model = if let Some(settings) = &self.google_books {
            Model::fit(self, settings.read(self)?, backend)?
        } else {
            Model::train(self, &fs::read_to_string(&self.corpus)?, backend)?
        };
        fs::create_dir_all(&self.models)?;
        let path = self
            .models
            .join(format!("words-{:032x}.json", rand::random::<u128>()));
        let mut tmp = tempfile::NamedTempFile::new_in(&self.models)?;
        serde_json::to_writer(&mut tmp, &model)?;
        tmp.as_file().sync_all()?;
        tmp.persist_noclobber(&path)?;
        println!(
            "{}",
            json!({"file":path,"vocabulary":model.words.len(),"epochs":self.epochs,"seed":model.seed})
        );
        Ok(())
    }
}

// Null is a boundary token, never a typed character.
const END: char = '\0';
fn steps(word: &str) -> impl Iterator<Item = (String, char)> + '_ {
    let mut pair = [END, END];
    word.chars().chain([END]).map(move |next| {
        let key = pair.iter().collect();
        pair = [pair[1], next];
        (key, next)
    })
}

#[derive(Serialize, Deserialize)]
struct Model {
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gru: Option<gru::Network>,
    extra: String,
    seed: u64,
    hidden: usize,
    words: BTreeMap<String, u64>,
    // Sparse pair embeddings avoid allocating every possible Unicode pair.
    pairs: BTreeMap<String, Vec<f64>>,
    output: BTreeMap<char, Vec<f64>>,
}

fn softmax_logits(h: &[f64], output: &BTreeMap<char, Vec<f64>>) -> Vec<f64> {
    let mut z: Vec<f64> = output
        .values()
        .map(|w| h.iter().zip(w).map(|(a, b)| a * b).sum())
        .collect();
    let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let norm = z.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
    for v in &mut z {
        *v = (*v - max) - norm;
    }
    z
}

impl Model {
    fn train(c: &Options, text: &str, backend: gru::Backend) -> Result<Self> {
        let mut words = BTreeMap::new();
        for token in text.split(|k| !c.accepts(k)).filter(|s| !s.is_empty()) {
            *words.entry(token.to_lowercase()).or_insert(0u64) += 1;
        }
        Self::fit(c, words, backend)
    }

    fn fit(c: &Options, words: BTreeMap<String, u64>, backend: gru::Backend) -> Result<Self> {
        ensure!(!words.is_empty(), "No words in corpus");
        let seed = c.compute.seed(c.seed)?;
        if let Some(settings) = &c.gru {
            let mut words = words;
            words.retain(|w, _| w.chars().count() <= settings.max_word_length);
            ensure!(
                !words.is_empty(),
                "No training words within max_word_length"
            );
            let net = gru::Network::train(c, settings, &words, seed, backend)?;
            return Ok(Self {
                version: 2,
                gru: Some(net),
                extra: c.extra.clone(),
                seed,
                hidden: c.hidden,
                words,
                pairs: BTreeMap::new(),
                output: BTreeMap::new(),
            });
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let mut init = || {
            (0..c.hidden)
                .map(|_| rng.gen_range(-0.3..0.3))
                .collect::<Vec<f64>>()
        };
        let mut pairs = BTreeMap::new();
        let mut output = BTreeMap::new();
        // Aggregate weighted targets once per previous/current pair.
        // A billion occurrences need the same number of updates as one.
        let mut targets: BTreeMap<String, BTreeMap<char, f64>> = BTreeMap::new();
        for (word, count) in &words {
            let weight = (*count as f64).powf(c.google_books.as_ref().map_or(1., |b| b.power));
            for (key, next) in steps(word) {
                pairs.entry(key.clone()).or_insert_with(&mut init);
                output.entry(next).or_insert_with(&mut init);
                *targets.entry(key).or_default().entry(next).or_default() += weight;
            }
        }
        for dist in targets.values_mut() {
            let total = dist.values().sum::<f64>();
            for p in dist.values_mut() {
                *p /= total;
            }
        }
        let mut order: Vec<_> = targets.iter().collect();
        let mut grad = vec![0.; c.hidden];
        for _ in 0..c.epochs {
            order.shuffle(&mut rng);
            for &(key, dist) in &order {
                let embedding = pairs.get_mut(key).unwrap();
                let h: Vec<_> = embedding.iter().map(|v| v.tanh()).collect();
                let logits = softmax_logits(&h, &output);
                grad.fill(0.);
                for ((ch, w), log_p) in output.iter_mut().zip(logits) {
                    let delta = log_p.exp() - dist.get(ch).copied().unwrap_or_default();
                    for j in 0..c.hidden {
                        grad[j] += delta * w[j];
                        w[j] -= c.learning_rate * delta * h[j];
                    }
                }
                for j in 0..c.hidden {
                    embedding[j] -= c.learning_rate * grad[j] * (1. - h[j] * h[j]);
                }
            }
        }
        ensure!(
            pairs
                .values()
                .chain(output.values())
                .flatten()
                .all(|v| v.is_finite()),
            "Diverged, reduce learning_rate"
        );
        Ok(Self {
            version: 1,
            gru: None,
            extra: c.extra.clone(),
            hidden: c.hidden,
            seed,
            words,
            pairs,
            output,
        })
    }

    fn validate_gru(&self, c: &Options) -> Result<()> {
        ensure!(
            self.version == 2
                && self.extra == c.extra
                && self.output.is_empty()
                && self.pairs.is_empty(),
            "Expected a GRU model with matching token rules. Use a separate models directory"
        );
        self.gru.as_ref().context("Missing GRU")?.validate(self)
    }

    fn scores(&self, c: &Options) -> Result<BTreeMap<String, f64>> {
        ensure!(
            self.version == 1
                && self.gru.is_none()
                && self.extra == c.extra
                && !self.words.is_empty()
                && (1..=1024).contains(&self.hidden)
                && self
                    .pairs
                    .values()
                    .chain(self.output.values())
                    .all(|v| v.len() == self.hidden),
            "Invalid or incompatible word model"
        );
        let mut cache = BTreeMap::new();
        let mut scores = BTreeMap::new();
        for (word, count) in &self.words {
            ensure!(
                !word.is_empty()
                    && !word.chars().any(|k| k.is_control() || k.is_whitespace())
                    && *count > 0,
                "Invalid vocabulary"
            );
            let mut logp = 0.;
            for (pair, ch) in steps(word) {
                let embedding = self.pairs.get(&pair).context("Missing key pair")?;
                let dist = cache.entry(pair).or_insert_with(|| {
                    let h: Vec<_> = embedding.iter().map(|v| v.tanh()).collect();
                    self.output
                        .keys()
                        .copied()
                        .zip(softmax_logits(&h, &self.output))
                        .collect::<BTreeMap<_, _>>()
                });
                logp += dist.get(&ch).context("Missing output")?;
            }
            // Interpolate corpus frequency and the neural sequence likelihood.
            let score = (*count as f64).sqrt() * (0.5 * logp).exp();
            ensure!(score.is_finite(), "Invalid neural score");
            scores.insert(word.clone(), score);
        }
        let total = scores.values().sum::<f64>();
        ensure!(total.is_finite() && total > 0., "Invalid distribution");
        for value in scores.values_mut() {
            *value /= total;
        }
        Ok(scores)
    }
}

struct Predictor {
    counts: BTreeMap<String, u64>,
    recurrent: Option<gru::Ensemble>,
    scores: BTreeMap<String, f64>,
    models: usize,
}
impl Predictor {
    fn load(c: &Options) -> Result<Self> {
        let paths = snapshot::paths(&c.models, "words")?;
        ensure!(!paths.is_empty(), "Run words create or restore first");
        let mut scores = BTreeMap::new();
        let mut counts = BTreeMap::new();
        let mut recurrent = c.gru.clone().map(|settings| gru::Ensemble {
            settings,
            nets: vec![],
            cache: Default::default(),
            vocabulary: Default::default(),
        });
        for path in &paths {
            let model: Model = serde_json::from_slice(&fs::read(path)?)
                .with_context(|| format!("Invalid {}", path.display()))?;
            for (word, n) in &model.words {
                let v = counts.entry(word.clone()).or_insert(0u64);
                *v = v.saturating_add(*n);
            }
            if let Some(ensemble) = &mut recurrent {
                model
                    .validate_gru(c)
                    .with_context(|| format!("Cannot load {}", path.display()))?;
                ensemble.nets.push(model.gru.unwrap());
                ensemble.vocabulary.extend(model.words.into_keys());
                continue;
            }
            for (word, value) in model
                .scores(c)
                .with_context(|| format!("Cannot load {}", path.display()))?
            {
                *scores.entry(word).or_insert(0.) += value;
            }
        }
        Ok(Self {
            scores,
            counts,
            models: paths.len(),
            recurrent,
        })
    }
    fn suggest(&self, prefix: &str, limit: usize) -> Vec<String> {
        let key = prefix.to_lowercase();
        if let Some(e) = &self.recurrent {
            return e.suggest(&key, limit);
        }
        if key.is_empty() {
            return vec![];
        }
        let mut matches: Vec<_> = self
            .scores
            .range(key.clone()..)
            .take_while(|(w, _)| w.starts_with(&key))
            .collect();
        matches.sort_by(|a, b| b.1.total_cmp(a.1));
        matches
            .into_iter()
            .take(limit)
            .map(|(w, _)| w.clone())
            .collect()
    }
}

fn prefix<'a>(c: &Options, line: &'a str) -> &'a str {
    line.rsplit(|k| !c.accepts(k)).next().unwrap_or("")
}

struct Screen;
impl Drop for Screen {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), terminal::LeaveAlternateScreen);
        let _ = terminal::disable_raw_mode();
    }
}

fn live(c: &Options, p: &Predictor) -> Result<()> {
    terminal::enable_raw_mode()?;
    let _screen = Screen;
    let mut out = io::stdout();
    execute!(out, terminal::EnterAlternateScreen)?;
    let mut line = String::new();
    loop {
        let part = prefix(c, &line);
        let suggestions = p.suggest(part, c.suggestions);
        execute!(out, MoveTo(0, 0), Clear(ClearType::All))?;
        write!(
            out,
            "Chains  |  Tab completes  |  Enter clears  |  Esc exits\r\n\r\n> {line}\r\n\r\n{}",
            suggestions.join("   ")
        )?;
        out.flush()?;
        let Event::Key(key) = event::read()? else {
            continue;
        };
        if key.kind == KeyEventKind::Release {
            continue;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            if key.code == KeyCode::Char('c') {
                break;
            }
            continue;
        }
        match key.code {
            KeyCode::Esc => break,
            KeyCode::Backspace => {
                line.pop();
            }
            KeyCode::Enter => line.clear(),
            KeyCode::Tab => {
                if let Some(word) = suggestions.first() {
                    let suffix = &word[part.to_lowercase().len()..];
                    line.push_str(suffix);
                    line.push(' ');
                }
            }
            KeyCode::Char(ch) if !ch.is_control() => line.push(ch),
            _ => {}
        }
    }
    Ok(())
}

pub fn cli(mut args: impl Iterator<Item = String>) -> Result<()> {
    let usage="Usage: industry words create|check [words.yaml] | run [words.yaml] | predict <prefix> [words.yaml] | save|restore FILE [words.yaml]";
    let action = args.next().context(usage)?;
    ensure!(
        matches!(
            action.as_str(),
            "create" | "check" | "run" | "predict" | "save" | "restore"
        ),
        "{usage}"
    );
    let text = if matches!(action.as_str(), "predict" | "save" | "restore") {
        Some(args.next().context(usage)?)
    } else {
        None
    };
    let path = args.next().unwrap_or_else(|| "words.yaml".into());
    ensure!(args.next().is_none(), "{usage}");
    let c = Options::load(Path::new(&path))?;
    if action == "check" {
        ensure!(c.gru.is_some(), "Use a GRU profile such as books-gru.yaml");
        let backend = c.prepare()?;
        println!("{}", json!({"backend":backend.name(),"ready":true}));
        return Ok(());
    }
    if action == "create" {
        return c.create();
    }
    if matches!(action.as_str(), "save" | "restore") {
        return snapshot::command(
            &action,
            text.as_deref().context(usage)?,
            &c.models,
            "words",
            |data| {
                let model: Model = serde_json::from_slice(data)?;
                if c.gru.is_some() {
                    model.validate_gru(&c)?;
                } else {
                    model.scores(&c)?;
                }
                Ok(())
            },
        );
    }
    let p = Predictor::load(&c)?;
    if let Some(line) = text {
        let part = prefix(&c, &line);
        println!(
            "{}",
            json!({"models":p.models,"prefix":part,"suggestions":p.suggest(part,c.suggestions)})
        );
        Ok(())
    } else {
        live(&c, &p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn setup() -> (tempfile::TempDir, Options) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("words.yaml");
        fs::write(&path, include_str!("../words.yaml")).unwrap();
        let mut c = Options::load(&path).unwrap();
        c.seed = Some(123);
        c.epochs = 15;
        (dir, c)
    }

    #[test]
    fn previous_and_current_shift_to_the_next_key() {
        let pairs: Vec<_> = steps("cat").collect();
        assert_eq!(
            pairs,
            vec![
                ("\0\0".into(), 'c'),
                ("\0c".into(), 'a'),
                ("ca".into(), 't'),
                ("at".into(), END)
            ]
        );
    }
    #[test]
    fn neural_training_changes_likelihood() {
        let (_dir, mut c) = setup();
        let text = "cat cat cat cat car car cap";
        c.epochs = 1;
        let before = Model::train(&c, text, gru::Backend::Native).unwrap();
        c.epochs = 80;
        let after = Model::train(&c, text, gru::Backend::Native).unwrap();
        let prob = |m: &Model| {
            let h: Vec<_> = m.pairs["ca"].iter().map(|x| x.tanh()).collect();
            let idx = m.output.keys().position(|k| *k == 't').unwrap();
            softmax_logits(&h, &m.output)[idx].exp()
        };
        assert!(prob(&after) > prob(&before));
    }

    #[test]
    fn ensemble_filters_by_full_prefix_and_reloads_without_corpus() {
        let (_dir, c) = setup();
        assert!(Predictor::load(&c).is_err());
        fs::write(
            &c.corpus,
            "chain chains chain école code_review can't version2",
        )
        .unwrap();
        c.create().unwrap();
        fs::write(&c.corpus, "change shadow").unwrap();
        c.create().unwrap();
        fs::remove_file(&c.corpus).unwrap();
        let p = Predictor::load(&c).unwrap();
        assert_eq!(p.models, 2);
        let mut words = p.suggest("CHA", 10);
        words.sort();
        assert_eq!(words, ["chain", "chains", "change"]);
        assert_eq!(p.suggest("cha", 1).len(), 1);
        for (line, expected) in [
            ("Une Éc", "école"),
            ("a code_", "code_review"),
            ("can'", "can't"),
            ("version2", "version2"),
        ] {
            assert_eq!(p.suggest(prefix(&c, line), 5), [expected]);
        }
        assert!(p.suggest("xyz", 5).is_empty());
        assert!(p.suggest(prefix(&c, "chain."), 5).is_empty());
        fs::write(c.models.join("words-bad.json"), "{}").unwrap();
        assert!(Predictor::load(&c).is_err());
    }

    #[test]
    fn rejects_empty_corpus_and_different_token_rules() {
        let (_dir, mut c) = setup();
        assert!(Model::train(&c, "  !? ", gru::Backend::Native).is_err());
        let m = Model::train(&c, "hello", gru::Backend::Native).unwrap();
        c.extra.push('+');
        assert!(m.scores(&c).is_err());
    }
}
