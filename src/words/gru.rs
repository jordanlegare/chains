//! A shared GRU cell unrolled over Unicode scalar values, with a fresh
//! state per word. Token zero starts a word and is the end target.
use super::{Model, Options, END};
use anyhow::{ensure, Result};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use std::path::{Path, PathBuf};
#[cfg(feature = "tensor")]
mod tensor;
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Compute {
    backend: String,
    device_index: usize,
    mixed_precision: bool,
    fallback_cpu: bool,
    pub(super) cpu_threads: usize,
    checkpoint: Option<PathBuf>,
    resume: bool,
    pub(super) validation: Option<PathBuf>,
    patience: usize,
}
impl Default for Compute {
    fn default() -> Self {
        Self {
            backend: "auto".into(),
            device_index: 0,
            mixed_precision: false,
            fallback_cpu: true,
            cpu_threads: 0,
            checkpoint: None,
            resume: false,
            validation: None,
            patience: 0,
        }
    }
}
#[derive(Serialize, Deserialize)]
struct Progress {
    validation: Vec<Vec<usize>>,
    seed: u64,
    epoch: usize,
    first: Vec<f64>,
    second: Vec<f64>,
    a: f64,
    b: f64,
    weights: Vec<f64>,
    best: Vec<f64>,
    best_loss: f64,
    stale: usize,
    words: BTreeMap<String, u64>,
    shape: (usize, usize, usize),
    power: f64,
    rate: f64,
}
impl Compute {
    pub(super) fn resolve(&mut self, root: &Path) -> Result<()> {
        ensure!(
            matches!(self.backend.as_str(), "auto" | "cpu" | "tensor" | "cuda")
                && self.cpu_threads <= 256,
            "Invalid compute backend or thread count"
        );
        for path in [&mut self.checkpoint, &mut self.validation]
            .into_iter()
            .flatten()
        {
            *path = root.join(&*path);
        }
        if let Some(path) = &self.checkpoint {
            ensure!(
                path.extension().is_some_and(|x| x == "ckpt"),
                "Checkpoint path must end in .ckpt"
            );
        }
        ensure!(
            self.patience == 0 || self.validation.is_some(),
            "patience requires validation data"
        );
        Ok(())
    }
    fn read(&self) -> Result<Progress> {
        Ok(serde_json::from_slice(&std::fs::read(
            self.checkpoint
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("resume requires checkpoint"))?,
        )?)?)
    }
    pub(super) fn seed(&self, seed: Option<u64>) -> Result<u64> {
        if self.resume && seed.is_none() {
            return Ok(self.read()?.seed);
        }
        Ok(seed.unwrap_or_else(rand::random))
    }
    pub(super) fn prepare(&self) -> Result<Backend> {
        if self.backend == "cpu" || (self.backend == "auto" && !cfg!(feature = "cuda")) {
            return Ok(Backend::Native);
        }
        self.resolve_attempt(self.probe())
    }

    fn resolve_attempt(&self, attempt: Result<Backend>) -> Result<Backend> {
        match attempt {
            Ok(backend) => Ok(backend),
            Err(err) => {
                let problem = diagnose(err);
                if !self.fallback_cpu {
                    return Err(problem);
                }
                eprintln!("{} preflight failed: {problem:#}. Falling back to native CPU before ingestion.",self.backend);
                Ok(Backend::Native)
            }
        }
    }

    #[cfg(not(feature = "tensor"))]
    fn probe(&self) -> Result<Backend> {
        anyhow::bail!("Requested {} backend is not compiled. Use bash scripts/build-cuda.sh for CUDA or --features tensor for Candle CPU",self.backend)
    }

    #[cfg(feature = "tensor")]
    fn probe(&self) -> Result<Backend> {
        use candle_core::Device;
        let device = if self.backend == "tensor" {
            Device::Cpu
        } else {
            ensure!(
                cfg!(feature = "cuda"),
                "CUDA is not compiled. Use bash scripts/build-cuda.sh"
            );
            Device::new_cuda(self.device_index)?
        };
        // Device creation alone does not load Candle's PTX. Exercise the actual
        // forward and backward paths, including the host readback, before I/O.
        let net = Network::new(
            &BTreeMap::from([("aba".into(), 1)]),
            8,
            8,
            &mut StdRng::seed_from_u64(42),
        );
        let mut gradient = vec![0.; net.size()];
        let loss = tensor::gradient(
            &net,
            &[(vec![1, 2, 1], 1.), (vec![2], 1.)],
            &device,
            self.mixed_precision && device.is_cuda(),
            &mut gradient,
        )?;
        ensure!(
            loss.is_finite()
                && loss > 0.
                && gradient.iter().all(|v| v.is_finite())
                && gradient.iter().any(|v| *v != 0.),
            "GRU preflight returned invalid loss or gradients"
        );
        Ok(Backend::Candle(device))
    }
}

pub(super) enum Backend {
    Native,
    #[cfg(feature = "tensor")]
    Candle(candle_core::Device),
}
impl Backend {
    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Native => "cpu",
            #[cfg(feature = "tensor")]
            Self::Candle(device) if device.is_cuda() => "cuda",
            #[cfg(feature = "tensor")]
            Self::Candle(_) => "tensor",
        }
    }
}

fn diagnose(err: anyhow::Error) -> anyhow::Error {
    let text = format!("{err:#}");
    if text.contains("CUDA_ERROR_UNSUPPORTED_PTX_VERSION") || text.contains("unsupported toolchain")
    {
        err.context("CUDA PTX rejected by the loaded NVIDIA driver. Check nvidia-smi. For CUDA 12.9 Update 1 use Linux driver 575.57.08 or newer, or rebuild with a toolkit supported by your driver")
    } else {
        err
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Settings {
    embedding_size: usize,
    pub(super) max_word_length: usize,
    batch_size: usize,
    beam_width: usize,
    length_normalization: bool,
    allow_unknown_words: bool,
}
impl Settings {
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            (1..=512).contains(&self.embedding_size)
                && (1..=1024).contains(&self.max_word_length)
                && self.batch_size > 0
                && (1..=512).contains(&self.beam_width),
            "Invalid GRU embedding, length, batch or beam setting"
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Network {
    alphabet: Vec<char>,
    e: usize,
    h: usize,
    weights: Vec<f64>,
}

// Flat layout: token embeddings, update/reset/candidate projections,
// then a projection from the hidden state to next-character logits.
struct Frame {
    token: usize,
    input: Vec<f64>,
    reset_input: Vec<f64>,
    z: Vec<f64>,
    r: Vec<f64>,
    n: Vec<f64>,
    state: Vec<f64>,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn linear_backward(w: &[f64], g: &mut [f64], offset: usize, x: &[f64], dx: &mut [f64], delta: f64) {
    for (i, v) in x.iter().enumerate() {
        g[offset + i] += delta * v;
        dx[i] += delta * w[offset + i];
    }
}

impl Network {
    fn gates(&self) -> usize {
        self.alphabet.len() * self.e
    }
    fn output(&self) -> usize {
        self.gates() + 3 * self.h * (self.e + self.h + 1)
    }
    fn size(&self) -> usize {
        self.output() + self.alphabet.len() * (self.h + 1)
    }
    fn id(&self, ch: char) -> Option<usize> {
        self.alphabet.binary_search(&ch).ok()
    }
    fn new(words: &BTreeMap<String, u64>, e: usize, h: usize, rng: &mut StdRng) -> Self {
        let alphabet = words
            .keys()
            .flat_map(|w| w.chars())
            .chain([END])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut net = Self {
            alphabet,
            e,
            h,
            weights: vec![],
        };
        let scale = (3. / h as f64).sqrt();
        net.weights = (0..net.size())
            .map(|_| rng.gen_range(-scale..scale))
            .collect();
        net
    }
    pub(super) fn validate(&self, model: &Model) -> Result<()> {
        ensure!(
            self.h == model.hidden
                && (1..=1024).contains(&self.h)
                && (1..=512).contains(&self.e)
                && self.size() == self.weights.len()
                && self.weights.iter().all(|x| x.is_finite()),
            "Invalid GRU dimensions or parameters"
        );
        let expected: BTreeSet<_> = model
            .words
            .keys()
            .flat_map(|w| w.chars())
            .chain([END])
            .collect();
        ensure!(
            self.alphabet.iter().copied().eq(expected)
                && self.alphabet.len() > 1
                && self.alphabet[1..]
                    .iter()
                    .all(|k| !k.is_control() && !k.is_whitespace())
                && model
                    .words
                    .iter()
                    .all(|(w, n)| !w.is_empty() && !w.contains(END) && *n > 0),
            "Invalid GRU vocabulary"
        );
        Ok(())
    }
    fn step(&self, prev: &[f64], token: usize) -> Frame {
        let mut input = Vec::with_capacity(self.e + self.h + 1);
        input.extend_from_slice(&self.weights[token * self.e..(token + 1) * self.e]);
        input.extend_from_slice(prev);
        input.push(1.);
        let project = |gate: usize, x: &[f64], activation: fn(f64) -> f64| -> Vec<f64> {
            let start = self.gates() + gate * self.h * x.len();
            self.weights[start..start + self.h * x.len()]
                .chunks_exact(x.len())
                .map(|row| activation(dot(row, x)))
                .collect()
        };
        let z = project(0, &input, sigmoid);
        let r = project(1, &input, sigmoid);
        let mut reset_input = input.clone();
        for i in 0..self.h {
            reset_input[self.e + i] *= r[i];
        }
        let n = project(2, &reset_input, f64::tanh);
        let state = (0..self.h)
            .map(|i| z[i] * prev[i] + (1. - z[i]) * n[i])
            .collect();
        Frame {
            token,
            input,
            reset_input,
            z,
            r,
            n,
            state,
        }
    }
    fn log_probs(&self, state: &[f64]) -> Vec<f64> {
        let mut logits: Vec<_> = self.weights[self.output()..]
            .chunks_exact(self.h + 1)
            .map(|row| dot(state, &row[..self.h]) + row[self.h])
            .collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let norm = logits.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
        for v in &mut logits {
            *v = (*v - max) - norm;
        }
        logits
    }

    // Backpropagate the weighted sum of next-character cross entropies
    // through every step, including the final boundary prediction.
    fn accumulate(&self, ids: &[usize], weight: f64, g: &mut [f64]) -> f64 {
        let mut frames = vec![self.step(&vec![0.; self.h], 0)];
        for &id in ids {
            frames.push(self.step(&frames.last().unwrap().state, id));
        }
        let mut dh = vec![0.; self.h];
        let mut loss = 0.;
        for (time, f) in frames.iter().enumerate().rev() {
            let label = ids.get(time).copied().unwrap_or(0);
            let logp = self.log_probs(&f.state);
            loss -= weight * logp[label];
            for (k, p) in logp.iter().enumerate() {
                let d = weight * (p.exp() - f64::from(k == label));
                let start = self.output() + k * (self.h + 1);
                linear_backward(&self.weights, g, start, &f.state, &mut dh, d);
                g[start + self.h] += d;
            }
            let width = f.input.len();
            let mut dx = vec![0.; width];
            let mut drx = vec![0.; width];
            for (i, &d) in dh.iter().enumerate() {
                let dn = d * (1. - f.z[i]) * (1. - f.n[i] * f.n[i]);
                linear_backward(
                    &self.weights,
                    g,
                    self.gates() + (2 * self.h + i) * width,
                    &f.reset_input,
                    &mut drx,
                    dn,
                );
            }
            dx[..self.e].copy_from_slice(&drx[..self.e]);
            for (i, &d) in dh.iter().enumerate() {
                let j = self.e + i;
                let prev = f.input[j];
                dx[j] += d * f.z[i] + drx[j] * f.r[i];
                let dz = d * (prev - f.n[i]) * f.z[i] * (1. - f.z[i]);
                let dr = drx[j] * prev * f.r[i] * (1. - f.r[i]);
                linear_backward(
                    &self.weights,
                    g,
                    self.gates() + i * width,
                    &f.input,
                    &mut dx,
                    dz,
                );
                linear_backward(
                    &self.weights,
                    g,
                    self.gates() + (self.h + i) * width,
                    &f.input,
                    &mut dx,
                    dr,
                );
            }
            for i in 0..self.e {
                g[f.token * self.e + i] += dx[i];
            }
            dh.copy_from_slice(&dx[self.e..self.e + self.h]);
        }
        loss
    }

    pub(super) fn train(
        c: &Options,
        s: &Settings,
        words: &BTreeMap<String, u64>,
        seed: u64,
        backend: Backend,
    ) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut net = Self::new(words, s.embedding_size, c.hidden, &mut rng);
        let power = c.google_books.as_ref().map_or(1., |b| b.power);
        let samples: Vec<_> = words
            .iter()
            .map(|(w, n)| {
                (
                    w.chars().map(|k| net.id(k).unwrap()).collect::<Vec<_>>(),
                    (*n as f64).powf(power),
                )
            })
            .collect();
        let mass = samples
            .iter()
            .map(|(ids, w)| w * (ids.len() + 1) as f64)
            .sum::<f64>();
        let mut grad = vec![0.; net.size()];
        let cfg = &c.compute;
        let mut state = Progress {
            validation: vec![],
            seed,
            epoch: 0,
            first: grad.clone(),
            second: grad.clone(),
            a: 1.,
            b: 1.,
            weights: net.weights.clone(),
            best: net.weights.clone(),
            best_loss: f64::MAX,
            stale: 0,
            words: words.clone(),
            shape: (s.embedding_size, c.hidden, s.batch_size),
            power,
            rate: c.learning_rate,
        };
        let validation = if let Some(path) = &cfg.validation {
            ensure!(
                path.canonicalize()? != c.corpus.canonicalize()?,
                "Use separate validation data"
            );
            let text = std::fs::read_to_string(path)?;
            let data: Vec<Vec<usize>> = text
                .split(|k| !c.accepts(k))
                .filter(|w| !w.is_empty())
                .filter_map(|w| {
                    w.to_lowercase()
                        .chars()
                        .map(|k| net.id(k))
                        .collect::<Option<Vec<_>>>()
                })
                .filter(|ids| ids.len() <= s.max_word_length)
                .collect();
            ensure!(!data.is_empty(), "No encodable validation words");
            data
        } else {
            vec![]
        };
        state.validation = validation.clone();
        if cfg.resume {
            let old = cfg.read()?;
            ensure!(
                old.seed == seed
                    && old.words == state.words
                    && old.validation == state.validation
                    && old.shape == state.shape
                    && old.rate == state.rate
                    && old.power == power
                    && old.epoch < c.epochs
                    && [&old.weights, &old.first, &old.second, &old.best]
                        .iter()
                        .all(|a| a.len() == net.size()),
                "Incompatible checkpoint or epoch limit reached"
            );
            net.weights.clone_from(&old.weights);
            state = old;
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.cpu_threads)
            .build()?;
        if matches!(backend, Backend::Native) {
            eprintln!("Training on {} CPU threads", pool.current_num_threads());
        }
        let mut order: Vec<_> = (0..samples.len()).collect();
        for epoch in state.epoch + 1..=c.epochs {
            for (i, j) in order.iter_mut().enumerate() {
                *j = i;
            }
            order.shuffle(&mut StdRng::seed_from_u64(seed.wrapping_add(epoch as u64)));
            let mut loss = 0.;
            for ids in order.chunks(s.batch_size) {
                let batch: Vec<_> = ids.iter().map(|i| samples[*i].clone()).collect();
                grad.fill(0.);
                #[cfg(feature = "tensor")]
                let accelerated = if let Backend::Candle(dev) = &backend {
                    loss += tensor::gradient(
                        &net,
                        &batch,
                        dev,
                        cfg.mixed_precision && dev.is_cuda(),
                        &mut grad,
                    )
                    .map_err(diagnose)?;
                    true
                } else {
                    false
                };
                #[cfg(not(feature = "tensor"))]
                let accelerated = false;
                if !accelerated {
                    let chunk = batch.len().div_ceil(pool.current_num_threads()).max(8);
                    let parts: Vec<_> = pool.install(|| {
                        batch
                            .par_chunks(chunk)
                            .map(|rows| {
                                let mut g = vec![0.; net.size()];
                                let l: f64 = rows
                                    .iter()
                                    .map(|(ids, w)| net.accumulate(ids, *w, &mut g))
                                    .sum();
                                (l, g)
                            })
                            .collect()
                    });
                    for (l, g) in parts {
                        loss += l;
                        for (d, x) in grad.iter_mut().zip(g) {
                            *d += x;
                        }
                    }
                }
                let denom = mass * batch.len() as f64 / samples.len() as f64;
                let scale = 1. / denom.max(dot(&grad, &grad).sqrt() / 5.);
                state.a *= 0.9;
                state.b *= 0.999;
                for (i, v) in net.weights.iter_mut().enumerate() {
                    let d = grad[i] * scale;
                    state.first[i] = 0.9 * state.first[i] + 0.1 * d;
                    state.second[i] = 0.999 * state.second[i] + 0.001 * d * d;
                    *v -= c.learning_rate * (state.first[i] / (1. - state.a))
                        / ((state.second[i] / (1. - state.b)).sqrt() + 1e-8);
                }
            }
            ensure!(
                loss.is_finite() && net.weights.iter().all(|x| x.is_finite()),
                "GRU diverged at epoch {epoch}"
            );
            state.epoch = epoch;
            eprintln!(
                "GRU epoch {epoch}/{}  weighted loss {:.5}",
                c.epochs,
                loss / mass
            );
            if !validation.is_empty() {
                let mut sum = 0.;
                let mut n = 0;
                for ids in &validation {
                    let mut h = vec![0.; net.h];
                    let mut token = 0;
                    for label in ids.iter().copied().chain([0]) {
                        h = net.step(&h, token).state;
                        sum -= net.log_probs(&h)[label];
                        token = label;
                        n += 1;
                    }
                }
                let metric = sum / n as f64;
                eprintln!("validation loss {metric:.5}");
                if metric < state.best_loss {
                    state.best_loss = metric;
                    state.best.clone_from(&net.weights);
                    state.stale = 0;
                } else {
                    state.stale += 1;
                }
            }
            if let Some(path) = &cfg.checkpoint {
                state.weights.clone_from(&net.weights);
                let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
                serde_json::to_writer(&mut tmp, &state)?;
                tmp.as_file().sync_all()?;
                tmp.persist(path)?;
            }
            if cfg.patience > 0 && state.stale >= cfg.patience {
                break;
            }
        }
        if !validation.is_empty() {
            net.weights = state.best;
        }
        Ok(net)
    }
}

type States = Vec<Option<Vec<f64>>>;
pub(super) struct Ensemble {
    pub(super) cache: std::cell::RefCell<(String, States)>,
    pub(super) settings: Settings,
    pub(super) nets: Vec<Network>,
    pub(super) vocabulary: BTreeSet<String>,
}

struct Beam {
    word: String,
    states: Vec<Option<Vec<f64>>>,
    logp: f64,
}
impl Ensemble {
    fn advance(&self, states: &[Option<Vec<f64>>], ch: char) -> Vec<Option<Vec<f64>>> {
        self.nets
            .iter()
            .zip(states)
            .map(|(net, h)| Some(net.step(h.as_ref()?, net.id(ch)?).state))
            .collect()
    }
    pub(super) fn suggest(&self, key: &str, limit: usize) -> Vec<String> {
        // Keep plausible dictionary completions ahead of invented spellings.
        let mut results = self.search(key, limit, false);
        if self.settings.allow_unknown_words && results.len() < limit {
            results.extend(self.search(key, limit - results.len(), true));
        }
        results
    }
    pub(super) fn search(&self, key: &str, limit: usize, novel: bool) -> Vec<String> {
        let s = &self.settings;
        let len = key.chars().count();
        if len == 0 || len > s.max_word_length {
            return vec![];
        }
        let mut cached = self.cache.borrow_mut();
        if cached.1.is_empty() || !key.starts_with(&cached.0) {
            cached.0.clear();
            cached.1 = self
                .nets
                .iter()
                .map(|net| Some(net.step(&vec![0.; net.h], 0).state))
                .collect();
        }
        for ch in key[cached.0.len()..].chars() {
            cached.1 = self.advance(&cached.1, ch);
        }
        cached.0 = key.into();
        let states = cached.1.clone();
        drop(cached);
        let mut active = vec![Beam {
            word: key.into(),
            states,
            logp: 0.,
        }];
        let mut finished = Vec::new();
        for depth in len..=s.max_word_length {
            let mut next = vec![];
            for (i, beam) in active.iter().enumerate() {
                let mut probs = BTreeMap::new();
                let mut count = 0;
                for (net, state) in self.nets.iter().zip(&beam.states) {
                    if let Some(h) = state {
                        count += 1;
                        for (&ch, p) in net.alphabet.iter().zip(net.log_probs(h)) {
                            *probs.entry(ch).or_insert(0.) += p.exp();
                        }
                    }
                }
                for (ch, p) in probs {
                    if p <= 0. {
                        continue;
                    }
                    let score = beam.logp + (p / count as f64).ln();
                    if ch == END {
                        // Don't suggest the unchanged input as a novel completion.
                        if self.vocabulary.contains(&beam.word) != novel && (!novel || depth > len)
                        {
                            let norm = if s.length_normalization {
                                ((depth - len + 1) as f64).powf(0.65)
                            } else {
                                1.
                            };
                            finished.push((score / norm, beam.word.clone()));
                        }
                    } else if depth < s.max_word_length {
                        let mut word = beam.word.clone();
                        word.push(ch);
                        if novel
                            || self
                                .vocabulary
                                .range(word.clone()..)
                                .next()
                                .is_some_and(|w| w.starts_with(&word))
                        {
                            next.push((score, word, i, ch));
                        }
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_by(|a, b| b.0.total_cmp(&a.0));
            // Future log probabilities cannot increase. Bound even the most
            // favorable length normalization before extending another beam.
            if finished.len() >= limit && limit > 0 {
                finished.sort_by(|a, b| b.0.total_cmp(&a.0));
                finished.truncate(limit);
                let max_norm = if s.length_normalization {
                    ((s.max_word_length - len + 1) as f64).powf(0.65)
                } else {
                    1.
                };
                if next[0].0 / max_norm < finished[limit - 1].0 {
                    break;
                }
            }
            active = next
                .into_iter()
                .take(s.beam_width)
                .map(|(logp, word, i, ch)| Beam {
                    word,
                    states: self.advance(&active[i].states, ch),
                    logp,
                })
                .collect();
        }
        finished.sort_by(|a, b| b.0.total_cmp(&a.0));
        finished.into_iter().take(limit).map(|(_, w)| w).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gradient_through_all_gates_and_repeated_embedding() {
        let mut net = Network::new(
            &BTreeMap::from([("aba".to_owned(), 1)]),
            2,
            3,
            &mut StdRng::seed_from_u64(123),
        );
        let mut grad = vec![0.; net.size()];
        let ids = [1, 2, 1];
        net.accumulate(&ids, 1.7, &mut grad);
        for (i, d) in grad.iter().enumerate() {
            let mut scratch = vec![0.; net.size()];
            let w = net.weights[i];
            net.weights[i] = w + 1e-5;
            let hi = net.accumulate(&ids, 1.7, &mut scratch);
            net.weights[i] = w - 1e-5;
            let lo = net.accumulate(&ids, 1.7, &mut scratch);
            net.weights[i] = w;
            assert!((d - (hi - lo) / 2e-5).abs() < 1e-7, "gradient {i}");
        }
    }
}

#[cfg(test)]
mod preflight_tests {
    use super::*;
    #[test]
    fn unsupported_ptx_respects_fallback() {
        let error = || anyhow::anyhow!("DriverError(CUDA_ERROR_UNSUPPORTED_PTX_VERSION)");
        let mut cfg = Compute {
            backend: "cuda".into(),
            fallback_cpu: false,
            ..Compute::default()
        };
        let problem = cfg.resolve_attempt(Err(error())).err().unwrap();
        assert!(format!("{problem:#}").contains("575.57.08"));
        cfg.fallback_cpu = true;
        assert_eq!(cfg.resolve_attempt(Err(error())).unwrap().name(), "cpu");
    }
}
