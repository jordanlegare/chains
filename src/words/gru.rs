//! A shared GRU cell unrolled over Unicode scalar values, with a fresh
//! state per word. Token zero starts a word and is the end target.
use super::{Model, Options, END};
use anyhow::{ensure, Result};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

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
    ) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut net = Self::new(words, s.embedding_size, c.hidden, &mut rng);
        let power = c.google_books.as_ref().map_or(1., |b| b.power);
        let mut samples: Vec<_> = words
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
        let mut first = grad.clone();
        let mut second = grad.clone();
        let (mut a, mut b) = (1., 1.);
        for epoch in 1..=c.epochs {
            samples.shuffle(&mut rng);
            let mut loss = 0.;
            for batch in samples.chunks(s.batch_size) {
                grad.fill(0.);
                for (ids, w) in batch {
                    loss += net.accumulate(ids, *w, &mut grad);
                }
                // Global normalization keeps count weighting even for singleton batches.
                let denom = mass * batch.len() as f64 / samples.len() as f64;
                let scale = 1. / denom.max(dot(&grad, &grad).sqrt() / 5.);
                a *= 0.9;
                b *= 0.999;
                for (i, v) in net.weights.iter_mut().enumerate() {
                    let d = grad[i] * scale;
                    first[i] = 0.9 * first[i] + 0.1 * d;
                    second[i] = 0.999 * second[i] + 0.001 * d * d;
                    *v -= c.learning_rate * (first[i] / (1. - a))
                        / ((second[i] / (1. - b)).sqrt() + 1e-8);
                }
            }
            ensure!(
                loss.is_finite() && net.weights.iter().all(|x| x.is_finite()),
                "GRU diverged at epoch {epoch}"
            );
            eprintln!(
                "GRU epoch {epoch}/{}  weighted loss {:.5}",
                c.epochs,
                loss / mass
            );
        }
        Ok(net)
    }
}

pub(super) struct Ensemble {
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
    fn search(&self, key: &str, limit: usize, novel: bool) -> Vec<String> {
        let s = &self.settings;
        let len = key.chars().count();
        if len == 0 || len > s.max_word_length {
            return vec![];
        }
        let mut states: Vec<_> = self
            .nets
            .iter()
            .map(|net| Some(net.step(&vec![0.; net.h], 0).state))
            .collect();
        for ch in key.chars() {
            states = self.advance(&states, ch);
        }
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
