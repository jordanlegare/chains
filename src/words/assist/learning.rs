//! A context-dependent softmax gate and per-prefix neural specialists.
//! Each candidate is frozen before any evaluation labels arrive.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub(super) type Scores = [f64; 6];
pub(super) type Features = [f64; 5];
pub(super) fn dot<const N: usize>(x: &[f64; N], y: &[f64; N]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
#[derive(Default, Serialize, Deserialize, Clone)]
pub(super) struct Gate {
    rows: [Features; 6],
}
impl Gate {
    pub fn weights(&self, x: &Features) -> Scores {
        let mut z = [1.1, 0., 1.9, 1.5, 0.25, 2.];
        for (v, w) in z.iter_mut().zip(&self.rows) {
            *v = (*v + dot(x, w)).exp();
        }
        let sum = z.iter().sum::<f64>();
        z.map(|v| v / sum)
    }
    pub fn learn(&mut self, x: &Features, chosen: &Scores, other: &Scores, reward: f64) {
        let w = self.weights(x);
        let margin = dot(&w, chosen) - dot(&w, other);
        for (i, row) in self.rows.iter_mut().enumerate() {
            for (param, feature) in row.iter_mut().zip(x) {
                *param = (*param + 0.4 * reward * feature * w[i] * (chosen[i] - other[i] - margin))
                    .clamp(-2., 2.);
            }
        }
    }
}

// Eight nonlinear hidden units encode a prefix and its two-word context.
// Online softmax trains a separate output neuron per target.
#[derive(Default, Clone, Serialize, Deserialize)]
pub(super) struct Specialist {
    rows: BTreeMap<String, [f64; 8]>,
    pub active: bool,
    pub evaluated: usize,
    pub gain: i32,
}
impl Specialist {
    pub fn distribution(&self, key: &str) -> BTreeMap<String, f64> {
        let h = hidden(key);
        let mut scores: BTreeMap<_, _> = self
            .rows
            .iter()
            .map(|(word, w)| (word.clone(), dot(w, &h).exp()))
            .collect();
        let total = scores.values().sum::<f64>();
        for v in scores.values_mut() {
            *v /= total;
        }
        scores
    }
    fn fit(rows: &[(String, String)]) -> Self {
        let mut net = Self::default();
        for (_, target) in rows {
            net.rows.entry(target.clone()).or_default();
        }
        for _ in 0..24 {
            for (x, y) in rows {
                let h = hidden(x);
                let probs = net.distribution(x);
                for (word, w) in &mut net.rows {
                    let delta = f64::from(word == y) - probs[word];
                    for (v, f) in w.iter_mut().zip(h) {
                        *v += 0.15 * delta * f;
                    }
                }
            }
        }
        net
    }
}
fn hidden(key: &str) -> [f64; 8] {
    let mut h = [0.; 8];
    h[0] = 1.;
    for (i, v) in h.iter_mut().enumerate().skip(1) {
        let hash = key
            .bytes()
            .fold(i as u64, |s, b| (s ^ b as u64).wrapping_mul(1099511628211));
        *v = ((hash as i64 as f64) / 4e18).tanh();
    }
    h
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub(super) struct Profile {
    pub gate: Gate,
    pub personal: BTreeMap<String, f64>,
    pub experts: BTreeMap<String, Specialist>,
    misses: BTreeMap<String, Vec<(String, String)>>,
    pub created: usize,
    pub promoted: usize,
    pub retired: usize,
}

impl Profile {
    pub fn observe(
        &mut self,
        group: &str,
        context: &str,
        truth: &str,
        baseline: &str,
        challenger: &str,
    ) {
        if let Some(expert) = self.experts.get_mut(group) {
            expert.gain += i32::from(challenger == truth) - i32::from(baseline == truth);
            expert.evaluated += 1;
            if expert.evaluated >= 6 {
                if expert.gain > 0 {
                    if !expert.active {
                        self.promoted += 1;
                    }
                    expert.active = true;
                    expert.evaluated = 0;
                    expert.gain = 0;
                } else {
                    self.experts.remove(group);
                    self.retired += 1;
                }
            }
        } else if baseline != truth {
            let rows = self.misses.entry(group.into()).or_default();
            rows.push((context.into(), truth.into()));
            if rows.len() >= 8 {
                let net = Specialist::fit(rows);
                self.misses.remove(group);
                self.experts.insert(group.into(), net);
                self.created += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn specialists_are_frozen_and_retired_when_they_stop_helping() {
        let mut p = Profile::default();
        for _ in 0..8 {
            p.observe("ar", "my|ar", "arch", "arm", "arm");
        }
        assert_eq!(p.created, 1);
        assert!(!p.experts["ar"].active);
        let before = p.experts["ar"].distribution("my|ar");
        for _ in 0..6 {
            p.observe("ar", "my|ar", "arch", "arm", "arch");
        }
        assert_eq!(p.promoted, 1);
        assert!(p.experts["ar"].active);
        assert_eq!(p.experts["ar"].distribution("my|ar"), before);
        for _ in 0..6 {
            p.observe("ar", "my|ar", "arm", "arm", "arch");
        }
        assert_eq!(p.retired, 1);
        assert!(p.experts.is_empty());
    }
    #[test]
    fn repeated_feedback_changes_expert_weight() {
        let mut g = Gate::default();
        let x = [1., 0.2, 1., 0., 0.];
        let prior = g.weights(&x);
        g.learn(&x, &[0., 0., 1., 0., 0., 0.], &[1., 0., 0., 0., 0., 0.], 1.);
        let w = g.weights(&x);
        assert!(w[2] > prior[2] && w[0] < prior[0]);
        assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-10);
    }
}
