use crate::Config;
use anyhow::{ensure, Result};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct Chain {
    pub version: u32,
    pub parameters: Vec<String>,
    pub target: String,
    pub hidden: usize,
    pub epochs: usize,
    pub seed: u64,
    pub learning_rate: f64,
    pub best_epoch: usize,
    pub train_rmse: f64,
    mean: Vec<f64>,
    scale: Vec<f64>,
    weights: Vec<f64>,
}

// A stage stores a linear skip (two weights and bias) followed by
// groups of four numbers (two inputs, bias, output weight) per tanh unit.
fn forward(w: &[f64], width: usize, x: &[f64], states: &mut [f64]) {
    states[0] = x[0];
    for (i, p) in w.chunks_exact(width).enumerate() {
        let (a, b) = (states[i], x[i + 1]);
        let mut y = p[0] * a + p[1] * b + p[2];
        for u in p[3..].as_chunks::<4>().0 {
            y += u[3] * (u[0] * a + u[1] * b + u[2]).tanh();
        }
        states[i + 1] = y;
    }
}

// Accumulate derivatives of half the squared error across a full batch.
fn backward(w: &[f64], width: usize, x: &[f64], s: &[f64], mut delta: f64, g: &mut [f64]) {
    for (i, (p, d)) in w
        .chunks_exact(width)
        .zip(g.chunks_exact_mut(width))
        .enumerate()
        .rev()
    {
        let (a, b) = (s[i], x[i + 1]);
        d[0] += delta * a;
        d[1] += delta * b;
        d[2] += delta;
        let mut prev = delta * p[0];
        for (u, du) in p[3..]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(d[3..].as_chunks_mut::<4>().0)
        {
            let h = (u[0] * a + u[1] * b + u[2]).tanh();
            let dz = delta * u[3] * (1. - h * h);
            du[0] += dz * a;
            du[1] += dz * b;
            du[2] += dz;
            du[3] += delta * h;
            prev += dz * u[0];
        }
        delta = prev;
    }
}

impl Chain {
    pub(crate) fn train(c: &Config, mut rows: Vec<Vec<f64>>, seed: u64) -> Result<Self> {
        let n = c.parameters.len();
        let count = rows.len() as f64;
        ensure!(
            n >= 2 && rows.len() >= 2,
            "Need at least two inputs and two training rows"
        );
        ensure!(
            rows.iter()
                .all(|r| r.len() == n + 1 && r.iter().all(|v| v.is_finite())),
            "Invalid training row"
        );
        let mut mean = vec![];
        let mut scale = vec![];
        for j in 0..=n {
            let m = rows.iter().map(|r| r[j]).sum::<f64>() / count;
            let sd = (rows.iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / count).sqrt();
            ensure!(m.is_finite() && sd.is_finite(), "Rescale column {}", j + 1);
            let sd = if sd == 0. { 1. } else { sd };
            mean.push(m);
            scale.push(sd);
            for r in &mut rows {
                r[j] = (r[j] - m) / sd;
            }
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let width = 3 + 4 * c.hidden;
        let mut w = vec![0.; width * (n - 1)];
        // Initialize the skip path as a running mean.
        for (i, p) in w.chunks_exact_mut(width).enumerate() {
            p[1] = 1. / (i + 2) as f64;
            p[0] = 1. - p[1];
            for u in p[3..].as_chunks_mut::<4>().0 {
                for z in &mut u[..3] {
                    *z = rng.gen_range(-0.6..0.6);
                }
            }
        }
        let mut g = vec![0.; w.len()];
        let mut m = g.clone();
        let mut v = g.clone();
        let mut best = w.clone();
        let mut loss = f64::INFINITY;
        let mut step = 0;
        let mut states = vec![0.; n];
        let (mut b1, mut b2) = (1., 1.);
        for epoch in 0..=c.epochs {
            g.fill(0.);
            let mut sum = 0.;
            for row in &rows {
                forward(&w, width, row, &mut states);
                let err = states[n - 1] - row[n];
                sum += err * err;
                if epoch < c.epochs {
                    backward(&w, width, row, &states, err / count, &mut g);
                }
            }
            ensure!(
                sum.is_finite(),
                "Training diverged at epoch {epoch}. Reduce learning_rate"
            );
            if sum < loss {
                loss = sum;
                best.copy_from_slice(&w);
                step = epoch;
            }
            if epoch == c.epochs {
                break;
            }
            // Adam with bias correction and component-wise clipping.
            b1 *= 0.9;
            b2 *= 0.999;
            for j in 0..w.len() {
                ensure!(g[j].is_finite(), "Invalid gradient at epoch {epoch}");
                let d = g[j].clamp(-5., 5.);
                m[j] = 0.9 * m[j] + 0.1 * d;
                v[j] = 0.999 * v[j] + 0.001 * d * d;
                w[j] -= c.learning_rate * (m[j] / (1. - b1)) / ((v[j] / (1. - b2)).sqrt() + 1e-8);
            }
        }
        Ok(Self {
            version: 1,
            parameters: c.parameters.clone(),
            target: c.target.clone(),
            hidden: c.hidden,
            epochs: c.epochs,
            learning_rate: c.learning_rate,
            seed,
            best_epoch: step,
            train_rmse: (loss / count).sqrt() * scale[n],
            mean,
            scale,
            weights: best,
        })
    }

    pub(crate) fn predict(&self, c: &Config, x: Vec<f64>) -> Result<(f64, Vec<f64>)> {
        self.predict_schema(&c.parameters, &c.target, x)
    }
    pub fn predict_schema(
        &self,
        parameters: &[String],
        target: &str,
        mut x: Vec<f64>,
    ) -> Result<(f64, Vec<f64>)> {
        let n = parameters.len();
        ensure!(
            self.version == 1 && self.parameters == parameters && self.target == target,
            "Incompatible chain. Use a separate models directory for each schema"
        );
        ensure!(
            (1..=4096).contains(&self.hidden)
                && n >= 2
                && x.len() == n
                && x.iter().all(|v| v.is_finite())
                && self.mean.iter().all(|v| v.is_finite())
                && self.mean.len() == n + 1
                && self.scale.len() == n + 1
                && self.scale.iter().all(|s| s.is_finite() && *s > 0.),
            "Invalid model dimensions or scales"
        );
        let width = 3 + 4 * self.hidden;
        ensure!(
            width.checked_mul(n - 1) == Some(self.weights.len())
                && self.weights.iter().all(|v| v.is_finite()),
            "Incomplete or invalid model"
        );
        for (j, z) in x.iter_mut().enumerate() {
            *z = (*z - self.mean[j]) / self.scale[j];
        }
        let mut s = vec![0.; n];
        forward(&self.weights, width, &x, &mut s);
        let y = s[n - 1] * self.scale[n] + self.mean[n];
        ensure!(
            y.is_finite() && s.iter().all(|z| z.is_finite()),
            "Nonfinite prediction"
        );
        Ok((y, s[1..].to_vec()))
    }
}

#[test]
fn gradient_matches_finite_differences() {
    let mut w: Vec<_> = (0..14).map(|i| i as f64 * 0.05 - 0.3).collect();
    let x = [0.4, -0.1, 0.7];
    let mut s = [0.; 3];
    let mut g = [0.; 14];
    forward(&w, 7, &x, &mut s);
    backward(&w, 7, &x, &s, 1., &mut g);
    for j in 0..14 {
        w[j] += 1e-6;
        forward(&w, 7, &x, &mut s);
        let hi = s[2];
        w[j] -= 2e-6;
        forward(&w, 7, &x, &mut s);
        w[j] += 1e-6;
        assert!(((hi - s[2]) / 2e-6 - g[j]).abs() < 1e-7);
    }
}
