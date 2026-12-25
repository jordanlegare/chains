//! Bounded online correction shared by scalar regression and pump outputs.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Growth {
    pub window: usize,
    pub capacity: usize,
    pub rate: f64,
    pub grow_rmse: f64,
    pub min_gain: f64,
    pub patience: usize,
}
impl Default for Growth {
    fn default() -> Self {
        Self {
            window: 32,
            capacity: 16,
            rate: 0.12,
            grow_rmse: 0.12,
            min_gain: 0.001,
            patience: 3,
        }
    }
}
impl Growth {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (4..=100000).contains(&self.window)
                && (1..=512).contains(&self.capacity)
                && (0.00001..=1.).contains(&self.rate)
                && (0.000001..=100.).contains(&self.grow_rmse)
                && (1e-12..=100.).contains(&self.min_gain)
                && (1..=10000).contains(&self.patience),
            "Invalid growth thresholds, window, capacity or rate"
        );
        Ok(())
    }
}

// A candidate is identified by its input and one of three tanh offsets.
const OFFSETS: [f64; 3] = [0., -1., 1.];
fn activation(id: usize, x: &[f64]) -> f64 {
    (x[id / 3] - OFFSETS[id % 3]).tanh()
}

#[derive(Clone, Serialize, Deserialize)]
struct Unit {
    id: usize,
    weight: f64,
    removal_cost: f64,
    stale: usize,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Layer {
    bias: f64,
    units: Vec<Unit>,
    // Sum of activation, squared activation and activation times residual.
    probes: Vec<[f64; 3]>,
    sum: f64,
    squares: f64,
    count: usize,
    pub samples: u64,
    pub added: u64,
    pub retired: u64,
    pub last_rmse: Option<f64>,
}
impl Layer {
    pub fn new(inputs: usize) -> Self {
        Self {
            bias: 0.,
            units: Vec::new(),
            probes: vec![[0.; 3]; inputs * 3],
            sum: 0.,
            squares: 0.,
            count: 0,
            samples: 0,
            added: 0,
            retired: 0,
            last_rmse: None,
        }
    }
    pub fn validate(&self, inputs: usize, c: &Growth) -> Result<()> {
        ensure!(
            self.probes.len() == inputs * 3
                && self.units.len() <= c.capacity
                && self.count < c.window
                && self.units.iter().enumerate().all(|(i, u)| u.id < inputs * 3
                    && u.stale < c.patience
                    && u.weight.abs() <= 10.
                    && !self.units[..i].iter().any(|v| v.id / 3 == u.id / 3))
                && self.bias.abs() <= 100.
                && self.samples < u64::MAX
                && self.added <= self.samples
                && self.added.checked_sub(self.retired) == Some(self.units.len() as u64),
            "Invalid adaptive checkpoint dimensions or counters"
        );
        Ok(())
    }
    pub fn neurons<'a>(
        &'a self,
        names: &'a [&'a str],
    ) -> impl Iterator<Item = (&'a str, f64)> + 'a {
        self.units
            .iter()
            .map(|u| (names[u.id / 3], OFFSETS[u.id % 3]))
    }
    pub fn predict(&self, x: &[f64]) -> f64 {
        self.units
            .iter()
            .fold(self.bias, |y, u| y + activation(u.id, x) * u.weight)
    }
    // Backfill each new candidate as if earlier missing values were centered.
    // This preserves partial windows even if new sensors arrive every tick.
    pub fn extend_inputs(&mut self, inputs: usize) {
        assert!(inputs * OFFSETS.len() >= self.probes.len());
        let n = self.count as f64;
        while self.probes.len() < inputs * OFFSETS.len() {
            for offset in OFFSETS {
                let h = (-offset).tanh();
                self.probes.push([n * h, n * h * h, self.sum * h]);
            }
        }
    }
    pub fn reset_window(&mut self) {
        self.count = 0;
        self.sum = 0.;
        self.squares = 0.;
        self.probes.fill([0.; 3]);
        for u in &mut self.units {
            u.removal_cost = 0.;
        }
    }
    // Residual is the observed target minus the complete pre-update prediction.
    pub fn learn(&mut self, x: &[f64], error: f64, c: &Growth) -> bool {
        self.samples += 1;
        self.count += 1;
        self.squares += error * error;
        let e = error.clamp(-10., 10.);
        self.sum += e;
        for (id, p) in self.probes.iter_mut().enumerate() {
            let h = activation(id, x);
            p[0] += h;
            p[1] += h * h;
            p[2] += h * e;
        }
        let norm = 1.
            + self
                .units
                .iter()
                .map(|u| activation(u.id, x).powi(2))
                .sum::<f64>();
        let step = c.rate * e / norm;
        self.bias = (self.bias + step).clamp(-100., 100.);
        for u in &mut self.units {
            let h = activation(u.id, x);
            let contribution = h * u.weight;
            u.removal_cost += (e + contribution).powi(2) - e * e;
            u.weight = (u.weight + step * h).clamp(-10., 10.);
        }
        if self.count < c.window {
            return false;
        }
        let n = self.count as f64;
        let rmse = (self.squares / n).sqrt();
        self.last_rmse = Some(rmse);
        let before = self.units.len();
        self.units.retain_mut(|u| {
            u.stale = if u.removal_cost / n < c.min_gain * 0.25 {
                u.stale + 1
            } else {
                0
            };
            u.stale < c.patience
        });
        self.retired += (before - self.units.len()) as u64;
        let mut changed = before != self.units.len();
        if rmse > c.grow_rmse && self.units.len() < c.capacity {
            // Center activations so a constant sensor cannot win on bias alone.
            let mut best = None;
            let mut gain = c.min_gain;
            for (id, &[sum, sq, cross]) in self.probes.iter().enumerate() {
                // Avoid competing, correlated offsets for the same sensor.
                if self.units.iter().any(|u| u.id / 3 == id / 3) {
                    continue;
                }
                let variance = sq / n - (sum / n).powi(2);
                let cov = cross / n - sum / n * self.sum / n;
                let weight = (cov / (variance.max(0.) + 0.001)).clamp(-2., 2.);
                let improvement = 2. * weight * cov - weight * weight * variance;
                if variance > 1e-6 && improvement > gain {
                    gain = improvement;
                    best = Some((id, weight, sum / n));
                }
            }
            if let Some((id, weight, mean)) = best {
                self.bias = (self.bias - weight * mean).clamp(-100., 100.);
                self.units.push(Unit {
                    id,
                    weight,
                    removal_cost: 0.,
                    stale: 0,
                });
                self.added += 1;
                changed = true;
            }
        }
        self.reset_window();
        changed
    }
}
