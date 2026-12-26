//! Experimental two-step vector chain. No dependency on the portable model format.
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde_json::{json, Value};

const WIDTH: usize = 4;
type Window = [[f64; 3]; 2];
type State = [f64; WIDTH];
// Each stage shares input weights, recurrent weights, bias and readout.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Chain {
    weights: [[f64; 3 + WIDTH + 2]; WIDTH],
    width: usize,
}
impl Chain {
    pub(super) fn valid_width(&self) -> bool {
        (1..=WIDTH).contains(&self.width)
    }
    pub(super) fn residual(samples: &[(Window, f64)]) -> Self {
        let mut net = Self::new(555);
        net.width = WIDTH;
        net.fit(samples);
        net
    }
    pub(super) fn correction(&self, x: Window) -> f64 {
        ((self.forward(x).0 - 0.5) / 8.).clamp(-0.03, 0.03)
    }
    fn new(seed: u64) -> Self {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        Self {
            width: 1,
            weights: std::array::from_fn(|_| std::array::from_fn(|_| rng.gen_range(-0.3..0.3))),
        }
    }
    fn stage(&self, x: &[f64; 3], prev: State) -> State {
        let mut h = [0.; WIDTH];
        for (i, v) in h.iter_mut().enumerate().take(self.width) {
            let w = self.weights[i];
            *v = (w[7]
                + x.iter()
                    .chain(&prev)
                    .zip(w)
                    .map(|(a, b)| a * b)
                    .sum::<f64>())
            .tanh();
        }
        h
    }
    fn forward(&self, x: Window) -> (f64, State, State) {
        let a = self.stage(&x[0], [0.; WIDTH]);
        let b = self.stage(&x[1], a);
        (
            0.5 + b
                .iter()
                .zip(self.weights)
                .map(|(v, w)| v * w[8])
                .sum::<f64>(),
            a,
            b,
        )
    }
    fn gradient(&self, x: Window, y: f64) -> [[f64; 9]; WIDTH] {
        let (p, a, b) = self.forward(x);
        let mut g = [[0.; 9]; WIDTH];
        let mut back = [0.; WIDTH];
        for i in 0..self.width {
            g[i][8] = (p - y) * b[i];
            let d = (p - y) * self.weights[i][8] * (1. - b[i] * b[i]);
            for (j, v) in x[1].iter().chain(&a).enumerate() {
                g[i][j] = v * d;
            }
            g[i][7] = d;
            for (j, v) in back.iter_mut().enumerate() {
                *v += d * self.weights[i][3 + j];
            }
        }
        for i in 0..self.width {
            let d = back[i] * (1. - a[i] * a[i]);
            for j in 0..3 {
                g[i][j] += d * x[0][j];
            }
            g[i][7] += d;
        }
        g
    }
    fn fit(&mut self, data: &[(Window, f64)]) {
        for _ in 0..30 {
            for &(x, y) in data {
                let gradient = self.gradient(x, y);
                for (row, grad) in self.weights.iter_mut().zip(gradient) {
                    for (w, d) in row.iter_mut().zip(grad) {
                        *w -= 0.015 * d;
                    }
                }
            }
        }
    }
    fn errors(&self, data: &[(Window, f64)]) -> Vec<f64> {
        data.iter()
            .map(|&(x, y)| (self.forward(x).0 - y).abs())
            .collect()
    }
    fn mae(&self, data: &[(Window, f64)]) -> f64 {
        self.errors(data).iter().sum::<f64>() / data.len() as f64
    }
    fn select(&mut self, candidate: Self, val: &[(Window, f64)]) -> bool {
        if candidate.width <= WIDTH && candidate.mae(val) + 0.001 < self.mae(val) {
            *self = candidate;
            true
        } else {
            false
        }
    }
}

pub fn evaluate(seed: u64, rows: &[(Option<[f64; 3]>, Option<f64>)]) -> Value {
    // Last input is strictly earlier than target. Purge windows across splits.
    let windows = |slice: &[(Option<[f64; 3]>, Option<f64>)]| {
        slice
            .windows(3)
            .filter_map(|w| Some(([w[0].0?, w[1].0?], w[2].1?)))
            .collect::<Vec<_>>()
    };
    let n = rows.len() / 5;
    let train = windows(&rows[..2 * n]);
    let val = windows(&rows[2 * n..3 * n]);
    let cal = windows(&rows[3 * n..4 * n]);
    let test = windows(&rows[4 * n..]);
    let mut best = Chain::new(seed);
    best.fit(&train);
    let ablated = best.clone();
    let mut accepted = vec![];
    for width in 2..=WIDTH {
        // Refit from the same initialization for equal epoch budgets.
        let mut candidate = Chain::new(seed);
        candidate.width = width;
        candidate.fit(&train);
        accepted.push(best.select(candidate, &val));
    }
    let mut residuals = best.errors(&cal);
    residuals.sort_by(f64::total_cmp);
    let radius = residuals[((residuals.len() + 1) * 9).div_ceil(10) - 1];
    let errors = best.errors(&test);
    let abstain = test
        .iter()
        .filter(|&&(x, _)| (best.forward(x).0 - 0.7).abs() <= radius)
        .count();
    json!({"seed":seed,"width":best.width,"accepted":accepted,"model_bytes":std::mem::size_of::<Chain>(),
        "test_count":test.len(),"mae":best.mae(&test),"width_one_mae":ablated.mae(&test),
        "interval_radius":radius,"coverage":errors.iter().filter(|&&e|e<=radius).count() as f64/test.len() as f64,
        "abstentions":abstain})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn future_labels_cannot_change_fit_or_interval() {
        let mut rows = (0..500)
            .map(|i| {
                let v = (i % 25) as f64 / 25.;
                (Some([v, v, v]), Some(v))
            })
            .collect::<Vec<_>>();
        let a = evaluate(10, &rows);
        assert!(a["mae"].as_f64().unwrap() < 0.15);
        for row in &mut rows[400..] {
            row.1 = Some(1.);
        }
        let b = evaluate(10, &rows);
        for key in ["accepted", "interval_radius", "abstentions"] {
            assert_eq!(a[key], b[key]);
        }
        assert_ne!(a["mae"], b["mae"]);
    }
    #[test]
    fn gradients_and_rollback() {
        let mut m = Chain::new(8);
        m.width = WIDTH;
        let x = [[0.2, 0.1, 0.8], [0.4, 0.3, 0.2]];
        let g = m.gradient(x, 0.6);
        for i in 0..WIDTH {
            for j in 0..9 {
                let loss = |delta: f64| {
                    let mut c = m.clone();
                    c.weights[i][j] += delta;
                    (c.forward(x).0 - 0.6).powi(2) / 2.
                };
                assert!(((loss(1e-6) - loss(-1e-6)) / 2e-6 - g[i][j]).abs() < 1e-8);
            }
        }
        let before = m.clone();
        let mut bad = m.clone();
        bad.weights[0][8] = 100.;
        assert!(!m.select(bad, &[(x, before.forward(x).0)]));
        assert_eq!(m, before);
        assert!(std::mem::size_of::<Chain>() <= 320);
    }
}
