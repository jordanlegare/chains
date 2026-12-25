use super::*;

const SUBSETS: usize = 1 << (N - 1);
pub(super) const NAMES: [&str; N] = [
    "bias",
    "temperature",
    "vibration",
    "wear",
    "power",
    "cooling",
    "oil",
    "power_oil",
    "excess_heat",
];

// All 256 subsets share readout weights. Score each correction with the
// weights frozen at prediction time, before fitting that target.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Selection {
    loss: Vec<f64>,
    samples: usize,
    pub switches: usize,
}
impl Selection {
    pub fn validate(&self, c: &Config) -> Result<()> {
        ensure!(
            self.loss.len() == SUBSETS && self.samples < c.window,
            "Invalid feature selection state"
        );
        Ok(())
    }
    pub fn new() -> Self {
        Self {
            loss: vec![0.; SUBSETS],
            samples: 0,
            switches: 0,
        }
    }
    pub fn reset(&mut self) {
        self.loss.fill(0.);
        self.samples = 0;
    }
    pub fn score(
        &mut self,
        base_error: State,
        contributions: [Features; 3],
        current: [bool; N],
        cfg: &Config,
    ) -> [bool; N] {
        for (error, row) in base_error.into_iter().zip(contributions) {
            let mut residual = [0.; SUBSETS];
            residual[0] = error - row[0];
            for mask in 1..SUBSETS {
                residual[mask] =
                    residual[mask & (mask - 1)] - row[1 + mask.trailing_zeros() as usize];
            }
            for (loss, r) in self.loss.iter_mut().zip(residual) {
                *loss += r * r;
            }
        }
        self.samples += 1;
        if self.samples < cfg.window {
            return current;
        }
        let old = current[1..]
            .iter()
            .rev()
            .fold(0usize, |bits, on| (bits << 1) | usize::from(*on));
        let cost = |mask: usize| {
            self.loss[mask] / self.samples as f64 + cfg.feature_cost * mask.count_ones() as f64
        };
        let best = (0..SUBSETS)
            .min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
            .unwrap();
        let change = cost(best) + cfg.switch_margin < cost(old);
        self.reset();
        if !change {
            return current;
        }
        self.switches += 1;
        from_fn(|i| i == 0 || best & (1 << (i - 1)) != 0)
    }
}

pub(super) fn units(x: State) -> State {
    [60. * x[0], 8. * x[1], x[2]]
}
pub(super) fn rmse(sums: State, n: usize) -> State {
    units(sums.map(|x| (x / n.max(1) as f64).sqrt()))
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub(super) struct Monitor {
    errors: State,
    samples: usize,
    good: usize,
    pub stable: bool,
    pub last: Option<State>,
    pub drops: usize,
}
impl Monitor {
    pub fn validate(&self, c: &Config) -> Result<()> {
        ensure!(
            self.samples < c.window && self.stable == (self.good >= c.stable_windows),
            "Invalid stability state"
        );
        Ok(())
    }
    pub fn reset(&mut self) {
        self.drops += usize::from(self.stable);
        *self = Self {
            drops: self.drops,
            ..Default::default()
        };
    }
    // Only realized, one-step-ahead forecasts count. No future plant state.
    pub fn observe(&mut self, predicted: State, actual: State, cfg: &Config) {
        let error = from_fn(|j| predicted[j] - actual[j]);
        if units(error)
            .iter()
            .zip(cfg.max_rmse)
            .any(|(v, b)| v.abs() > 3. * b)
        {
            self.reset();
            return;
        }
        for (sum, diff) in self.errors.iter_mut().zip(error) {
            *sum += diff * diff;
        }
        self.samples += 1;
        if self.samples == cfg.window {
            let metrics = rmse(self.errors, self.samples);
            if metrics.into_iter().zip(cfg.max_rmse).all(|(e, b)| e <= b) {
                self.good += 1;
            } else {
                self.reset();
            }
            self.last = Some(metrics);
            self.errors = [0.; 3];
            self.samples = 0;
            self.stable = self.good >= cfg.stable_windows;
        }
    }
}
