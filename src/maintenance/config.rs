use super::*;
use serde::Deserialize;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fault {
    start: usize,
    duration: usize,
    #[serde(default)]
    ramp: usize,
    // Additional thermal and vibration forcing, plus wear per hour.
    effect: State,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Config {
    pub asset: String,
    pub growth: Option<Growth>,
    pub hours: usize,
    pub seed: u64,
    pub window: usize,
    pub stable_windows: usize,
    pub max_rmse: State,
    pub feature_cost: f64,
    pub switch_margin: f64,
    pub learning_rate: f64,
    pub forgetting: f64,
    pub service_at: f64,
    pub slew: f64,
    pub noise: f64,
    pub period: usize,
    faults: Vec<Fault>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            asset: "pump".into(),
            growth: None,
            hours: 720,
            seed: 42,
            window: 12,
            stable_windows: 2,
            max_rmse: [1.2, 0.22, 0.0008],
            feature_cost: 0.000002,
            switch_margin: 0.00005,
            learning_rate: 0.35,
            forgetting: 0.995,
            service_at: 0.9,
            slew: 0.1,
            noise: 1.,
            period: 180,
            faults: vec![Fault {
                start: 65,
                duration: 35,
                ramp: 0,
                effect: [0.24, 0.24, 0.00072],
            }],
        }
    }
}
impl Config {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.asset.trim().is_empty(), "Missing asset ID");
        if let Some(c) = &self.growth {
            c.validate()?;
        }
        ensure!(
            self.hours > 0 && self.period > 0 && self.window >= 2 && self.stable_windows > 0,
            "Invalid run length, period or stability window"
        );
        ensure!(
            self.max_rmse.iter().all(|x| x.is_finite() && *x > 0.),
            "RMSE bounds must be finite and positive"
        );
        ensure!(
            (0.0..=1.).contains(&self.feature_cost)
                && (0.0..=1.).contains(&self.switch_margin)
                && (0.001..=1.).contains(&self.learning_rate)
                && (0.95..=1.).contains(&self.forgetting),
            "Invalid learning parameters"
        );
        ensure!(
            (0.5..=1.).contains(&self.service_at)
                && (0.001..=0.1).contains(&self.slew)
                && (0.0..=5.).contains(&self.noise),
            "Invalid service threshold, movement limit or noise"
        );
        for f in &self.faults {
            ensure!(
                f.start < self.period
                    && f.duration > 0
                    && f.duration <= self.period - f.start
                    && f.ramp <= f.duration,
                "Invalid fault timing"
            );
            ensure!(
                (0.0..=1.).contains(&f.effect[0])
                    && (0.0..=1.).contains(&f.effect[1])
                    && (0.0..=0.2).contains(&f.effect[2]),
                "Invalid fault magnitude"
            );
        }
        Ok(())
    }
    pub fn disturbance(&self, hour: usize) -> State {
        let t = hour % self.period;
        let mut sum = [0.; 3];
        for f in &self.faults {
            if (f.start..f.start + f.duration).contains(&t) {
                let fraction = ((t - f.start + 1) as f64 / f.ramp.max(1) as f64).min(1.);
                for (value, extra) in sum.iter_mut().zip(f.effect) {
                    *value += fraction * extra;
                }
            }
        }
        sum
    }
}
