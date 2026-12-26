//! A causal inspection observer. No scenario or plant truth enters this module.
use super::{interval_request, History, Reading, VecDeque};

pub(super) const LIMITS: [f64; 6] = [0.965, 0.948, 0.959, 0.92, 0.952, 0.96];

#[derive(Default, PartialEq, Clone, Copy)]
pub(super) enum Revision {
    #[default]
    Initial,
    Joint,
    Integrated,
}
#[derive(Default)]
pub(super) struct Adaptive {
    revision: Revision,
    family: usize,
    scale: Option<f64>,
    errors: VecDeque<f64>,
    q: f64,
    gaps: usize,
    load: f64,
    seen: usize,
    previous: Option<(f64, f64)>,
    growth: f64,
    gap_start: Option<u64>,
    period: Option<u64>,
    missing: u64,
    clock: u64,
    extreme: usize,
    acceleration: f64,
    recent: f64,
}

impl Adaptive {
    pub(super) fn new(revision: Revision, family: usize) -> Self {
        Self {
            revision,
            family,
            ..Self::default()
        }
    }
    pub(super) fn radius(&self, floor: f64) -> f64 {
        self.q.max(floor * 1.15)
    }
    pub(super) fn predict(&self, neural: f64) -> f64 {
        let factor = self.scale.unwrap_or(1.);
        if (factor - 1.).abs() <= 0.085 {
            neural
        } else {
            neural * factor
        }
    }
    fn observe(&mut self, r: &Reading) {
        self.clock += 1;
        if r.age == 1 {
            self.gaps = 0;
            self.load = 0.;
            self.seen = 0;
            self.extreme = 0;
            self.previous = None;
            self.recent = 0.;
        }
        if let Some([u, _, _]) = r.inputs {
            self.extreme += usize::from(!(0.25..=0.95).contains(&u));
            self.load += u;
            self.seen += 1;
            if self.missing >= 5 {
                let start = self.clock - self.missing;
                self.period = self.gap_start.map(|last| start - last);
                self.gap_start = Some(start);
            }
            self.missing = 0;
        } else {
            self.gaps += 1;
            self.missing += 1;
        }
    }
    fn update(&mut self, w: f64, base: f64, pred: f64) {
        // A saturated label can be a sudden failure. Include it in scoring
        // but do not learn a persistent forecast error from its magnitude.
        if w >= 0.98 {
            self.previous = None;
            return;
        }
        self.errors.push_back((pred - w).abs());
        if self.errors.len() > 32 {
            self.errors.pop_front();
        }
        let mut sorted = self.errors.clone();
        sorted.make_contiguous().sort_by(f64::total_cmp);
        self.q = (1.22 * sorted[(sorted.len() * 95 / 100).min(sorted.len() - 1)]).min(0.45);
        if let Some((last, old)) = self.previous {
            if base - old > 0.04 {
                let ratio = ((w - last) / (base - old)).clamp(0.3, 2.);
                self.recent = ratio - 1.;
                self.growth = 0.7 * self.growth + 0.3 * (ratio - 1.);
                if base > 0.48 {
                    self.acceleration = 0.7 * self.acceleration + 0.3 * (ratio - w / base);
                }
            }
        }
        self.previous = Some((w, base));
        if base > 0.18 {
            let ratio = (w / base).clamp(0.6, 2.);
            let old = self.scale.unwrap_or(ratio);
            self.scale = Some(old + 0.55 * (ratio - old));
        }
    }
    pub(super) fn decide(
        &mut self,
        r: &Reading,
        h: &History,
        neural: f64,
        band: f64,
        limit: f64,
        interval: bool,
    ) -> Option<f64> {
        let pred = self.predict(neural);
        self.observe(r);
        let high = self.seen > 6 && self.load / self.seen as f64 > 0.8;
        let factor = self.scale.unwrap_or(1.);
        let rate = h.last * r.age as f64 / h.age.max(1) as f64;
        let elevated = ((factor - 1.05) / 0.2).clamp(0., 1.);
        let sustained = self.growth > 0.075 && factor > 1.07;
        let rising = self.recent > 0.15 && self.growth > 0.04 && factor > 1.025;
        let erratic = band > 0.055 && !sustained && !high;
        let mut decision = neural;
        if high || sustained || rising || factor > 1.25 {
            decision = decision.max(pred).max(rate);
        }
        if h.age >= 24
            && h.last > 0.5
            && rate > neural + 0.055
            && (self.growth > 0.08 && !erratic || sustained)
        {
            decision = decision.max(rate + 0.025);
        }
        let margin = if self.extreme > self.seen / 2 {
            0.022
        } else if high {
            0.004
        } else if self.gaps >= 6 {
            0.006
        } else {
            0.
        };
        let reserve = if self.acceleration > 0.075 && (sustained || rising) {
            (0.78 * self.acceleration).min(0.15)
        } else if rising && !sustained {
            0.035
        } else if sustained {
            0.025 * elevated
        } else {
            0.
        };
        let imminent = self
            .gap_start
            .zip(self.period)
            .is_some_and(|(start, period)| {
                (start + period).saturating_sub(self.clock) <= 2 && self.clock < start + period
            });
        if imminent && neural > 0.6 {
            decision += 0.23;
        }
        if self.revision == Revision::Integrated {
            // A wide band extends the planning horizon. The point-only
            // ablation uses the same horizon and removes only suppression.
            let typical = [0.0225, 0.0216, 0.0235, 0.023, 0.0258, 0.0225][self.family];
            let lead = typical + 1.06 * (band - typical).max(0.);
            let gap = if self.family == 4 {
                0.0015 * self.gaps.min(6) as f64
            } else {
                0.
            };
            let acceleration = if sustained || rising || high || imminent {
                0.013 + 0.18 * band
            } else {
                0.
            };
            decision += lead + gap + reserve + acceleration + margin;
            if neural < 0.67 && self.growth < 0.26 && !high {
                decision = neural;
            }
        } else if self.revision == Revision::Joint {
            let dispersion = (band - 0.03).max(0.);
            let lead = if sustained || high || rising || imminent {
                0.035 + 1.22 * dispersion
            } else {
                // Advance the horizon by the typical M16 inspection error.
                // Use a longer horizon only after observing larger errors.
                0.022 + 1.07 * dispersion
            };
            decision += reserve + lead + margin;
            if neural < 0.67 && self.growth < 0.26 && !high {
                decision = neural;
            }
        } else {
            // Advance the planning horizon under elevated residual dispersion.
            decision += reserve
                + margin
                + 0.025
                + 1.05 * (band - 0.025).clamp(0., 0.1)
                + (band - 0.125).max(0.);

            if neural < 0.65 && self.growth < 0.24 && !high {
                decision = neural;
            }
        }
        if let Some(w) = r.inspection {
            self.update(w, neural, pred);
        }
        if interval && interval_request(decision, band, limit).is_none() {
            None
        } else {
            Some(decision)
        }
    }
}

// Reconstruct a smoothed normalized response from demand, previous
// estimated wear and the published M4 time constants. No plant state.
#[derive(Default)]
pub(super) struct Stress {
    response: f64,
    prior: f64,
    features: [f64; 10],
}
impl Stress {
    fn update(&mut self, i: usize, r: &Reading, nominal: f64) {
        if r.age == 1 {
            self.features = [0.; 10];
            self.prior = 0.;
        }
        let prior = self.response;
        let u = r.inputs.map_or(0.6, |x| x[0]);
        let tau: f64 = [1.5, 2., 8., 1., 1.2, 3.][i];
        self.response += (u * (1. - 0.35 * self.prior) - prior) * (1. - (-1. / tau).exp());
        self.prior = nominal;
        let y = self.response;
        let gap = if r.inputs.is_none() { 1. } else { 0. };
        for (x, z) in self.features.iter_mut().zip([
            1.,
            y,
            y * y,
            y.sqrt(),
            (u - y).abs(),
            (prior - y).abs(),
            u * u * u,
            gap,
            gap * y,
            u,
        ]) {
            *x += z / 96.;
        }
    }
    pub(super) fn estimate(&mut self, i: usize, r: &Reading, neural: f64) -> f64 {
        self.update(i, r, neural);
        self.features
            .iter()
            .zip(WEIGHTS[i])
            .map(|(x, w)| x * w)
            .sum()
    }
}
include!("stress_weights.rs");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{exposure, plant, study::Frozen, Plant, OUTPUT};

    #[test]
    fn reproduce_stress_fit() -> anyhow::Result<()> {
        let f: Frozen =
            serde_json::from_str(include_str!("../../../../reports/cycle/frozen.json"))?;
        let mut data: [Vec<_>; 6] = std::array::from_fn(|_| vec![]);
        for seed in 21600..21664 {
            let loads = plant::workloads(seed, OUTPUT);
            for (i, samples) in data.iter_mut().enumerate() {
                let mut plant = Plant::default();
                let mut h = History::default();
                let mut stress = Stress::default();
                for load in &loads {
                    let (r, t) = plant.step(i, load);
                    let (x, raw) = h.features(&r, &f.weights[i]);
                    stress.update(i, &r, raw + f.nets[i].correction(x));
                    if let Some(w) = r.inspection {
                        samples.push((stress.features, w));
                    }
                    if t.failed || r.age >= 96 {
                        plant.service();
                    }
                }
            }
        }
        let fit = data.map(|d| exposure::fit(&d));

        for (x, y) in fit.iter().flatten().zip(WEIGHTS.iter().flatten()) {
            assert!((x - y).abs() < 1e-8);
        }
        Ok(())
    }
}

#[cfg(test)]
mod decision_tests {
    use super::*;
    use crate::study::request;

    #[test]
    fn scoring_precedes_adaptation_and_service_clears_cycle_state() {
        let mut a = Adaptive::default();
        let before = a.predict(0.4);
        a.update(0.6, 0.4, before);
        assert_eq!(before, 0.4);
        assert!((a.predict(0.4) - 0.6).abs() < 1e-12);
        let band = a.radius(0.02);
        a.update(1., 0.3, 0.45);
        assert_eq!(band, a.radius(0.02));
        a.update(0.6, 0.4, 0.6);
        a.observe(&Reading {
            age: 1,
            inputs: None,
            inspection: None,
        });
        assert!(a.previous.is_none() && a.scale.is_some());
    }

    #[test]
    fn spanning_band_suppresses_only_discretionary_requests() {
        let mut r = Reading {
            age: 60,
            inputs: Some([0.5, 0.5, 0.625]),
            inspection: None,
        };
        let h = History {
            last: 0.7,
            age: 48,
            ..History::default()
        };
        let action =
            |r: &Reading, interval| Adaptive::default().decide(r, &h, 0.94, 0.025, 0.96, interval);
        assert!(request(&r, h.last, 0.96, action(&r, false)));
        assert_eq!(action(&r, true), None);
        assert!(!request(&r, h.last, 0.96, action(&r, true)));
        r.inspection = Some(0.97);
        assert!(request(&r, 0.97, 0.96, action(&r, true)));
        r.inputs = None;
        assert!(!request(&r, 0.97, 0.96, action(&r, true)));
    }
}
