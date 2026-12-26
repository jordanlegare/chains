//! Synthetic reduced-order balances. A tick represents one operating hour.
use anyhow::{ensure, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;

pub const CONTROLS: [&str; 6] = ["pump", "filter", "chiller", "servo", "ups", "sensor"];
pub const UNITS: [&str; 6] = ["rad/s", "kPa", "degC", "m", "V", "mA"];
const SPAN: [f64; 6] = [300., 500., 80., 2., 48., 16.];
const ZERO: [f64; 6] = [0., 0., 20., 0., 0., 4.];
const TAU_H: [f64; 6] = [1.5, 2., 8., 1., 1.2, 3.];

// Parent indices must precede children. This excludes cycles and self edges.
fn propagate(mut failed: [bool; 6], parents: [Option<usize>; 6]) -> Result<[bool; 6]> {
    for (i, parent) in parents.into_iter().enumerate() {
        if let Some(p) = parent {
            ensure!(p < i, "invalid dependency");
            failed[i] |= failed[p];
        }
    }
    Ok(failed)
}
pub struct Load {
    demand: f64,
    damage: f64,
    nonlinear: bool,
    fouling: bool,
    shock: [bool; 6],
    missing: [bool; 6],
    noise: [f64; 6],
}
pub fn workloads(seed: u64, n: usize) -> Vec<Load> {
    let stream = |id| {
        let mut r = ChaCha12Rng::seed_from_u64(seed);
        r.set_stream(id);
        r
    };
    let (mut demand, mut faults, mut gaps, mut noise) =
        (stream(1), stream(2), stream(3), stream(4));
    (0..n)
        .map(|_| Load {
            damage: 1.,
            nonlinear: false,
            fouling: false,
            demand: demand.gen_range(0.25..0.95),
            shock: propagate(
                std::array::from_fn(|_| faults.gen_bool(0.006)),
                [None, Some(0), Some(1), None, Some(3), Some(4)],
            )
            .unwrap(),
            missing: std::array::from_fn(|_| gaps.gen_bool(0.05)),
            noise: std::array::from_fn(|_| noise.gen_range(-0.02..0.02)),
        })
        .collect()
}
#[derive(Default)]
pub struct Plant {
    state: f64,
    wear: f64,
    age: u64,
}
pub struct Reading {
    pub age: u64,
    pub inputs: Option<[f64; 3]>,
    pub inspection: Option<f64>,
}
pub struct Truth {
    pub wear: f64,
    pub failed: bool,
}

pub(super) fn integrate(i: usize, mut state: f64, demand: f64, steps: usize) -> f64 {
    // Linear drag, resistive outflow, Newton cooling, position servo,
    // RC charging and transducer lag, respectively.
    let target = ZERO[i] + SPAN[i] * demand;
    for _ in 0..steps {
        state += (target - state) / (steps as f64 * TAU_H[i]);
    }
    state.clamp(ZERO[i], ZERO[i] + SPAN[i])
}
impl Plant {
    pub fn step(&mut self, i: usize, load: &Load) -> (Reading, Truth) {
        self.age += 1;
        let u = load.demand;
        let old = self.state.max(ZERO[i]);
        self.state = integrate(i, old, u * (1. - 0.35 * self.wear), 8);
        let y = (self.state - ZERO[i]) / SPAN[i];
        let stress = match i {
            0 => y * y,
            1 => y.sqrt(),
            2 => (u - y).abs() + 0.4 * y,
            3 => (self.state - old).abs() / SPAN[i],
            4 => u * u * u,
            _ => 0.2 + (u - y).abs(),
        };
        self.wear = if load.shock[i] {
            1.
        } else {
            let multiplier = if load.fouling {
                1.0 + 0.8 * (1. - (-(self.age as f64) / 40.).exp())
            } else {
                1.
            } * load.damage
                * if load.nonlinear {
                    1. + self.wear * self.wear
                } else {
                    1.
                };
            (self.wear + 0.005 * multiplier + 0.018 * stress * multiplier).min(1.)
        };
        let available = !load.missing[i];
        (
            Reading {
                age: self.age,
                inputs: available.then_some([u, y + load.noise[i], self.age as f64 / 96.]),
                inspection: (available && self.age.is_multiple_of(12))
                    .then(|| (self.wear + load.noise[i]).clamp(0., 1.)),
            },
            Truth {
                wear: self.wear,
                failed: self.wear >= 1.,
            },
        )
    }
    pub fn service(&mut self) {
        self.age = 0;
        self.wear = 0.;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn convergence() {
        for i in 0..6 {
            let exact = ZERO[i] + SPAN[i] * (1. - (-1. / TAU_H[i]).exp());
            let error = |n| (integrate(i, ZERO[i], 1., n) - exact).abs() / SPAN[i];
            assert!(error(32) < error(8) && error(32) < 0.01);
            assert_eq!(
                integrate(i, ZERO[i], 2., 1),
                (ZERO[i] + 2. * SPAN[i] / TAU_H[i]).min(ZERO[i] + SPAN[i])
            );
        }
    }
    #[test]
    fn faults_and_gaps() {
        assert!(propagate([false; 6], [Some(0); 6]).is_err());
        let mut l = workloads(9, 1).pop().unwrap();
        l.shock = propagate(
            [true, false, false, false, false, false],
            [None, Some(0), Some(1), None, None, None],
        )
        .unwrap();
        l.missing = [true; 6];
        for i in 0..3 {
            let (r, t) = Plant {
                age: 11,
                ..Plant::default()
            }
            .step(i, &l);
            assert!(t.failed && r.inspection.is_none() && r.inputs.is_none());
        }
    }
}

pub fn scenario(seed: u64, name: &str, severity: usize) -> Vec<Load> {
    let mut loads = workloads(seed, super::OUTPUT);
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    rng.set_stream(5);
    for (h, l) in loads.iter_mut().enumerate() {
        let a = severity as f64;
        match name {
            "square" => l.demand = if h % 48 < 24 { 0.15 } else { 0.98 },
            "high" => l.demand = 0.9,
            "cycling" => {
                if h % 24 < 4 {
                    l.damage = 3.
                }
            }
            "nonlinear" => l.nonlinear = true,
            "step" if h >= 600 => l.damage = 1.5,
            "ramp" => l.damage = 1. + 0.5 * ((h as f64 - 300.) / 300.).clamp(0., 1.),
            _ => (),
        }
        for i in 0..6 {
            let active = |kind| name == kind || name == "combined";
            if active("noise") {
                l.noise[i] += a * rng.gen_range(-0.04..0.04);
            }
            if active("bias") {
                l.noise[i] += a * 0.03;
            }
            if active("drift") {
                l.noise[i] += a * 0.06 * h as f64 / (super::OUTPUT - 1) as f64;
            }
            if active("burst") && (h + i * 17) % 120 < severity * 8 {
                l.missing[i] = true;
            }
        }
    }
    loads
}

/// The onset is returned to the scorer separately, never inside a Reading.
pub fn reserved(seed: u64, name: &str) -> (Vec<Load>, usize, usize) {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    rng.set_stream(17);
    let onset = rng.gen_range(250..550);
    let mut loads = scenario(seed, name, if name == "drift" { 2 } else { 0 });
    let mut last = 0.55;
    for (h, l) in loads.iter_mut().enumerate() {
        match name {
            "abrupt" => l.damage = if h < onset { 1. } else { 1.5 },
            "gradual" => l.damage = 1. + 0.5 * (h.saturating_sub(onset) as f64 / 240.).min(1.),
            "creep" => {
                l.demand = 0.79 + 0.12 * (h as f64 / 8.).sin();
                l.damage = (0.55 * l.demand).exp();
            }
            "fouling" => {
                last = (last + rng.gen_range(-0.08f64..0.08)).clamp(0.32, 0.86);
                l.demand = last;
                l.fouling = true;
            }
            "fatigue" => {
                l.demand = 0.25 + 0.7 * (1. - ((h % 80) as f64 / 40. - 1.).abs());
                l.damage = 1.25 + 0.6 * l.demand.powi(2);
            }
            "transient" => {
                if h % 6 == 0 {
                    last = rng.gen_range(0.15..0.98);
                }
                l.demand = last;
                l.damage = 1.35;
            }
            _ => (),
        }
    }
    if name == "transient" {
        let mut previous = 0.55;
        for l in &mut loads {
            l.damage += 2. * (l.demand - previous).abs();
            previous = l.demand;
        }
    }
    (
        loads,
        onset,
        onset + if name == "gradual" { 240 } else { 0 },
    )
}
