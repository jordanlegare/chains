//! Illustrative equipment balances. Time is in hours, x is fraction of
//! instrument span, v is servo spans/hour, d is fractional damage.
use super::*;
const UNITS: [&str; 6] = ["rpm", "kPa", "degC", "m", "V", "mA"];
const ZERO: [f64; 6] = [0., 0., 20., 0., 0., 4.];
const SPAN: [f64; 6] = [20., 500., 80., 2., 48., 16.];
#[derive(Default, Clone, Copy)]
struct State {
    x: f64,
    v: f64,
    d: f64,
}
impl State {
    fn hour(&mut self, i: usize, u: f64, n: usize) {
        let dt = 1. / n as f64;
        for _ in 0..n {
            let State { x, v, d } = *self;
            let (dx, dv, damage) = match i {
                // Drive torque against quadratic drag, shaft fatigue.
                0 => (
                    2. * (u * u - (1. + d) * x * x),
                    0.,
                    0.002 + 0.018 * x.powi(3),
                ),
                // Pressure across a fouling filter, captured solids.
                1 => ((u - x.sqrt() / (1. + d)) / 2., 0., 0.012 * u * (1. + x)),
                // Heat input, convective loss and accelerated thermal aging.
                2 => ((u * (1. + 0.2 * d) - x) / 4., 0., 0.002 * (2.5 * x).exp()),
                // Damped position loop and cumulative sliding distance.
                3 => (v, 9. * (u - x) - 6. * (1. + d) * v, 0.01 * v.abs()),
                // Load-dependent terminal sag and resistive heating.
                4 => (
                    (1. - 0.15 * u * (1. + d) - x) * 4.,
                    0.,
                    0.018 * u * u * (1. + d),
                ),
                // Transducer lag, zero shift and drift under excitation.
                5 => ((u + 0.08 * d - x) * 3., 0., 0.003 + 0.005 * u),
                _ => unreachable!(),
            };
            self.x = (x + dt * dx).clamp(0., 1.);
            self.v = (v + dt * dv).clamp(-3., 3.);
            self.d = (d + dt * damage).min(1.);
        }
    }
}
fn trajectory(i: usize, n: usize) -> Vec<State> {
    let mut state = State::default();
    (0..36)
        .map(|h| {
            state.hour(i, if h % 8 < 4 { 0.85 } else { 0.25 }, n);
            state
        })
        .collect()
}
fn convergence(i: usize) -> Result<Value> {
    let reference = trajectory(i, 2048);
    let error = |n| -> Result<f64> {
        let mut err = 0f64;
        for (s, r) in trajectory(i, n).iter().zip(&reference) {
            ensure!(
                (0.0..=1.).contains(&s.x) && (0.0..=1.).contains(&s.d) && s.v.abs() <= 3.,
                "state bound"
            );
            err = err
                .max((s.x - r.x).abs())
                .max((s.d - r.d).abs())
                .max((s.v - r.v).abs() / 3.);
        }
        Ok(err)
    };
    let coarse = error(16)?;
    let fine = error(128)?;
    ensure!(
        fine < coarse && fine < 0.01,
        "convergence failed for {}",
        CONTROLS[i]
    );
    Ok(
        json!({"family":CONTROLS[i],"unit":UNITS[i],"bounds":[ZERO[i],ZERO[i]+SPAN[i]],"max_error_16":coarse,"max_error_128":fine,"wear_validation":"pending"}),
    )
}
#[derive(serde::Deserialize)]
struct Row {
    family: usize,
    input: f64,
    initial: f64,
    next: f64,
}
pub fn evaluate(path: &str) -> Result<Value> {
    let mut report = (0..6).map(convergence).collect::<Result<Vec<_>>>()?;
    let mut totals = [[0.; 4]; 6];
    for row in csv::Reader::from_path(path)?.deserialize::<Row>() {
        let Row {
            family: i,
            input,
            initial,
            next,
        } = row?;
        ensure!(
            matches!(i, 0 | 2)
                && (0.0..=1.).contains(&input)
                && initial.is_finite()
                && next.is_finite(),
            "invalid proxy input"
        );
        let x = ((initial - ZERO[i]) / SPAN[i]).clamp(0., 1.);
        let mut s = State {
            x,
            ..State::default()
        };
        s.hour(i, input, 128);
        let shared = if i == 0 {
            plant::integrate(i, x * 300., input, 8) / 300.
        } else {
            (plant::integrate(i, 20. + 80. * x, input, 8) - 20.) / 80.
        };
        for (v, add) in totals[i].iter_mut().zip([
            1.,
            (ZERO[i] + SPAN[i] * s.x - next).abs(),
            (ZERO[i] + SPAN[i] * shared - next).abs(),
            (initial - next).abs(),
        ]) {
            *v += add;
        }
    }
    for i in [0, 2] {
        let [n, a, b, c] = totals[i];
        ensure!(n > 0., "missing response data");
        report[i]["response_proxy"] =
            json!({"hour_pairs":n,"equipment_mae":a/n,"shared_mae":b/n,"persistence_mae":c/n});
    }
    Ok(json!(report))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_and_convergent() -> Result<()> {
        for i in 0..6 {
            convergence(i)?;
            for u in [0., 1.] {
                let mut s = State::default();
                for _ in 0..240 {
                    let old = s.d;
                    s.hour(i, u, 128);
                    assert!((0.0..=1.).contains(&s.x) && (old..=1.).contains(&s.d));
                }
            }
        }
        Ok(())
    }
}
