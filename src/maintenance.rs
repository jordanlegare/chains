//! Closed-loop synthetic pump experiment. One tick represents one operating hour.
use anyhow::{ensure, Result};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::array::from_fn;
use std::io::Write;

type State = [f64; 3]; // temperature rise / 60 C, vibration / 8 mm/s, wear fraction
type Controls = [f64; 3]; // speed, cooling and oil feed fractions
const BASE: Controls = [0.85, 0.45, 0.45];
const NEW: State = [0.3, 0.2, 0.04];
const HORIZON: usize = 12;

fn plant([t, v, w]: State, [s, c, l]: Controls, load: f64, fault: f64) -> State {
    let power = s * s * load;
    let heat = 0.25 + power + 0.35 * w - 0.62 * c + fault;
    let shake = 0.14 + 0.42 * power + 0.72 * w - 0.22 * l + fault;
    let damage = 0.001 + 0.005 * power * (1.1 - l) + 0.008 * (t - 0.8).max(0.0) + 0.003 * fault;
    [
        (t + 0.18 * (heat - t)).max(0.0),
        (v + 0.4 * (shake - v)).max(0.0),
        w + damage,
    ]
}

const N: usize = 9;
type Features = [f64; N];
fn features([t, v, w]: State, [s, c, l]: Controls, load: f64) -> Features {
    let power = s * s * load;
    [1., t, v, w, power, c, l, power * l, (t - 0.8).max(0.)]
}

fn dot(a: &Features, b: &Features) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Recursive least squares with a shared inverse covariance for three outputs.
#[derive(Clone)]
struct Model {
    weights: [Features; 3],
    residual: [Features; 3],
    active: [bool; N],
    covariance: [Features; N],
}
impl Model {
    fn start() -> Self {
        let mut model = Self {
            weights: [[0.; N]; 3],
            residual: [[0.; N]; 3],
            active: [false; N],
            covariance: from_fn(|i| from_fn(|j| if i == j { 10000. } else { 0. })),
        };
        // Independent nominal calibration data, never future operating samples.
        let mut rng = StdRng::seed_from_u64(91);
        for _ in 0..128 {
            let x = from_fn(|_| rng.gen_range(0.0..1.3));
            let u = from_fn(|_| rng.gen_range(0.2..1.0));
            let load = rng.gen_range(0.7..1.4);
            model.learn(features(x, u, load), plant(x, u, load, 0.), 1.);
        }
        model
    }
    fn predict(&self, f: Features) -> State {
        let hidden = from_fn(|i| {
            if self.active[i] {
                (2. * f[i] - 1.).tanh()
            } else {
                0.
            }
        });
        from_fn(|j| (dot(&self.weights[j], &f) + dot(&self.residual[j], &hidden)).clamp(0., 2.))
    }
    // Sparse single-hidden-layer network with fixed tanh units. Train all
    // readouts so discarded features can re-enter as the regime changes.
    fn observe(&mut self, f: Features, y: State) {
        let h = f.map(|x| (2. * x - 1.).tanh());
        let mut relevance = [0.; N];
        for j in 0..3 {
            let error = y[j] - dot(&self.weights[j], &f) - dot(&self.residual[j], &h);
            for i in 0..N {
                let w = &mut self.residual[j][i];
                *w = 0.96 * *w + 0.08 * error * h[i];
                relevance[i] += w.abs();
            }
        }
        self.active = from_fn(|i| {
            i == 0
                || (1..N)
                    .filter(|&k| {
                        relevance[k] > relevance[i] || (relevance[k] == relevance[i] && k < i)
                    })
                    .count()
                    < 3
        });
        self.learn(f, y, 0.98);
    }
    fn learn(&mut self, f: Features, y: State, forget: f64) {
        let p = self.covariance.map(|row| dot(&row, &f));
        let denom = forget + dot(&p, &f);
        for (row, target) in self.weights.iter_mut().zip(y) {
            let error = target - dot(row, &f);
            for j in 0..N {
                row[j] += error * p[j] / denom;
            }
        }
        for i in 0..N {
            for j in 0..N {
                self.covariance[i][j] = (self.covariance[i][j] - p[i] * p[j] / denom) / forget;
            }
        }
        // Limit uncertainty growth in directions left unobserved by fixed controls.
        for k in 0..N {
            if self.covariance[k][k] > 10000. {
                let row = self.covariance[k];
                for i in 0..N {
                    for j in 0..N {
                        self.covariance[i][j] -= row[i] * row[j] / (2. * row[k]);
                    }
                }
            }
        }
    }
}

struct Plan {
    controls: Controls,
    next: State,
    wear_end: f64,
    cost: f64,
}
fn forecast(model: &Model, x: State, u: Controls, load: f64) -> Plan {
    let [s, c, l] = u;
    let next = model.predict(features(x, u, load));
    let mut y = next;
    let mut cost = 0.;
    for k in 0..HORIZON {
        if k > 0 {
            y = model.predict(features(y, u, load));
        }
        let [t, v, w] = y;
        cost += (t - 0.65).powi(2)
            + (v - 0.48).powi(2)
            + 10. * ((t - 0.9).max(0.).powi(2) + (v - 0.9).max(0.).powi(2))
            + 1.5 * (s - 0.9).powi(2)
            + 0.05 * (c * c + l * l)
            + 2. * (w - x[2]).max(0.);
    }
    Plan {
        controls: u,
        next,
        wear_end: y[2],
        cost,
    }
}
fn choose(model: &Model, x: State, previous: Controls, load: f64, fixed: bool) -> Plan {
    if fixed {
        return forecast(model, x, BASE, load);
    }
    let mut best = forecast(model, x, previous, load);
    for i in 0..27 {
        let u = from_fn(|j| {
            let step = ((i / 3usize.pow(j as u32)) % 3) as f64 - 1.;
            (previous[j] + 0.1 * step).clamp([0.5, 0.2, 0.2][j], 1.)
        });
        let mut plan = forecast(model, x, u, load);
        plan.cost += u
            .iter()
            .zip(previous)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>();
        if plan.cost < best.cost {
            best = plan;
        }
    }
    best
}

#[derive(Default, Debug, PartialEq)]
struct Stats {
    alarms: usize,
    services: usize,
    failures: usize,
    speed: f64,
    squared_error: State,
    samples: usize,
}
fn simulate(steps: usize, seed: u64, fixed: bool, out: impl Write) -> Result<Stats> {
    let mut csv = csv::Writer::from_writer(out);
    csv.write_record("hour,load,speed,cooling,oil,temp_c,vibration_mm_s,wear,pred_temp_c,pred_vibration_mm_s,pred_wear,wear_12h,event".split(','))?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut model = Model::start();
    let mut stats = Stats::default();
    let mut x = NEW;
    let mut u = BASE;
    let mut last = None;
    for hour in 0..steps {
        let load = 1. + 0.24 * (hour as f64 / 17.).sin() + rng.gen_range(-0.08..0.08);
        let fault = if (65..100).contains(&(hour % 180)) {
            0.24
        } else {
            0.
        };
        let noise = [rng.gen_range(-0.009..0.009), rng.gen_range(-0.012..0.012)];
        let plan = tick(&mut model, x, u, load, fixed, last);
        let failed = x[2] >= 1.;
        let service = failed || x[2] >= 0.9 || plan.wear_end >= 0.9;
        let alarm = x[0] >= 1. || x[1] >= 1.;
        stats.alarms += alarm as usize;
        let event = if failed {
            "failure"
        } else if service {
            "service"
        } else if alarm {
            "alarm"
        } else {
            "run"
        };
        u = if service { [0.; 3] } else { plan.controls };
        let prediction = if service { NEW } else { plan.next };
        csv.serialize((
            hour,
            load,
            u[0],
            u[1],
            u[2],
            25. + 60. * x[0],
            8. * x[1],
            x[2],
            25. + 60. * prediction[0],
            8. * prediction[1],
            prediction[2],
            plan.wear_end,
            event,
        ))?;
        if service {
            stats.services += 1;
            stats.failures += failed as usize;
            x = NEW;
            u = BASE;
            last = None;
            continue;
        }
        stats.speed += u[0];
        last = Some(features(x, u, load));
        x = plant(x, u, load, fault);
        for j in 0..2 {
            x[j] = (x[j] + noise[j]).max(0.);
        }
        for j in 0..3 {
            stats.squared_error[j] += (prediction[j] - x[j]).powi(2);
        }
        stats.samples += 1;
    }
    csv.flush()?;
    Ok(stats)
}

fn tick(
    model: &mut Model,
    x: State,
    u: Controls,
    load: f64,
    fixed: bool,
    last: Option<Features>,
) -> Plan {
    // Score candidates on an immutable snapshot while fitting the last
    // completed transition. Publish the update for the following tick.
    let mut updated = model.clone();
    let (plan, ()) = rayon::join(
        || choose(model, x, u, load, fixed),
        || {
            if let Some(f) = last {
                updated.observe(f, x);
            }
        },
    );
    *model = updated;

    plan
}

fn stream(input: impl std::io::BufRead, mut out: impl Write) -> Result<()> {
    let mut model = Model::start();
    let mut previous = None;
    for line in input.lines() {
        let [temp, vibration, wear, load, s, c, l]: [f64; 7] = serde_json::from_str(&line?)?;
        let u = [s, c, l];
        ensure!(
            (25.0..=145.0).contains(&temp)
                && (0.0..=16.0).contains(&vibration)
                && (0.0..=1.0).contains(&wear)
                && (0.0..=2.0).contains(&load)
                && (u == [0.; 3]
                    || ((0.5..=1.).contains(&s)
                        && (0.2..=1.).contains(&c)
                        && (0.2..=1.).contains(&l))),
            "sensor or applied control outside simulation range"
        );
        let x = [(temp - 25.) / 60., vibration / 8., wear];
        let last = previous.map(|(state, demand)| features(state, u, demand));
        let reset = u == [0.; 3];
        let active = model.active;
        let plan = tick(
            &mut model,
            x,
            if reset { BASE } else { u },
            load,
            false,
            if reset { None } else { last },
        );
        let service = wear >= 0.9 || plan.wear_end >= 0.9;
        let [t, v, w] = plan.next;
        writeln!(
            out,
            "{}",
            serde_json::json!({"service":service,"controls":if service {None}else{Some(plan.controls)},
            "if_running_next":[25.+60.*t,8.*v,w],"wear_12h":plan.wear_end,"neural_features":active})
        )?;
        out.flush()?;
        previous = Some((x, load));
    }
    Ok(())
}

pub fn cli(args: impl Iterator<Item = String>) -> Result<()> {
    let mut args = args.peekable();
    if args.peek().is_some_and(|a| a == "--stream") {
        ensure!(args.count() == 1, "Usage: industry simulate --stream");
        return rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()?
            .install(|| stream(std::io::stdin().lock(), std::io::stdout()));
    }
    let mut fixed = false;
    let mut positional = args.filter(|a| {
        if a == "--fixed" {
            fixed = true;
            false
        } else {
            true
        }
    });
    let steps = positional.next().unwrap_or_else(|| "720".into()).parse()?;
    let seed = positional.next().unwrap_or_else(|| "42".into()).parse()?;
    ensure!(
        steps > 0 && positional.next().is_none(),
        "Usage: industry simulate [positive hours] [seed] [--fixed]"
    );
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let stats = pool.install(|| simulate(steps, seed, fixed, std::io::stdout()))?;
    let [t, v, w] = stats
        .squared_error
        .map(|e| (e / stats.samples as f64).sqrt());
    eprintln!("alarm hours {} | services {} | failures {} | mean speed {:.3} | forecast RMSE {:.3} C, {:.3} mm/s, {:.5} wear",stats.alarms,stats.services,stats.failures,stats.speed/steps as f64,60.*t,8.*v,w);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closed_loop_replays_and_services_before_failure() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            let mut log = Vec::new();
            let adaptive = simulate(720, 42, false, &mut log).unwrap();
            let baseline = simulate(720, 42, true, std::io::sink()).unwrap();
            assert_eq!(adaptive, simulate(720, 42, false, std::io::sink()).unwrap());
            assert!(adaptive.alarms < baseline.alarms && adaptive.speed > 500.);
            assert!(adaptive.services > 0 && adaptive.failures == 0);
            let mut previous = BASE;
            let mut early = false;
            for row in csv::Reader::from_reader(log.as_slice()).records() {
                let row = row.unwrap();
                let value = |i: usize| row[i].parse::<f64>().unwrap();
                if &row[12] == "service" {
                    early |= value(7) < 0.9 && value(11) >= 0.9;
                    previous = BASE;
                } else {
                    for j in 0..3 {
                        let u = value(2 + j);
                        assert!(([0.5, 0.2, 0.2][j]..=1.).contains(&u));
                        assert!((previous[j] - u).abs() <= 0.100001);
                        previous[j] = u;
                    }
                }
            }
            assert!(early);
        });
    }
    #[test]
    fn constant_inputs_stay_conditioned() {
        let mut m = Model::start();
        let f = features(NEW, BASE, 1.);
        let y = plant(NEW, BASE, 1., 0.);
        for _ in 0..10000 {
            m.observe(f, y);
        }
        assert!(m.covariance.iter().flatten().all(|a| a.abs() <= 10000.));
        for (a, b) in m.predict(f).iter().zip(y) {
            assert!((a - b).abs() < 0.001);
        }
    }
    #[test]
    fn stream_learns_and_rejects_invalid_samples() {
        let mut out = Vec::new();
        stream(
            &b"[43,1.6,0.04,1,0,0,0]\n[49,2,0.05,1,0.8,0.4,0.6]\n[60,3,0.95,1,0.8,0.4,0.6]\n"[..],
            &mut out,
        )
        .unwrap();
        let rows: Vec<serde_json::Value> = serde_json::Deserializer::from_slice(&out)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows.len(), 3);
        assert!(rows[0]["controls"].is_array());
        assert_eq!(
            rows[2]["neural_features"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|v| v == &&true)
                .count(),
            4
        );
        assert!(rows[2]["controls"].is_null());
        assert!(stream(&b"[43,-1,0.04,1,0,0,0]"[..], Vec::new()).is_err());
    }
}
