//! Closed-loop synthetic pump experiment. One tick represents one operating hour.
mod adaptation;
mod config;
use crate::{
    adaptive::{Growth, Layer},
    checkpoint::{pipeline, Store},
};
use adaptation::{rmse, Monitor, Selection, NAMES};
use anyhow::{ensure, Context, Result};
use config::Config;
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::array::from_fn;
use std::io::Write;

type State = [f64; 3]; // temperature rise / 60 C, vibration / 8 mm/s, wear fraction
type Controls = [f64; 3]; // speed, cooling and oil feed fractions
const BASE: Controls = [0.85, 0.45, 0.45];
const NEW: State = [0.3, 0.2, 0.04];
const HORIZON: usize = 12;

fn plant([t, v, w]: State, [s, c, l]: Controls, load: f64, fault: State) -> State {
    let power = s * s * load;
    let heat = 0.25 + power + 0.35 * w - 0.62 * c + fault[0];
    let shake = 0.14 + 0.42 * power + 0.72 * w - 0.22 * l + fault[1];
    let damage = 0.001 + 0.005 * power * (1.1 - l) + 0.008 * (t - 0.8).max(0.0) + fault[2];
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
const OUTPUT_SCALE: State = [0.02, 0.03, 0.001];
fn scaled(f: Features) -> [f64; N - 1] {
    from_fn(|i| 2. * f[i + 1] - 1.)
}

#[derive(Clone, Serialize, Deserialize)]
struct Model {
    layers: Option<[Layer; 3]>,
    weights: [Features; 3],
    residual: [Features; 3],
    active: [bool; N],
    covariance: [Features; N],
}
impl Model {
    fn start() -> Self {
        let mut model = Self {
            layers: None,
            weights: [[0.; N]; 3],
            residual: [[0.; N]; 3],
            active: from_fn(|i| i < 4),
            covariance: from_fn(|i| from_fn(|j| if i == j { 10000. } else { 0. })),
        };
        // Independent nominal calibration data, never future operating samples.
        let mut rng = StdRng::seed_from_u64(91);
        for _ in 0..128 {
            let x = from_fn(|_| rng.gen_range(0.0..1.3));
            let u = from_fn(|_| rng.gen_range(0.2..1.0));
            let load = rng.gen_range(0.7..1.4);
            model.learn(features(x, u, load), plant(x, u, load, [0.; 3]), 1.);
        }
        model
    }
    fn correction(&self, f: Features) -> State {
        match &self.layers {
            None => [0.; 3],
            Some(layers) => {
                let x = scaled(f);
                from_fn(|j| layers[j].predict(&x) * OUTPUT_SCALE[j])
            }
        }
    }
    fn validate(&self, cfg: &Config) -> Result<()> {
        ensure!(
            self.active[0] && self.layers.is_some() == cfg.growth.is_some(),
            "Invalid pump model"
        );
        if let (Some(layers), Some(c)) = (&self.layers, &cfg.growth) {
            for layer in layers {
                layer.validate(N - 1, c)?;
            }
        }
        Ok(())
    }
    fn predict(&self, f: Features) -> State {
        let correction = self.correction(f);
        let hidden = from_fn(|i| {
            if self.active[i] {
                (2. * f[i] - 1.).tanh()
            } else {
                0.
            }
        });
        from_fn(|j| {
            (dot(&self.weights[j], &f) + dot(&self.residual[j], &hidden) + correction[j])
                .clamp(0., 2.)
        })
    }
    // Normalized LMS with weight decay. The full readout learns in
    // shadow even when only a subset currently drives the controller.
    fn observe(&mut self, f: Features, y: State, cfg: &Config) {
        let h = f.map(|x| (2. * x - 1.).tanh());
        let rate = cfg.learning_rate / (0.1 + dot(&h, &h));
        for (j, target) in y.into_iter().enumerate() {
            let error = target - dot(&self.weights[j], &f) - dot(&self.residual[j], &h);
            for (w, z) in self.residual[j].iter_mut().zip(h) {
                *w = 0.985 * *w + rate * error * z;
            }
        }
        self.learn(f, y, cfg.forgetting);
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
            + 16. * ((t - 0.87).max(0.).powi(2) + (v - 0.84).max(0.).powi(2))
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
fn choose(
    model: &Model,
    x: State,
    previous: Controls,
    load: f64,
    fixed: bool,
    cfg: &Config,
) -> Plan {
    if fixed {
        return forecast(model, x, BASE, load);
    }
    let mut best = forecast(model, x, previous, load);
    for i in 0..27 {
        let u = from_fn(|j| {
            let step = ((i / 3usize.pow(j as u32)) % 3) as f64 - 1.;
            (previous[j] + cfg.slew * step).clamp([0.5, 0.2, 0.2][j], 1.)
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

// Preserve the precise predictor that issued a forecast. The applied controls
// on the input stream may differ from the recommendation.
#[derive(Clone, Serialize, Deserialize)]
struct Previous {
    x: State,
    load: f64,
    model: Model,
}
#[derive(Clone, Serialize, Deserialize)]
struct Session {
    model: Model,
    selection: Selection,
    monitor: Monitor,
    previous: Option<Previous>,
}
struct Decision {
    plan: Plan,
    mask: [bool; N],
    stable: bool,
    alarm: bool,
    service: bool,
    last_rmse: Option<State>,
}
impl Session {
    fn growth(&self) -> Option<[serde_json::Value; 3]> {
        self.model.layers.as_ref().map(|layers| {
            layers.each_ref().map(|l| {
                json!({
                    "neurons":l.neurons(&NAMES[1..]).collect::<Vec<_>>(),"samples":l.samples,
                    "added":l.added,"retired":l.retired
                })
            })
        })
    }

    fn validate(&self, cfg: &Config) -> Result<()> {
        self.model.validate(cfg)?;
        if let Some(prev) = &self.previous {
            prev.model.validate(cfg)?;
        }
        self.selection.validate(cfg)?;
        self.monitor.validate(cfg)
    }
    fn start(cfg: &Config) -> Self {
        let mut model = Model::start();
        model.layers = cfg.growth.as_ref().map(|_| from_fn(|_| Layer::new(N - 1)));
        Self {
            model,
            selection: Selection::new(),
            monitor: Monitor::default(),
            previous: None,
        }
    }
    fn tick(
        &mut self,
        x: State,
        applied: Controls,
        load: f64,
        fixed: bool,
        cfg: &Config,
    ) -> Decision {
        let reset = applied == [0.; 3];
        if reset {
            self.previous = None;
            self.monitor.reset();
            self.selection.reset();
            if let Some(layers) = &mut self.model.layers {
                for layer in layers {
                    layer.reset_window();
                }
            }
        }
        let anchor = if reset { BASE } else { applied };
        let old = self.previous.take();
        let model = &self.model;
        let mask = model.active;
        let alarm = x[0] >= 1. || x[1] >= 1.;
        let (plan, (updated, resized)) = rayon::join(
            || choose(model, x, anchor, load, fixed, cfg),
            || {
                let mut next = model.clone();
                let mut resized = false;
                if let Some(prev) = old {
                    let f = features(prev.x, applied, prev.load);
                    let prior = prev.model;
                    let extra = prior.correction(f);
                    let base = from_fn(|j| x[j] - dot(&prior.weights[j], &f) - extra[j]);
                    if let (Some(layers), Some(c)) = (&mut next.layers, &cfg.growth) {
                        // This update fits today's model. Score the issued forecast separately.
                        let predicted = model.predict(f);
                        let inputs = scaled(f);
                        for j in 0..3 {
                            resized |= layers[j].learn(
                                &inputs,
                                (x[j] - predicted[j]) / OUTPUT_SCALE[j],
                                c,
                            );
                        }
                    }
                    let h = f.map(|v| (2. * v - 1.).tanh());
                    let parts = from_fn(|j| from_fn(|i| prior.residual[j][i] * h[i]));
                    next.active = self.selection.score(base, parts, mask, cfg);
                    next.observe(f, x, cfg);
                    self.monitor.observe(prior.predict(f), x, cfg);
                    if prior.active != mask {
                        self.monitor.reset();
                    }
                }
                (next, resized)
            },
        );
        let service = x[2] >= cfg.service_at || plan.wear_end >= cfg.service_at;
        if alarm || service || resized || updated.active != mask {
            self.monitor.reset();
        }
        let prior = std::mem::replace(&mut self.model, updated);
        self.previous = Some(Previous {
            x,
            load,
            model: prior,
        });
        Decision {
            plan,
            mask,
            stable: self.monitor.stable,
            alarm,
            service,
            last_rmse: self.monitor.last,
        }
    }
}

#[derive(Default, Debug, PartialEq)]
struct Stats {
    alarms: usize,
    services: usize,
    failures: usize,
    squared_error: State,
    samples: usize,
    stable_hours: usize,
    first_stable: Option<usize>,
    drops: usize,
    switches: usize,
    controls: Controls,
    features: usize,
    growth: Option<[serde_json::Value; 3]>,
    peak_temp: f64,
    peak_vibration: f64,
}
impl Stats {
    fn summary(&self, cfg: &Config) -> serde_json::Value {
        let n = cfg.hours as f64;
        json!({"growth":self.growth,"hours":cfg.hours,"seed":cfg.seed,"alarms":self.alarms,"services":self.services,
        "failures":self.failures,"availability":self.samples as f64/n,
        "mean_speed":self.controls[0]/n,"mean_cooling":self.controls[1]/n,"mean_oil":self.controls[2]/n,
        "peak_temperature_c":self.peak_temp,"peak_vibration_mm_s":self.peak_vibration,
        "forecast_rmse":(self.samples>0).then(||rmse(self.squared_error,self.samples)),
        "stable_hours":self.stable_hours,"first_stable_hour":self.first_stable,"stability_losses":self.drops,
        "feature_switches":self.switches,"mean_active_units":self.features as f64/n})
    }
}

#[derive(Serialize)]
struct Record {
    hour: usize,
    load: f64,
    speed: f64,
    cooling: f64,
    oil: f64,
    temp_c: f64,
    vibration_mm_s: f64,
    wear: f64,
    pred_temp_c: f64,
    pred_vibration_mm_s: f64,
    pred_wear: f64,
    wear_12h: f64,
    event: &'static str,
    stable: bool,
    active_units: usize,
    active_mask: u16,
    window_temp_rmse: Option<f64>,
    window_vibration_rmse: Option<f64>,
    window_wear_rmse: Option<f64>,
    fault_heat: f64,
    fault_vibration: f64,
    fault_damage: f64,
}
#[derive(Serialize, Deserialize)]
struct Experiment {
    hour: usize,
    rng_pos: u128,
    session: Session,
    x: State,
    u: Controls,
}
impl Experiment {
    fn new(cfg: &Config) -> Self {
        Self {
            hour: 0,
            rng_pos: 0,
            session: Session::start(cfg),
            x: NEW,
            u: [0.; 3],
        }
    }
}
fn simulate(
    cfg: &Config,
    fixed: bool,
    out: impl Write,
    path: Option<std::path::PathBuf>,
) -> Result<Stats> {
    let (mut store, mut experiment) = if let Some(path) = path {
        // Allow changing the length of the next chunk only.
        let mut profile = json!(cfg);
        profile.as_object_mut().unwrap().remove("hours");
        let (store, state) =
            Store::open::<Experiment>(path, json!({"simulation":profile,"fixed":fixed}))?;
        (Some(store), state.unwrap_or_else(|| Experiment::new(cfg)))
    } else {
        (None, Experiment::new(cfg))
    };
    experiment.session.validate(cfg)?;
    let mut csv = csv::Writer::from_writer(out);
    let stats = advance(cfg, fixed, &mut experiment, |row| Ok(csv.serialize(row)?))?;
    csv.flush()?;
    if let Some(store) = &mut store {
        store.save(&experiment)?;
    }
    Ok(stats)
}

fn run(cfg: &Config, fixed: bool, emit: impl FnMut(Record) -> Result<()>) -> Result<Stats> {
    advance(cfg, fixed, &mut Experiment::new(cfg), emit)
}

fn advance(
    cfg: &Config,
    fixed: bool,
    exp: &mut Experiment,
    mut emit: impl FnMut(Record) -> Result<()>,
) -> Result<Stats> {
    let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(cfg.seed);
    rng.set_word_pos(exp.rng_pos);
    let session = &mut exp.session;
    let drops = session.monitor.drops;
    let switches = session.selection.switches;
    let mut stats = Stats::default();
    let mut x = exp.x;
    let mut u = exp.u;
    let end = exp
        .hour
        .checked_add(cfg.hours)
        .context("Simulation hour overflow")?;
    for hour in exp.hour..end {
        let load = 1. + 0.24 * (hour as f64 / 17.).sin() + rng.gen_range(-0.08..0.08);
        let fault = cfg.disturbance(hour);
        // Draw even during service to keep paired runs synchronized.
        let noise = [rng.gen_range(-0.009..0.009), rng.gen_range(-0.012..0.012)];
        let Decision {
            plan,
            mask,
            stable,
            alarm,
            service,
            last_rmse,
        } = session.tick(x, u, load, fixed, cfg);
        let failed = x[2] >= 1.;
        stats.alarms += usize::from(alarm);
        if stable {
            stats.stable_hours += 1;
            stats.first_stable.get_or_insert(hour);
        }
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
        let active_units = mask.iter().filter(|b| **b).count();
        stats.features += active_units;
        let temp_c = 25. + 60. * x[0];
        let vibration_mm_s = 8. * x[1];
        stats.peak_temp = stats.peak_temp.max(temp_c);
        stats.peak_vibration = stats.peak_vibration.max(vibration_mm_s);
        emit(Record {
            hour,
            load,
            speed: u[0],
            cooling: u[1],
            oil: u[2],
            temp_c,
            vibration_mm_s,
            wear: x[2],
            pred_temp_c: 25. + 60. * prediction[0],
            pred_vibration_mm_s: 8. * prediction[1],
            pred_wear: prediction[2],
            wear_12h: plan.wear_end,
            event,
            stable,
            active_units,
            active_mask: mask
                .iter()
                .rev()
                .fold(0, |bits, b| (bits << 1) | u16::from(*b)),
            window_temp_rmse: last_rmse.map(|m| m[0]),
            window_vibration_rmse: last_rmse.map(|m| m[1]),
            window_wear_rmse: last_rmse.map(|m| m[2]),
            fault_heat: fault[0],
            fault_vibration: fault[1],
            fault_damage: fault[2],
        })?;
        if service {
            stats.services += 1;
            stats.failures += usize::from(failed);
            x = NEW;
            continue;
        }
        for (sum, val) in stats.controls.iter_mut().zip(u) {
            *sum += val;
        }
        x = plant(x, u, load, fault);
        for j in 0..2 {
            x[j] = (x[j] + cfg.noise * noise[j]).max(0.);
        }
        for j in 0..3 {
            stats.squared_error[j] += (prediction[j] - x[j]).powi(2);
        }
        stats.samples += 1;
    }
    exp.hour = end;
    exp.x = x;
    exp.u = u;
    exp.rng_pos = rng.get_word_pos();
    stats.growth = session.growth();
    stats.drops = session.monitor.drops - drops;
    stats.switches = session.selection.switches - switches;
    Ok(stats)
}

fn report(cfg: &Config, mut out: impl Write) -> Result<()> {
    ensure!(
        cfg.hours <= 10000,
        "Replay supports up to 10000 hours. Use CSV or --compare for longer runs."
    );
    let (head, tail) = include_str!("maintenance/report.html")
        .split_once("/*TRACE*/")
        .unwrap();
    out.write_all(head.as_bytes())?;
    // Stream numeric records and internal enum labels without buffering a full trace.
    write!(
        out,
        r#"{{"names":{},"serviceAt":{}"#,
        json!(NAMES),
        cfg.service_at
    )?;
    for (key, fixed) in [("adaptive", false), ("fixed", true)] {
        write!(out, r#","{key}":{{"rows":["#)?;
        let stats = run(cfg, fixed, |row| {
            if row.hour > 0 {
                out.write_all(b",")?;
            }
            serde_json::to_writer(&mut out, &row)?;
            Ok(())
        })?;
        write!(out, r#"],"stats":{}}}"#, stats.summary(cfg))?;
    }
    out.write_all(b"}")?;
    out.write_all(tail.as_bytes())?;
    out.flush()?;
    Ok(())
}

fn stream<R: std::io::BufRead>(
    input: impl FnOnce() -> R + Send + 'static,
    out: impl Write,
    cfg: &Config,
    path: Option<std::path::PathBuf>,
) -> Result<()> {
    let (mut store, mut session) = if let Some(path) = path {
        let (store, state) = Store::open::<Session>(path, json!({"pump":cfg}))?;
        (Some(store), state.unwrap_or_else(|| Session::start(cfg)))
    } else {
        (None, Session::start(cfg))
    };
    session.validate(cfg)?;
    let cfg = cfg.clone();
    let saving = store.is_some();
    pipeline(
        move |tx| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
            for (i, line) in input().lines().enumerate() {
                let [temp, vibration, wear, load, s, c, l]: [f64; 7] = serde_json::from_str(&line?)
                    .with_context(|| format!("Invalid telemetry on line {}", i + 1))?;
                let u = [s, c, l];
                ensure!(
                    (25.0..=145.).contains(&temp)
                        && (0.0..=16.).contains(&vibration)
                        && (0.0..=1.).contains(&wear)
                        && (0.0..=2.).contains(&load)
                        && (u == [0.; 3]
                            || ((0.5..=1.).contains(&s)
                                && (0.2..=1.).contains(&c)
                                && (0.2..=1.).contains(&l))),
                    "sensor or applied control outside simulation range on line {}",
                    i + 1
                );
                let d = pool.install(|| {
                    session.tick(
                        [(temp - 25.) / 60., vibration / 8., wear],
                        u,
                        load,
                        false,
                        &cfg,
                    )
                });
                let growth = session.growth();
                let [t, v, w] = d.plan.next;
                let names: Vec<_> = NAMES
                    .iter()
                    .zip(d.mask)
                    .filter_map(|(n, on)| on.then_some(n))
                    .collect();
                let reply = json!({
                    "growth": growth, "service": d.service, "alarm": d.alarm,
                    "controls": if d.service {None} else {Some(d.plan.controls)},
                    "if_running_next": [25.+60.*t,8.*v,w], "wear_12h": d.plan.wear_end,
                    "neural_features": d.mask, "active_units": names,
                    "stable": d.stable, "window_rmse": d.last_rmse
                });
                tx.send((saving.then(|| session.clone()), reply))
                    .map_err(|_| anyhow::anyhow!("Writer stopped"))?;
            }
            Ok(())
        },
        |snapshot| {
            store
                .as_mut()
                .context("Missing pump store")?
                .save(&snapshot)
        },
        out,
    )
}

fn compare(cfg: &Config) -> Result<()> {
    let mut progress = std::io::stderr().lock();
    writeln!(
        progress,
        "Comparing pump policies and catalog controls over {} hours (seed {})",
        cfg.hours, cfg.seed
    )?;
    let mut pump = |fixed| {
        run(cfg, fixed, |record| {
            let elapsed = record.hour + 1;
            if elapsed == cfg.hours || (cfg.hours >= 1000 && elapsed % cfg.hours.div_ceil(10) == 0)
            {
                writeln!(
                    progress,
                    "Pump {} {elapsed}/{} h",
                    if fixed { "fixed" } else { "adaptive" },
                    cfg.hours
                )?;
            }
            Ok(())
        })
    };
    let adaptive = pump(false)?;
    let fixed = pump(true)?;
    let fleet = crate::fleet::compare::run(cfg.hours as u64, cfg.seed, &mut progress)?;
    let result = json!({
        "adaptive":adaptive.summary(cfg),
        "fixed":fixed.summary(cfg),
        "fleet":&fleet
    });
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    out.flush()?;
    fleet.print(&mut progress)
}

pub fn cli(mut args: impl Iterator<Item = String>) -> Result<()> {
    let usage =
        "Usage: industry simulate [hours] [seed] [--fixed | --compare | --world | --workforce | --report | --stream] [--state FILE] [--config FILE]";
    let mut state = None;
    let mut mode = String::new();
    let mut world = false;
    let mut workforce = false;
    let mut configured = false;
    let mut numbers = vec![];
    let mut cfg = Config::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--state" => {
                ensure!(state.is_none(), "{usage}");
                state = Some(std::path::PathBuf::from(args.next().context(usage)?));
            }
            "--workforce" => {
                ensure!(!workforce, "{usage}");
                workforce = true;
            }
            "--world" => {
                ensure!(!world, "{usage}");
                world = true;
            }
            "--config" => {
                configured = true;
                let file = args.next().context(usage)?;
                cfg = serde_yaml::from_str(
                    &std::fs::read_to_string(&file)
                        .with_context(|| format!("Cannot read {file}"))?,
                )?;
            }
            "--fixed" | "--compare" | "--report" | "--stream" => {
                ensure!(mode.is_empty(), "{usage}");
                mode = arg;
            }
            "--help" => {
                println!("{usage}");
                return Ok(());
            }
            _ => numbers.push(arg),
        }
    }
    ensure!(
        numbers.len() <= 2 && (mode != "--stream" || numbers.is_empty()),
        "{usage}"
    );
    if let Some(v) = numbers.first() {
        cfg.hours = v.parse().context(usage)?;
    }
    if let Some(v) = numbers.get(1) {
        cfg.seed = v.parse().context(usage)?;
    }
    ensure!(
        state.is_none() || !matches!(mode.as_str(), "--report" | "--compare"),
        "--state supports CSV simulations or --stream"
    );
    cfg.validate()?;
    if world || workforce {
        ensure!(
            matches!(mode.as_str(), "" | "--compare") && !configured && state.is_none(),
            "Usage: industry simulate [hours] [seed] --world | --workforce"
        );
        return crate::fleet::compare::world::run(
            if workforce && numbers.is_empty() {
                8760
            } else {
                cfg.hours as u64
            },
            cfg.seed,
            workforce,
            std::io::stdout().lock(),
        );
    }
    if mode == "--stream" {
        return stream(
            || std::io::stdin().lock(),
            std::io::stdout().lock(),
            &cfg,
            state,
        );
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    pool.install(|| match mode.as_str() {
        "--report" => report(&cfg, std::io::BufWriter::new(std::io::stdout().lock())),
        "--compare" => compare(&cfg),
        _ => {
            let stats = simulate(&cfg, mode == "--fixed", std::io::stdout(), state)?;
            eprintln!("{}", stats.summary(&cfg));
            Ok(())
        }
    })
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
            let adaptive = simulate(&Config::default(), false, &mut log, None).unwrap();
            let baseline = simulate(&Config::default(), true, std::io::sink(), None).unwrap();
            assert_eq!(
                adaptive,
                simulate(&Config::default(), false, std::io::sink(), None).unwrap()
            );
            assert!(adaptive.alarms < baseline.alarms && adaptive.controls[0] > 500.);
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
                    for (j, prev) in previous.iter_mut().enumerate() {
                        let u = value(2 + j);
                        assert!(([0.5, 0.2, 0.2][j]..=1.).contains(&u));
                        assert!((*prev - u).abs() <= 0.100001);
                        *prev = u;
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
        let y = plant(NEW, BASE, 1., [0.; 3]);
        for _ in 0..10000 {
            m.observe(f, y, &Config::default());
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
            || &b"[43,1.6,0.04,1,0,0,0]\n[49,2,0.05,1,0.8,0.4,0.6]\n[60,3,0.95,1,0.8,0.4,0.6]\n"[..],
            &mut out,
            &Config::default(),
            None,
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
                .filter(|v| v == &true)
                .count(),
            4
        );
        assert!(rows[2]["controls"].is_null());
        assert!(stream(
            || &b"[43,-1,0.04,1,0,0,0]"[..],
            Vec::new(),
            &Config::default(),
            None
        )
        .is_err());
    }
    #[test]
    fn selection_adds_and_removes_inputs_after_evidence() {
        let cfg = Config::default();
        let mut sel = Selection::new();
        let bias = from_fn(|i| i == 0);
        let mut mask = bias;
        let mut parts = [[0.; N]; 3];
        parts[0][5] = 0.1;
        for i in 0..2 * cfg.window {
            let target = if i < cfg.window { 0.1 } else { 0.0 };
            mask = sel.score([target, 0., 0.], parts, mask, &cfg);
            assert_eq!(mask[5], (cfg.window..2 * cfg.window).contains(&(i + 1)));
        }
        assert_eq!(sel.switches, 2);
        assert_eq!(mask, bias);
    }

    #[test]
    fn stability_needs_complete_windows_and_recovers_after_drift() {
        let cfg = Config::default();
        let mut m = Monitor::default();
        for _ in 0..2 {
            for _ in 1..cfg.window * cfg.stable_windows {
                m.observe(NEW, NEW, &cfg);
                assert!(!m.stable);
            }
            m.observe(NEW, NEW, &cfg);
            assert!(m.stable);
            m.observe(NEW, [0.6, 0.2, 0.04], &cfg);
            assert!(!m.stable && m.last.is_none());
        }
        assert_eq!(m.drops, 2);
    }

    #[test]
    fn restart_skips_learning_and_clears_stability() {
        let mut s = Session::start(&Config::default());
        let cfg = Config::default();
        let weights = s.model.weights;
        s.tick(NEW, [0.; 3], 1., false, &cfg);
        s.monitor.stable = true;
        let d = s.tick([0.7, 0.5, 0.4], [0.; 3], 1., false, &cfg);
        assert!(!d.stable);
        assert_eq!(s.model.weights, weights);
    }

    #[test]
    fn faults_ramp_overlap_and_repeat_with_matched_inputs() {
        let cfg: Config = serde_yaml::from_str(include_str!("../maintenance.yaml")).unwrap();
        cfg.validate().unwrap();
        assert!((cfg.disturbance(38)[0] - 0.38 / 24.).abs() < 1e-12);
        assert_eq!(cfg.disturbance(151), cfg.disturbance(391));
        assert_eq!(cfg.disturbance(151)[2], 0.005);
        assert_eq!(cfg.disturbance(184), [0.; 3]);
        let mut loads = vec![];
        let a = run(&cfg, false, |r| {
            loads.push(r.load);
            Ok(())
        })
        .unwrap();
        run(&cfg, true, |r| {
            assert_eq!(loads[r.hour], r.load);
            Ok(())
        })
        .unwrap();
        assert!(a.switches > 0 && a.stable_hours > 0 && a.drops > 0);
    }

    #[test]
    fn rejects_bad_scenarios_and_reports_failures() {
        for yaml in [
            "noise: .nan",
            "window: 1",
            "slew: 0",
            "faults: [{start: 179, duration: 2, effect: [0,0,0]}]",
            "typo: true",
        ] {
            assert!(serde_yaml::from_str::<Config>(yaml).map_or(true, |c| c.validate().is_err()));
        }
        let cfg: Config = serde_yaml::from_str(
            "hours: 10\nfaults: [{start: 0, duration: 10, effect: [0,0,0.2]}]",
        )
        .unwrap();
        cfg.validate().unwrap();
        let stats = run(&cfg, false, |_| Ok(())).unwrap();
        assert_eq!(stats.failures, 1);
        assert!(stats.services > 0);
    }
    #[test]
    fn replay_embeds_two_synchronized_series() {
        let cfg: Config = serde_yaml::from_str("hours: 6").unwrap();
        let mut html = Vec::new();
        report(&cfg, &mut html).unwrap();
        let html = String::from_utf8(html).unwrap();
        let payload = html
            .split_once("const data = ")
            .unwrap()
            .1
            .split_once(';')
            .unwrap()
            .0;
        let data: serde_json::Value = serde_json::from_str(payload).unwrap();
        for key in ["adaptive", "fixed"] {
            assert_eq!(data[key]["rows"].as_array().unwrap().len(), 6);
            assert_eq!(data[key]["stats"]["hours"], 6);
        }
        assert_eq!(
            data["fixed"]["rows"][5]["load"],
            data["adaptive"]["rows"][5]["load"]
        );
    }
}
