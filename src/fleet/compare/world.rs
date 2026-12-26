//! A bounded, offline panel of independent synthetic equipment trials.
//! Employment sizes the sample. Workforce scenarios use maintenance events only.
use super::*;
use rayon::prelude::*;

const SECTORS: &[u8] = include_bytes!("../../../data/sectors.csv");
const ACTIVITY: &[u8] = include_bytes!("../../../data/activity.csv");
const PERIOD: u64 = 24;
const WINDOW: usize = 4;
const CAPACITY: usize = 8;
const RATE: f64 = 0.35;
const GROW_RMSE: f64 = 0.04;
const BASE: usize = 24;
const WIDTH: usize = 32;

// Labels and feature order match the per-family block in History::features.
const FAMILIES: [(Family, [&str; 8]); 6] = [
    (
        Family::Rotary,
        [
            "speed slip",
            "torque load",
            "shaft power",
            "kinetic change",
            "drag",
            "vibration",
            "overspeed",
            "load inertia",
        ],
    ),
    (
        Family::Fluid,
        [
            "head",
            "pressure loss",
            "hydraulic power",
            "flow ratio",
            "surge",
            "restriction",
            "flow deficit",
            "line loading",
        ],
    ),
    (
        Family::Thermal,
        [
            "heat input",
            "cooling loss",
            "thermal lag",
            "heat flux",
            "thermal shock",
            "heat debt",
            "overshoot",
            "stored heat",
        ],
    ),
    (
        Family::Motion,
        [
            "travel",
            "acceleration",
            "tracking effort",
            "backlash",
            "remaining stroke",
            "reversal",
            "braking load",
            "drive effort",
        ],
    ),
    (
        Family::Power,
        [
            "load current",
            "resistive loss",
            "voltage drop",
            "apparent load",
            "ripple",
            "headroom",
            "surge",
            "conversion loss",
        ],
    ),
    (
        Family::Sensing,
        [
            "bias",
            "residual energy",
            "noise",
            "saturation",
            "sensitivity",
            "lag",
            "response ratio",
            "zero offset",
        ],
    ),
];

#[derive(Deserialize, Serialize)]
struct Sector {
    code: String,
    sector: String,
    controls: String,
}

#[derive(Serialize)]
struct Country {
    iso: String,
    name: String,
    year: u16,
    rows: Vec<Cell>,
}
// Time spent offline is clipped at the run boundary by Machine::step.
// Inspections count only readings taken while an asset is operating.
#[derive(Default, Serialize)]
struct Activity {
    planned: u64,
    repair: u64,
    inspections: u64,
}
impl Activity {
    fn add_machine(&mut self, machine: &Machine) {
        self.planned += machine.hours.planned_downtime;
        self.repair += machine.hours.repair_downtime;
    }
}

#[derive(Default, Serialize)]
struct Cell {
    sector: usize,
    employment: u64,
    controls: Map<usize>,
    parameters: u64,
    updates: u64,
    selected: u64,
    requests: u64,
    fixed_activity: Activity,
    condition_activity: Activity,
    chains_activity: Activity,
    fixed: u64,
    condition: u64,
    chains: u64,
}

// The channels are dimensionless transforms of simulated state, not
// independent measurements. New drift diagnostics become available at hour 12.
#[derive(Default)]
struct History {
    command: f64,
    feedback: f64,
    error: f64,
    mean: f64,
    load: f64,
    velocity: f64,
}
impl History {
    fn features(&mut self, raw: &Map<f64>, control: &Control, age: u64) -> [f64; WIDTH] {
        let u = raw["demand"];
        let y = raw[&control.feedback];
        let s = raw["stress"];
        let e = u - y;
        let du = u - self.command;
        let dy = y - self.feedback;
        self.mean += 0.2 * (e - self.mean);
        self.load += 0.1 * (s - self.load);
        let mut x = [0.; WIDTH];
        x[..16].copy_from_slice(&[
            u,
            y,
            s,
            e,
            e.abs(),
            du,
            dy,
            e - self.error,
            self.mean,
            self.load,
            u * y,
            s * s,
            y * y,
            (u - self.feedback).abs(),
            age as f64 / INTERVAL as f64,
            (y - self.command).abs(),
        ]);
        let ratio = y / u;
        let accel = dy - self.velocity;
        x[16..BASE].copy_from_slice(&match control.family {
            Family::Rotary => [
                e / u,
                s * y,
                s * y * y,
                dy * (y + self.feedback),
                y.powi(3),
                accel.abs() * s,
                (-e).max(0.),
                self.load * dy,
            ],
            Family::Fluid => [
                u * u,
                e * y,
                u * u * y,
                ratio,
                dy.abs() * u,
                e.abs() / u,
                e.max(0.),
                self.load * y,
            ],
            Family::Thermal => [
                s * u,
                y * (1. - u),
                self.mean * e,
                s * dy,
                du.abs() * e.abs(),
                self.mean.max(0.),
                (-e).max(0.),
                y * self.load,
            ],
            Family::Motion => [
                dy.abs(),
                accel,
                e * s,
                (du - dy).abs(),
                1. - y,
                (-self.velocity * dy).max(0.),
                (-dy * s).max(0.),
                du * s,
            ],
            Family::Power => [
                s / u,
                (s / u).powi(2),
                e / u,
                s * y,
                accel.abs(),
                1. - y,
                dy.max(0.) * s,
                s * e.abs(),
            ],
            Family::Sensing => [
                e - self.mean,
                e * e,
                accel.abs(),
                y.max(0.8) - 0.8,
                dy / (0.1 + du.abs()),
                self.mean - e,
                ratio,
                e * (1. - u),
            ],
        });
        self.velocity = dy;
        if let Some(&d) = raw.get("drift") {
            x[BASE..].copy_from_slice(&[
                d,
                d * d,
                d * s,
                d * u,
                d * y,
                d * e,
                d * self.load,
                d * du.abs(),
            ]);
        }
        self.command = u;
        self.feedback = y;
        self.error = e;
        x
    }
}

fn trial(c: &Control, hours: u64, phase: usize, cell: &mut Cell) -> Result<()> {
    let mut fixed = Machine::default();
    let mut condition = Machine::default();
    let mut chains = Machine::default();
    let mut history = History::default();
    let mut config = Config {
        observe_every: PERIOD,
        growth: Growth {
            window: WINDOW,
            capacity: CAPACITY,
            rate: RATE,
            grow_rmse: GROW_RMSE,
            ..Growth::default()
        },
        ..Config::default()
    };
    let id = "trial";
    config.assets.insert(
        id.into(),
        Plan {
            control: c.control.clone(),
            tasks: Map::from([(
                c.inspection.clone(),
                Task {
                    limit: None,
                    interval: INTERVAL,
                    first_due: Some(INTERVAL - 1),
                    threshold: Some(THRESHOLD),
                },
            )]),
        },
    );
    let mut fleet = Fleet::new(config, Map::from([(c.control.clone(), c.clone())]), None)?;
    let names: Vec<_> = (0..WIDTH).map(|i| format!("feature_{i:02}")).collect();
    let mut measured = 0.;
    for h in 0..hours {
        if fixed.step(h, phase, c).is_some() {
            fixed.schedule(false);
        }
        let inspect = h.is_multiple_of(PERIOD);
        if condition.step(h, phase, c).is_some() {
            cell.condition_activity.inspections += u64::from(inspect);
            condition.schedule(inspect && condition.plant.wear >= THRESHOLD);
        }
        let Some(raw) = chains.step(h, phase, c) else {
            if chains.offline == 0 {
                measured = 0.;
                history = History::default();
                fleet.update(
                    Event {
                        asset: id.into(),
                        hour: h,
                        completed: vec![c.inspection.clone()],
                        ..Event::default()
                    },
                    None,
                )?;
            }
            continue;
        };
        let width = if h >= 12 { WIDTH } else { BASE };
        let values = history.features(&raw, c, chains.running);
        let wear = inspect.then_some(chains.plant.wear);
        if let Some(w) = wear {
            measured = w;
        }
        let update = fleet.update(
            Event {
                asset: id.into(),
                hour: h,
                inputs: names[..width]
                    .iter()
                    .cloned()
                    .zip(values[..width].iter().copied())
                    .collect(),
                wear,
                ..Event::default()
            },
            None,
        )?;
        // Same advisory decision and measured confirmation rule as fleet compare.
        let review = !update.review.is_empty() && measured >= CONFIRMATION;
        if review && update.due.is_empty() && chains.running < INTERVAL && chains.plant.wear < 1. {
            cell.requests += 1;
        }
        chains.schedule(!update.due.is_empty() || review);
    }
    let asset = &fleet.assets[id];
    let learner = &asset.layer;
    *cell.controls.entry(c.control.clone()).or_default() += 1;
    cell.parameters += asset.signals.len() as u64;
    cell.fixed_activity.add_machine(&fixed);
    cell.condition_activity.add_machine(&condition);
    cell.chains_activity.add_machine(&chains);
    cell.chains_activity.inspections += learner.samples;
    cell.updates += learner.samples;
    cell.selected += learner.added - learner.retired;
    cell.fixed += fixed.hours.work_hours;
    cell.condition += condition.hours.work_hours;
    cell.chains += chains.hours.work_hours;
    Ok(())
}

// Length-delimited stream keys keep sampling independent of iteration order.
fn stream(
    seed: u64,
    iso: &str,
    sector: &str,
    purpose: &str,
    index: u64,
) -> rand_chacha::ChaCha12Rng {
    let mut key = seed;
    for field in [iso, sector, purpose] {
        key = key.wrapping_mul(257).wrapping_add(field.len() as u64);
        for b in field.bytes() {
            key = key.wrapping_mul(257).wrapping_add(b as u64);
        }
    }
    let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(key);
    rng.set_stream(index);
    rng
}

fn simulate(
    row: &csv::StringRecord,
    sectors: &[Sector],
    controls: &Map<Control>,
    hours: u64,
    seed: u64,
) -> Result<Country> {
    let iso = &row[0];
    let mut rows = vec![];
    for (sector, group) in sectors.iter().enumerate() {
        let employment = row[sector + 3].parse::<u64>()?;
        if employment == 0 {
            continue;
        }
        let mut cell = Cell {
            sector,
            employment,
            ..Cell::default()
        };
        let types: Vec<_> = group.controls.split_whitespace().collect();
        let offset =
            stream(seed, iso, &group.code, "type", 0).gen_range(0..types.len() as u64) as usize;
        for i in 0..=employment / 1_000_000 {
            let c = &controls[types[(offset + i as usize) % types.len()]];
            let phase = stream(seed, iso, &group.code, "phase", i).gen_range(0..10000u64);
            trial(c, hours, phase as usize, &mut cell)?;
        }
        rows.push(cell);
    }
    Ok(Country {
        iso: iso.to_owned(),
        name: row[1].to_owned(),
        year: row[2].parse()?,
        rows,
    })
}

pub(crate) fn run(hours: u64, seed: u64, workforce: bool, mut out: impl Write) -> Result<()> {
    let sectors = csv::Reader::from_reader(SECTORS)
        .deserialize::<Sector>()
        .collect::<Result<Vec<_>, _>>()?;
    let mut controls = catalog()?;
    for entry in
        csv::Reader::from_reader(include_bytes!("../../../data/extra-controls.csv").as_slice())
            .deserialize::<Control>()
    {
        let c = entry?;
        ensure!(
            controls.insert(c.control.clone(), c).is_none(),
            "Duplicate scenario control"
        );
    }
    let mut reader = csv::Reader::from_reader(ACTIVITY);
    let header = reader.headers()?;
    ensure!(
        header.len() == sectors.len() + 3
            && sectors
                .iter()
                .enumerate()
                .all(|(i, s)| s.code == header[i + 3]
                    && !s.controls.is_empty()
                    && s.controls
                        .split_whitespace()
                        .all(|k| controls.contains_key(k))),
        "Invalid world sector definitions"
    );
    let panel = reader.records().collect::<Result<Vec<_>, _>>()?;
    ensure!(
        hours > 0 && hours <= (1u64 << 53) / 10000,
        "Invalid world simulation duration"
    );
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut countries = Vec::new();
    let mut count = 0;
    let mut parameters = 0;
    let mut gain = 0i64;
    for chunk in panel.chunks(12) {
        let next = pool.install(|| {
            chunk
                .par_iter()
                .map(|row| simulate(row, &sectors, &controls, hours, seed))
                .collect::<Result<Vec<_>>>()
        })?;
        for cell in next.iter().flat_map(|c| &c.rows) {
            count += cell.controls.values().sum::<usize>();
            parameters += cell.parameters;
            gain += cell.chains as i64 - cell.fixed as i64;
        }
        countries.extend(next);
        eprintln!("World {}/{} economies | {count} sampled controls | {parameters} parameters | {gain:+} simulated equipment-hours",countries.len(),panel.len());
    }
    let payload = json!({
        "scenario":{"version":2,"rng":"ChaCha12","keys":["iso","sector","type/phase","index"],
            "inspection_hours":PERIOD,"interval_hours":INTERVAL,"threshold":THRESHOLD,
            "confirmation":CONFIRMATION,"repair_hours":REPAIR,"planned_hours":PLANNED,
            "growth":{"window":WINDOW,"capacity":CAPACITY,"rate":RATE,"grow_rmse":GROW_RMSE}},
        "hours":hours, "seed":seed.to_string(), "workforce":workforce, "countries":countries,
        "sectors":sectors, "controls":controls, "families":FAMILIES,
        "channels":[
            "demand","feedback","stress","error","absolute error","demand change",
            "response change","error change","smoothed error","smoothed stress",
            "demand × feedback","stress²","feedback²","command gap","service age",
            "response gap","drift","drift²","drift × stress","drift × demand",
            "drift × feedback","drift × error","drift × smoothed stress","drift × travel"
        ]
    });
    let template =
        include_str!("world.html").replace("/*WORKFORCE*/", include_str!("workforce.js"));
    let (head, tail) = template
        .split_once("/*DATA*/")
        .context("Missing report marker")?;
    write!(
        out,
        "{head}{};const outlines={};{tail}",
        serde_json::to_string(&payload)?.replace('<', "\\u003c"),
        include_str!("../../../data/outlines.json")
    )?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_replay_without_consuming_neighbor_draws() {
        let draw = |purpose, index| stream(42, "CAN", "A", purpose, index).gen::<u64>();
        let phase = draw("phase", 7);
        assert_ne!(phase, draw("type", 7));
        assert_ne!(phase, draw("phase", 8));
        assert_eq!(phase, draw("phase", 7));
    }

    #[test]
    fn labor_counts_only_observed_events_and_clipped_downtime() {
        let controls = catalog().unwrap();
        let mut cell = Cell::default();
        for c in controls.values() {
            trial(c, 720, 42, &mut cell).unwrap();
        }
        let total = controls.len() as u64 * 720;
        for (online, a) in [
            (cell.fixed, &cell.fixed_activity),
            (cell.condition, &cell.condition_activity),
            (cell.chains, &cell.chains_activity),
        ] {
            assert_eq!(online + a.planned + a.repair, total);
        }
        assert_eq!(cell.fixed_activity.inspections, 0);
        assert!(cell.fixed_activity.repair > 0);
        assert!(cell.condition_activity.inspections > 0);
        assert_eq!(cell.chains_activity.inspections, cell.updates);
        assert!(cell.updates <= controls.len() as u64 * 30);
        assert!(cell.chains_activity.planned > 0);
    }
}
