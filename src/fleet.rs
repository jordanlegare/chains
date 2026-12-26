//! Read-only fleet telemetry and synthetic lifecycle experiments.
pub(crate) mod compare;
mod discovery;
mod simulation;
use crate::{
    adaptive::{Growth, Layer},
    checkpoint::{pipeline, Record, Replies, Store},
};
use anyhow::{ensure, Context, Result};
use discovery::Discovery;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, BufRead, Read, Write},
    path::PathBuf,
};

type Map<T> = BTreeMap<String, T>;
const MAX_LINE: usize = 65536;
const MAX_TASKS: usize = 32;
const ENTRY_BYTES: usize = 512;
fn asset_bytes(c: &Config) -> usize {
    2048 + c.growth.capacity * 64
}
const MAX_HOUR: u64 = u64::MAX / 2;

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Family {
    Rotary,
    Thermal,
    Fluid,
    Motion,
    Power,
    Sensing,
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Control {
    control: String,
    industry: String,
    family: Family,
    feedback: String,
    inspection: String,
}
fn catalog() -> Result<Map<Control>> {
    let mut controls = Map::new();
    for record in csv::Reader::from_reader(include_bytes!("../controls.csv").as_slice())
        .deserialize::<Control>()
    {
        let c = record?;
        ensure!(
            controls.insert(c.control.clone(), c).is_none(),
            "Duplicate control"
        );
    }
    Ok(controls)
}
#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
struct Limit {
    input: String,
    low: Option<f64>,
    high: Option<f64>,
}
impl Limit {
    fn valid(&self) -> bool {
        name(&self.input)
            && (self.low.is_some() || self.high.is_some())
            && self.low.into_iter().chain(self.high).all(|v| v.is_finite())
            && self.low.zip(self.high).is_none_or(|(l, h)| l < h)
    }
    fn triggered(&self, v: f64) -> bool {
        self.low.is_some_and(|l| v <= l) || self.high.is_some_and(|h| v >= h)
    }
}
#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
struct Task {
    limit: Option<Limit>,
    interval: u64,
    first_due: Option<u64>,
    threshold: Option<f64>,
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Plan {
    control: String,
    #[serde(default)]
    tasks: Map<Task>,
}
#[derive(Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    observe_every: u64,
    budget_kib: usize,
    reserve_mib: u64,
    max_assets: usize,
    max_inputs: usize,
    controls: Vec<Control>,
    assets: Map<Plan>,
    growth: Growth,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            observe_every: 1,
            budget_kib: 16384,
            reserve_mib: 64,
            max_assets: 1024,
            max_inputs: 256,
            controls: vec![],
            assets: Map::new(),
            growth: Growth::default(),
        }
    }
}
fn name(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 96 && !s.chars().any(char::is_control)
}
fn validate_tasks(tasks: &Map<Task>) -> Result<()> {
    ensure!(tasks.len() <= MAX_TASKS, "Too many tasks");
    for (id, t) in tasks {
        ensure!(
            name(id)
                && (1..=MAX_HOUR).contains(&t.interval)
                && t.first_due.unwrap_or_default() <= MAX_HOUR
                && t.limit.as_ref().is_none_or(Limit::valid)
                && t.threshold.is_none_or(|v| (0.0..=1.).contains(&v)),
            "Invalid task {id}"
        );
    }
    Ok(())
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Job {
    task: Task,
    due: u64,
    alarm: bool,
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Signal {
    key: String,
    center: f64,
    // Existing profiles use the original fixed scale. Discovered signals
    // calibrate once while all previous normalized readings were zero.
    #[serde(default)]
    scale: Option<f64>,
}
impl Signal {
    fn normalized(&mut self, value: Option<&f64>) -> f64 {
        let delta = value.copied().unwrap_or(self.center) - self.center;
        if self.scale == Some(0.) && delta != 0. {
            self.scale = Some(delta.abs().max(self.center.abs() * 1e-6).max(1e-12));
        }
        if delta == 0. {
            return 0.;
        }
        delta / self.scale.unwrap_or_else(|| self.center.abs().max(1.))
    }
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Asset {
    #[serde(default)]
    discovery: Option<Discovery>,
    control: String,
    jobs: Map<Job>,
    signals: Vec<Signal>,
    layer: Layer,
    hour: Option<u64>,
}
impl Asset {
    fn new(control: String) -> Self {
        Self {
            discovery: None,
            control,
            jobs: Map::new(),
            signals: vec![],
            layer: Layer::new(0),
            hour: None,
        }
    }
    fn schedule(&mut self, tasks: Map<Task>, hour: u64) {
        for (id, task) in tasks {
            let due = task.first_due.unwrap_or(hour + task.interval);
            self.jobs.insert(
                id,
                Job {
                    task,
                    due,
                    alarm: false,
                },
            );
        }
    }
    // Conservative admission accounting, including space for future active units.
    fn bytes(&self, c: &Config) -> usize {
        asset_bytes(c) + (self.jobs.len() + self.signals.len()) * ENTRY_BYTES
    }
    fn validate(&self, c: &Config, controls: &Map<Control>) -> Result<()> {
        ensure!(
            (self.discovery.is_some() || controls.contains_key(&self.control))
                && self.hour.unwrap_or_default() <= MAX_HOUR
                && self.signals.len() <= c.max_inputs,
            "Invalid saved asset"
        );
        let mut seen = BTreeSet::new();
        ensure!(
            self.signals.iter().all(|s| name(&s.key)
                && seen.insert(&s.key)
                && s.center.abs() <= 1e100
                && s.scale
                    .is_none_or(|v| v == 0. || (1e-12..=2e100).contains(&v))),
            "Invalid saved signals"
        );
        if let Some(d) = &self.discovery {
            ensure!(
                d.alias
                    .as_deref()
                    .is_none_or(|k| name(k) && !controls.contains_key(k)),
                "Invalid control alias"
            );
            let (id, expected) = Discovery::infer(d.alias.clone(), &self.signals, controls);
            ensure!(
                id == self.control && expected == *d,
                "Invalid discovery state"
            );
        }
        validate_tasks(
            &self
                .jobs
                .iter()
                .map(|(k, j)| (k.clone(), j.task.clone()))
                .collect(),
        )?;
        self.layer.validate(self.signals.len(), &c.growth)
    }
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Event {
    asset: String,
    hour: u64,
    control: Option<String>,
    wear: Option<f64>,
    #[serde(default)]
    inputs: Map<f64>,
    #[serde(default)]
    add_tasks: Map<Task>,
    #[serde(default)]
    completed: Vec<String>,
}

// Linux exposes reclaimable host memory and, on many containers, a tighter cgroup limit.
fn available() -> Option<u64> {
    let host = fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
        s.lines().find_map(|l| {
            l.strip_prefix("MemAvailable:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        })
    });
    let read = |file: &str| fs::read_to_string(file).ok()?.trim().parse::<u64>().ok();
    let group = read("/sys/fs/cgroup/memory.max")
        .zip(read("/sys/fs/cgroup/memory.current"))
        .map(|(limit, used)| limit.saturating_sub(used));
    host.into_iter().chain(group).min()
}

struct Update {
    review: Vec<String>,
    due: Vec<String>,
    row: Value,
}
impl Update {
    fn output(mut self) -> Value {
        self.row["review"] = json!(self.review);
        self.row["due"] = json!(self.due);
        self.row
    }
}
struct Fleet {
    c: Config,
    controls: Map<Control>,
    assets: Map<Arc<Asset>>,
    used: usize,
}
impl Fleet {
    fn new(c: Config, controls: Map<Control>, saved: Option<Map<Arc<Asset>>>) -> Result<Self> {
        c.growth.validate()?;
        ensure!(
            c.observe_every > 0
                && (1..=1048576).contains(&c.budget_kib)
                && c.reserve_mib <= 1048576
                && (1..=100000).contains(&c.max_assets)
                && (1..=4096).contains(&c.max_inputs),
            "Invalid fleet limits"
        );
        let restoring = saved.is_some();
        let mut assets = saved.unwrap_or_default();
        for (id, p) in &c.assets {
            validate_tasks(&p.tasks)?;
            ensure!(
                !restoring || assets.contains_key(id),
                "Missing configured asset {id}"
            );
            let a = assets.entry(id.clone()).or_insert_with(|| {
                let mut a = Asset::new(p.control.clone());
                a.schedule(p.tasks.clone(), 0);
                Arc::new(a)
            });
            ensure!(
                a.discovery.is_none()
                    && a.control == p.control
                    && p.tasks
                        .iter()
                        .all(|(k, t)| a.jobs.get(k).is_some_and(|j| j.task == *t)),
                "Saved control or tasks mismatch"
            );
        }
        ensure!(assets.len() <= c.max_assets, "Asset limit exceeded");
        let mut used = 0;
        for (id, a) in &assets {
            ensure!(name(id), "Invalid asset name");
            a.validate(&c, &controls)
                .with_context(|| format!("Invalid asset {id}"))?;
            used += a.bytes(&c);
            ensure!(used <= c.budget_kib * 1024, "Fleet exceeds budget");
        }
        Ok(Self {
            c,
            controls,
            assets,
            used,
        })
    }
    fn update(&mut self, e: Event, free: Option<u64>) -> Result<Update> {
        let c = &self.c;
        ensure!(
            name(&e.asset) && e.hour <= MAX_HOUR && e.wear.is_none_or(|w| (0.0..=1.).contains(&w)),
            "Invalid asset, hour or wear"
        );
        ensure!(
            e.inputs.iter().all(|(k, v)| name(k) && v.abs() <= 1e100),
            "Invalid input"
        );
        validate_tasks(&e.add_tasks)?;
        let old = self.assets.get(&e.asset);
        let declared = e.control.as_deref();
        ensure!(declared.is_none_or(name), "Invalid control name");
        let catalog_type = declared.filter(|id| self.controls.contains_key(*id));
        if let Some(a) = old {
            ensure!(
                declared.is_none_or(
                    |id| id == a.control || (a.discovery.is_some() && catalog_type.is_some())
                ),
                "Changed control"
            );
        } else if catalog_type.is_none() {
            ensure!(!e.inputs.is_empty(), "Discovery needs telemetry");
        }
        ensure!(
            old.and_then(|a| a.hour).is_none_or(|h| h < e.hour),
            "Hour must increase per asset"
        );
        ensure!(
            old.is_some() || self.assets.len() < c.max_assets,
            "Asset limit reached"
        );
        ensure!(
            e.completed.iter().collect::<BTreeSet<_>>().len() == e.completed.len()
                && e.completed
                    .iter()
                    .all(|k| old.is_some_and(|a| a.jobs.contains_key(k))),
            "Unknown or repeated completion"
        );
        ensure!(
            old.is_none_or(|a| a.jobs.len() + e.add_tasks.len() <= MAX_TASKS
                && e.add_tasks.keys().all(|k| !a.jobs.contains_key(k))),
            "Duplicate or excess tasks"
        );

        let headroom = free.map_or(u64::MAX, |n| n.saturating_sub(c.reserve_mib * 1048576));
        let pressure = headroom == 0;
        let extra =
            if old.is_none() { asset_bytes(c) } else { 0 } + ENTRY_BYTES * e.add_tasks.len();
        ensure!(
            extra as u64 <= headroom && self.used + extra <= c.budget_kib * 1024,
            "Insufficient memory for asset or tasks"
        );
        // All fallible event checks precede mutation.
        self.used += extra;
        let automatic = catalog_type.is_none() && old.is_none_or(|a| a.discovery.is_some());
        let a = Arc::make_mut(
            self.assets
                .entry(e.asset.clone())
                .or_insert_with(|| Arc::new(Asset::new(declared.unwrap_or("generic").to_owned()))),
        );
        if let Some(id) = catalog_type {
            if a.discovery.is_some() {
                a.control = id.to_owned();
                a.discovery = None;
            }
        }
        a.hour = Some(e.hour);
        a.schedule(e.add_tasks, e.hour);
        for k in &e.completed {
            let j = a.jobs.get_mut(k).unwrap();
            j.due = e.hour + j.task.interval;
            j.alarm = false;
        }
        let mut added = vec![];
        let mut skipped = vec![];
        let known: BTreeSet<_> = a.signals.iter().map(|s| s.key.as_str()).collect();
        for (key, &center) in &e.inputs {
            if known.contains(key.as_str()) {
                continue;
            }
            if (extra + ENTRY_BYTES * (added.len() + 1)) as u64 > headroom
                || known.len() + added.len() >= c.max_inputs
                || self.used + ENTRY_BYTES > c.budget_kib * 1024
            {
                skipped.push(key);
            } else {
                self.used += ENTRY_BYTES;
                added.push(Signal {
                    key: key.clone(),
                    center,
                    scale: automatic.then_some(0.),
                });
            }
        }
        let discovered: Vec<_> = added.iter().map(|s| s.key.clone()).collect();
        if !added.is_empty() {
            a.signals.extend(added);
            a.layer.extend_inputs(a.signals.len());
        }
        if automatic && (a.discovery.is_none() || !discovered.is_empty()) {
            let alias = match a.discovery.take() {
                Some(d) => d.alias,
                None => e.control,
            };
            let (id, d) = Discovery::infer(alias, &a.signals, &self.controls);
            a.control = id;
            a.discovery = Some(d);
        }
        let x: Vec<_> = a
            .signals
            .iter_mut()
            .map(|s| s.normalized(e.inputs.get(&s.key)))
            .collect();
        let prediction = a.layer.predict(&x);
        let estimate = prediction.clamp(0., 1.);
        let trained = a.layer.samples >= c.growth.window as u64;
        if let Some(w) = e.wear {
            let mut growth = c.growth.clone();
            if pressure {
                growth.capacity = 0;
            }
            a.layer.learn(&x, w - prediction, &growth);
        }
        let classification = a.describe(&self.controls);
        let mut due = vec![];
        let mut review = vec![];
        let mut unchecked = vec![];
        for (id, j) in &mut a.jobs {
            if let Some(limit) = &j.task.limit {
                match e.inputs.get(&limit.input) {
                    Some(&v) => j.alarm |= limit.triggered(v),
                    None => unchecked.push(id),
                }
            }
            if j.task
                .threshold
                .is_some_and(|t| e.wear.is_some_and(|w| w >= t))
            {
                j.alarm = true;
            }
            if j.alarm || e.hour >= j.due {
                due.push(id.clone());
            } else if trained
                && e.wear.is_none()
                && e.inputs.len() > skipped.len()
                && j.task.threshold.is_some_and(|t| estimate >= t)
            {
                review.push(id.clone());
            }
        }
        let labels: Vec<_> = a.signals.iter().map(|s| s.key.as_str()).collect();
        let selected: Vec<_> = a.layer.neurons(&labels).map(|(k, _)| k).collect();
        Ok(Update {
            review,
            due,
            row: json!({
                "asset": e.asset, "control": a.control, "classification": classification,
                "hour": e.hour, "wear": e.wear, "predicted_wear": estimate,
                "trained": e.wear.is_some(), "samples": a.layer.samples,
                "window_rmse": a.layer.last_rmse, "selected": selected,
                "discovered": discovered, "skipped": skipped, "inputs": labels.len(),
                "unchecked": unchecked, "completed": e.completed,
                "next_due": a.jobs.values().map(|j|j.due).min(),
                "estimated_bytes": self.used, "available_bytes": free, "pressure": pressure
            }),
        })
    }
}

fn status(f: &Fleet, out: &mut impl Write) -> Result<()> {
    let mut rows = vec![];
    for (asset, a) in &f.assets {
        for (task, j) in &a.jobs {
            let overdue = a.hour.unwrap_or(0).saturating_sub(j.due);
            let due = j.alarm || a.hour.unwrap_or(0) >= j.due;
            rows.push((
                !j.alarm,
                !due,
                std::cmp::Reverse(overdue),
                j.due,
                asset,
                task,
            ));
        }
    }
    rows.sort();
    for (normal, pending, std::cmp::Reverse(overdue), due, asset, task) in rows {
        writeln!(
            out,
            "{}",
            json!({"asset":asset,"task":task,"due_hour":due,"due":!pending,"condition_alarm":!normal,"overdue_hours":overdue,"last_hour":f.assets[asset].hour})
        )?;
    }
    Ok(())
}

type Change = (String, Arc<Asset>);

fn stream(mut f: Fleet, mut input: impl BufRead, tx: Replies<Change>) -> Result<()> {
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = input
            .by_ref()
            .take(MAX_LINE as u64 + 1)
            .read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        let result = if n > MAX_LINE {
            if !buf.ends_with(b"\n") {
                input.skip_until(b'\n')?;
            }
            Err(anyhow::anyhow!("Event exceeds 64 KiB"))
        } else {
            serde_json::from_slice::<Event>(&buf)
                .map_err(anyhow::Error::from)
                .and_then(|e| {
                    let id = e.asset.clone();
                    let row = f.update(e, available())?;
                    let asset = f.assets[&id].clone();
                    Ok((Some((id, asset)), row.output()))
                })
        };
        let message = result.unwrap_or_else(|err| (None, json!({"error":err.to_string()})));
        tx.send(message)
            .map_err(|_| anyhow::anyhow!("Writer stopped"))?;
    }
    Ok(())
}

// The same engine is used by the CLI, applications, and offline replay.
// None for available_bytes means a deterministic logical budget only.
pub struct FleetKernel {
    inner: Fleet,
}

impl FleetKernel {
    /// Construct a fleet from the same YAML profile accepted by the CLI.
    pub fn from_yaml(profile: &str) -> Result<Self> {
        let config: Config = serde_yaml::from_str(profile)?;
        let mut controls = catalog()?;
        add_custom_controls(&config, &mut controls)?;
        Ok(Self {
            inner: Fleet::new(config, controls, None)?,
        })
    }

    /// Process one observation using the live fleet event schema.
    /// The output is advisory; callers own any equipment actuation.
    pub fn update(&mut self, event: Value, available_bytes: Option<u64>) -> Result<Value> {
        Ok(self
            .inner
            .update(serde_json::from_value(event)?, available_bytes)?
            .output())
    }

    /// Stream the version-one record without materializing the asset tree as JSON values.
    /// The caller owns buffering, flushing and atomic file replacement.
    pub fn write_checkpoint(&self, writer: impl Write) -> Result<()> {
        serde_json::to_writer(
            writer,
            &Record {
                version: 1,
                profile: json!({"fleet_v1": &self.inner.c}),
                state: &self.inner.assets,
            },
        )?;
        Ok(())
    }

    /// Read a version-one record directly into typed fleet state.
    pub fn read_checkpoint(profile: &str, reader: impl Read) -> Result<Self> {
        let record: Record<Map<Arc<Asset>>> = serde_json::from_reader(reader)?;
        let config: Config = serde_yaml::from_str(profile)?;
        ensure!(
            record.version == 1 && record.profile == json!({"fleet_v1": &config}),
            "Checkpoint version or equipment profile mismatch"
        );
        let mut controls = catalog()?;
        add_custom_controls(&config, &mut controls)?;
        Ok(Self {
            inner: Fleet::new(config, controls, Some(record.state))?,
        })
    }

    /// Capture the versioned live checkpoint representation, without filesystem IO.
    pub fn checkpoint(&self) -> Result<Value> {
        Ok(serde_json::to_value(serde_json::json!({
            "version": 1, "profile": {"fleet_v1": &self.inner.c}, "state": &self.inner.assets
        }))?)
    }

    /// Restore only a checkpoint matching the supplied profile and schema.
    pub fn from_checkpoint(profile: &str, checkpoint: Value) -> Result<Self> {
        let config: Config = serde_yaml::from_str(profile)?;
        ensure!(
            checkpoint["version"] == json!(1)
                && checkpoint["profile"] == json!({"fleet_v1": &config}),
            "Checkpoint version or equipment profile mismatch"
        );
        let state = serde_json::from_value(
            checkpoint
                .get("state")
                .context("Missing checkpoint state")?
                .clone(),
        )?;
        let mut controls = catalog()?;
        add_custom_controls(&config, &mut controls)?;
        Ok(Self {
            inner: Fleet::new(config, controls, Some(state))?,
        })
    }
}

fn add_custom_controls(config: &Config, controls: &mut Map<Control>) -> Result<()> {
    for item in &config.controls {
        ensure!(
            [
                &item.control,
                &item.industry,
                &item.feedback,
                &item.inspection
            ]
            .into_iter()
            .all(|s| name(s))
                && !matches!(item.feedback.as_str(), "stress" | "demand" | "drift")
                && controls
                    .insert(item.control.clone(), item.clone())
                    .is_none(),
            "Invalid or duplicate custom control"
        );
    }
    Ok(())
}

pub fn cli(mut args: impl Iterator<Item = String>) -> Result<()> {
    let usage="Usage: industry fleet catalog | simulate PROFILE HOURS [--all] | live|inventory|status PROFILE --state FILE";
    let mode = args.next().context(usage)?;
    let mut controls = catalog()?;
    let mut out = io::stdout().lock();
    if mode == "catalog" {
        ensure!(args.next().is_none(), "{usage}");
        for c in controls.values() {
            writeln!(out, "{}", serde_json::to_string(c)?)?;
        }
        return Ok(());
    }
    let file = args.next().context(usage)?;
    let config: Config = serde_yaml::from_reader(fs::File::open(file)?)?;
    add_custom_controls(&config, &mut controls)?;
    if mode == "simulate" {
        let hours = args.next().context(usage)?.parse::<u64>()?;
        let flag = args.next();
        ensure!(
            hours > 0
                && hours <= MAX_HOUR
                && flag.as_deref().is_none_or(|v| v == "--all")
                && args.next().is_none(),
            "{usage}"
        );
        return simulation::run(config, controls, hours, flag.is_some(), out);
    }
    ensure!(
        matches!(mode.as_str(), "live" | "inventory" | "status")
            && args.next().as_deref() == Some("--state"),
        "{usage}"
    );
    let path = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let (mut store, saved) = Store::open(path, json!({"fleet_v1":config}))?;
    ensure!(mode == "live" || saved.is_some(), "No saved fleet");
    let fleet = Fleet::new(config, controls, saved)?;
    match mode.as_str() {
        "status" => status(&fleet, &mut out),
        "inventory" => {
            for (id, a) in &fleet.assets {
                writeln!(
                    out,
                    "{}",
                    json!({"asset":id,"control":a.control,"classification":a.describe(&fleet.controls),
                    "signals":a.signals,"samples":a.layer.samples,"last_hour":a.hour,"window_rmse":a.layer.last_rmse})
                )?;
            }
            Ok(())
        }
        _ => {
            // Both views share unchanged assets. Only the next edited asset can
            // diverge while the current checkpoint is being written.
            let mut committed = fleet.assets.clone();
            pipeline(
                move |tx| stream(fleet, io::stdin().lock(), tx),
                |(id, asset)| {
                    committed.insert(id, asset);
                    store.save(&committed)
                },
                out,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pressure_pauses_discovery_without_stopping_updates() {
        let mut f = Fleet::new(Config::default(), catalog().unwrap(), None).unwrap();
        let event = |hour| Event {
            asset: "x".into(),
            hour,
            control: Some("motor".into()),
            inputs: Map::from([("a".into(), 1.)]),
            wear: Some(0.3),
            ..Default::default()
        };
        assert!(f.update(event(0), Some(1)).is_err());
        f.update(
            Event {
                inputs: Map::new(),
                ..event(0)
            },
            None,
        )
        .unwrap();
        let row = f.update(event(1), Some(1)).unwrap().output();
        assert_eq!(row["skipped"], json!(["a"]));
        assert_eq!(row["samples"], 2);
        assert_eq!(
            f.update(event(2), Some(u64::MAX)).unwrap().output()["discovered"],
            json!(["a"])
        );
    }
}
