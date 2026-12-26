//! Paired synthetic availability experiment. Never dispatches real work.
pub(crate) mod world;
use super::{simulation::Plant, *};
use rand::{rngs::StdRng, Rng, SeedableRng};

const INTERVAL: u64 = 96;
const THRESHOLD: f64 = 0.7;
const CONFIRMATION: f64 = 0.5;
const OBSERVE: u64 = 4;
const REPAIR: u64 = 8;
const PLANNED: u64 = 1;

#[derive(Default, Serialize)]
struct Hours {
    work_hours: u64,
    planned_downtime: u64,
    repair_downtime: u64,
}
impl Hours {
    fn add(&mut self, other: &Self) {
        self.work_hours += other.work_hours;
        self.planned_downtime += other.planned_downtime;
        self.repair_downtime += other.repair_downtime;
    }
}

#[derive(Default)]
struct Machine {
    plant: Plant,
    running: u64,
    offline: u64,
    hours: Hours,
}
impl Machine {
    // A failure at the end of a running hour starts downtime next tick.
    // Count only hours actually spent offline within the requested horizon.
    fn step(&mut self, hour: u64, phase: usize, c: &Control) -> Option<Map<f64>> {
        if self.offline > 0 {
            if self.plant.wear >= 1. {
                self.hours.repair_downtime += 1;
            } else {
                self.hours.planned_downtime += 1;
            }
            self.offline -= 1;
            if self.offline == 0 {
                self.plant.wear = 0.;
                self.running = 0;
            }
            return None;
        }
        self.running += 1;
        self.hours.work_hours += 1;
        Some(self.plant.step(hour, phase, c))
    }
    fn schedule(&mut self, early: bool) {
        if self.plant.wear >= 1. {
            self.offline = REPAIR;
        } else if self.running >= INTERVAL || early {
            self.offline = PLANNED;
        }
    }
}

struct Pair {
    phase: usize,
    fixed: Machine,
    adaptive: Machine,
    last_wear: f64,
    model_service_requests: u64,
}
impl Pair {
    fn tick(&mut self, id: &str, hour: u64, fleet: &mut Fleet, free: Option<u64>) -> Result<()> {
        let control = &fleet.controls[id];
        if self.fixed.step(hour, self.phase, control).is_some() {
            self.fixed.schedule(false);
        }
        let Some(inputs) = self.adaptive.step(hour, self.phase, control) else {
            if self.adaptive.offline == 0 {
                self.last_wear = 0.;
                fleet.update(
                    Event {
                        asset: id.into(),
                        hour,
                        completed: vec![control.inspection.clone()],
                        ..Event::default()
                    },
                    free,
                )?;
            }
            return Ok(());
        };
        let wear = hour
            .is_multiple_of(OBSERVE)
            .then_some(self.adaptive.plant.wear);
        if let Some(w) = wear {
            self.last_wear = w;
        }
        let update = fleet.update(
            Event {
                asset: id.into(),
                hour,
                inputs,
                wear,
                ..Event::default()
            },
            free,
        )?;
        // Suppress stale pre-service predictions until fresh measured wear
        // corroborates the trend. Live review remains advisory.
        let predicted = !update.review.is_empty() && self.last_wear >= CONFIRMATION;
        self.adaptive.schedule(!update.due.is_empty() || predicted);
        if predicted && self.adaptive.plant.wear < 1. {
            self.model_service_requests += 1;
        }
        Ok(())
    }
}

#[derive(Default, Serialize)]
struct Summary {
    controls: usize,
    parameters: usize,
    fixed: Hours,
    adaptive: Hours,
    recovered_work_hours: i64,
    model_service_requests: u64,
}
impl Summary {
    fn include(&mut self, pair: &Pair, parameters: usize) {
        self.controls += 1;
        self.parameters += parameters;
        self.fixed.add(&pair.fixed.hours);
        self.adaptive.add(&pair.adaptive.hours);
        self.recovered_work_hours = self.adaptive.work_hours as i64 - self.fixed.work_hours as i64;
        self.model_service_requests += pair.model_service_requests;
    }
    fn print(&self, label: &str, out: &mut impl Write) -> Result<()> {
        writeln!(
            out,
            "{label:<20} {:>8} {:>10} {:>12} {:>12} {:>12}",
            self.controls,
            self.parameters,
            self.fixed.work_hours,
            self.adaptive.work_hours,
            self.recovered_work_hours
        )?;
        Ok(())
    }
}

#[derive(Serialize)]
pub(crate) struct Report {
    hours: u64,
    seed: u64,
    assumptions: Value,
    totals: Summary,
    by_industry: Map<Summary>,
    by_control: Map<Value>,
}

pub(crate) fn run(hours: u64, seed: u64, out: &mut impl Write) -> Result<Report> {
    let controls = catalog()?;
    ensure!(
        hours <= i64::MAX as u64 / controls.len() as u64,
        "Comparison duration too large"
    );
    let mut config = Config::default();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut pairs = Map::new();
    for (id, c) in &controls {
        config.assets.insert(
            id.clone(),
            Plan {
                control: id.clone(),
                tasks: Map::from([(
                    c.inspection.clone(),
                    Task {
                        interval: INTERVAL,
                        first_due: Some(INTERVAL - 1),
                        threshold: Some(THRESHOLD),
                        limit: None,
                    },
                )]),
            },
        );
        pairs.insert(
            id.clone(),
            Pair {
                phase: rng.gen_range(0..10000),
                fixed: Machine::default(),
                adaptive: Machine::default(),
                last_wear: 0.,
                model_service_requests: 0,
            },
        );
    }
    let mut fleet = Fleet::new(config, controls, None)?;
    let stride = hours.div_ceil(10);
    let mut totals = Summary::default();
    let mut industries: Map<Summary> = Map::new();
    for hour in 0..hours {
        let free = None; // no host-memory input to deterministic simulation
        for (id, pair) in &mut pairs {
            pair.tick(id, hour, &mut fleet, free)?;
        }
        let elapsed = hour + 1;
        if elapsed == 1 || elapsed % stride == 0 || elapsed == hours {
            totals = Summary::default();
            industries.clear();
            for (id, pair) in &pairs {
                let count = fleet.assets[id].signals.len();
                totals.include(pair, count);
                industries
                    .entry(fleet.controls[id].industry.clone())
                    .or_default()
                    .include(pair, count);
            }
            let ahead = industries
                .values()
                .filter(|s| s.recovered_work_hours > 0)
                .count();
            let behind = industries
                .values()
                .filter(|s| s.recovered_work_hours < 0)
                .count();
            let tied = industries.len() - ahead - behind;
            writeln!(out,
                "Fleet {elapsed}/{hours} h | {} controls | {} parameters | fixed {} h | adaptive {} h | recovered {:+} equipment-hours | industries {ahead} ahead, {tied} tied, {behind} behind",
                totals.controls,totals.parameters,totals.fixed.work_hours,totals.adaptive.work_hours,totals.recovered_work_hours
            )?;
            out.flush()?;
        }
    }
    let mut details = Map::new();
    for (id, pair) in &pairs {
        let industry = &fleet.controls[id].industry;
        let signals: Vec<_> = fleet.assets[id].signals.iter().map(|s| &s.key).collect();
        let mut summary = Summary::default();
        summary.include(pair, signals.len());
        details.insert(
            id.clone(),
            json!({"industry":industry,"signals":signals,"summary":summary}),
        );
    }
    Ok(Report {
        hours,
        seed,
        totals,
        by_industry: industries,
        by_control: details,
        assumptions: json!({
            "interval_hours": INTERVAL, "wear_threshold": THRESHOLD, "observe_every": OBSERVE,
            "minimum_measured_wear_for_review": CONFIRMATION,
            "planned_hours": PLANNED, "repair_hours": REPAIR
        }),
    })
}

impl Report {
    pub(crate) fn print(&self, out: &mut impl Write) -> Result<()> {
        writeln!(
            out,
            "\nSimulated equipment-hours across {} industries (adaptive minus fixed)",
            self.by_industry.len()
        )?;
        writeln!(
            out,
            "{:<20} {:>8} {:>10} {:>12} {:>12} {:>12}",
            "Industry", "Controls", "Parameters", "Fixed", "Adaptive", "Recovered"
        )?;
        for (industry, summary) in &self.by_industry {
            summary.print(industry, out)?;
        }
        self.totals.print("TOTAL", out)?;
        out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn downtime_begins_after_failure_and_stops_at_horizon() {
        let catalog = catalog().unwrap();
        let c = &catalog["motor"];
        let mut m = Machine::default();
        m.plant.wear = 0.999;
        m.step(0, 0, c);
        m.schedule(true);
        assert_eq!(m.hours.work_hours, 1);
        assert_eq!(m.hours.repair_downtime, 0);
        for hour in 1..=REPAIR {
            assert!(m.step(hour, 0, c).is_none());
            assert_eq!(m.hours.repair_downtime, hour);
        }
        assert_eq!(m.hours.planned_downtime, 0);
        assert_eq!(m.plant.wear, 0.);
        assert!(m.step(REPAIR + 1, 0, c).is_some());
    }
}
