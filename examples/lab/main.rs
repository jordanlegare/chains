//! Opt-in research harness. All interventions are accounting entries.
mod adapter;
mod challenge;
mod equipment;
mod exposure;
mod model;
mod plant;
mod replay;
mod study;
mod sustained;
use anyhow::{ensure, Context, Result};
use industry::FleetKernel;
use plant::{Load, Plant, Reading, CONTROLS};
use serde_json::{json, Value};

const POLICIES: [&str; 8] = [
    "fixed",
    "condition",
    "chains",
    "ewma",
    "rls",
    "kalman",
    "oracle",
    "tuned_condition",
];
const OUTPUT: usize = 1200;
const SEEDS: usize = 16;

struct Advisor {
    kernel: FleetKernel,
    last: f64,
    inspected_at: u64,
    ewma: f64,
    slope: f64,
    covariance: f64,
    estimate: f64,
    variance: f64,
}
impl Advisor {
    fn new() -> Result<Self> {
        Ok(Self {
            kernel: FleetKernel::from_yaml("observe_every: 12\n")?,
            last: 0.,
            inspected_at: 0,
            ewma: 0.,
            slope: 0.,
            covariance: 1.,
            estimate: 0.,
            variance: 0.,
        })
    }
    // Anchor each forecast to the last observed wear. Limit the kernel's
    // correction to a quarter of the extrapolated increment in either direction.
    fn project(&self, age: u64, prediction: Option<f64>) -> f64 {
        if self.inspected_at == 0 {
            return 0.;
        }
        let elapsed = (age - self.inspected_at) as f64;
        let increment = self.last * elapsed / self.inspected_at as f64;
        let projected = self.last + increment;
        let limit = 0.25 * increment;
        projected + (prediction.unwrap_or(projected) - projected).clamp(-limit, limit)
    }
    fn decide(
        &mut self,
        policy: &str,
        i: usize,
        h: usize,
        r: &Reading,
        threshold: f64,
    ) -> Result<bool> {
        if r.age == 1 {
            self.last = 0.;
            self.inspected_at = 0;
            self.ewma = 0.;
            self.estimate = 0.;
            self.variance = 0.;
        }
        self.estimate += 0.01;
        self.variance += 0.0001;
        let age = r.age as f64;
        if let Some(w) = r.inspection {
            self.last = w;
            self.inspected_at = r.age;
            self.ewma += 0.7 * (w / age - self.ewma);
            // Scalar forgetting-factor RLS for wear versus service age.
            let gain = self.covariance * age / (0.98 + age * age * self.covariance);
            self.slope += gain * (w - age * self.slope);
            self.covariance = (1. - gain * age) * self.covariance / 0.98;
            let k = self.variance / (self.variance + 0.0004);
            self.estimate += k * (w - self.estimate);
            self.variance *= 1. - k;
        }
        if policy == "fixed" || r.inputs.is_none() {
            return Ok(false);
        }
        let measured = r.inspection.is_some_and(|v| v >= threshold);
        let estimate = match policy {
            "chains" | "chains_projection" => {
                let [demand, response, age] = r.inputs.unwrap();
                let row = self.kernel.update(
                    json!({"asset":"trial","control":CONTROLS[i],"hour":h,
                    "inputs":{"demand":demand,"response":response,"age":age},"wear":r.inspection}),
                    None,
                )?;
                let prediction = row["predicted_wear"]
                    .as_f64()
                    .context("missing prediction")?;
                if policy == "chains_projection" {
                    self.project(r.age, Some(prediction))
                } else {
                    prediction
                }
            }
            "rate_only" => self.project(r.age, None),
            "ewma" => age * self.ewma,
            "rls" => age * self.slope,
            "kalman" => self.estimate,
            _ => return Ok(measured),
        };
        Ok(measured || (self.last >= 0.5 && estimate >= threshold))
    }
}

#[derive(Default, serde::Serialize, serde::Deserialize, Debug, PartialEq)]
struct Score {
    output: usize,
    planned: usize,
    failures: usize,
    false_alarms: usize,
    inspections: usize,
    downtime: usize,
    cost: f64,
    deadline_violations: usize,
}
impl Score {
    fn cost_units(&self) -> f64 {
        (self.planned * 2 + self.failures * 20 + self.downtime) as f64
            + 0.05 * self.inspections as f64
    }
}
fn run(loads: &[Load], policy: &str, threshold: f64) -> Result<Score> {
    run_with_model(loads, policy, [threshold; 6], None)
}
fn run_with_model(
    loads: &[Load],
    policy: &str,
    thresholds: [f64; 6],
    model: Option<&exposure::Model>,
) -> Result<Score> {
    ensure!(
        model.is_some() == (policy == "exposure"),
        "exposure policy requires fitted weights"
    );
    let mut total = Score::default();
    for (i, threshold) in thresholds.into_iter().enumerate() {
        let score = run_asset(loads, policy, threshold, model, i)?;
        total.output += score.output;
        total.planned += score.planned;
        total.failures += score.failures;
        total.inspections += score.inspections;
        total.downtime += score.downtime;
        total.false_alarms += score.false_alarms;
        total.deadline_violations += score.deadline_violations;
    }
    total.cost = total.cost_units();
    Ok(total)
}
fn run_asset(
    loads: &[Load],
    policy: &str,
    threshold: f64,
    model: Option<&exposure::Model>,
    i: usize,
) -> Result<Score> {
    let mut s = Score::default();
    let mut plant = Plant::default();
    let mut advisor = Advisor::new()?;
    let mut history = exposure::History::default();

    for (h, l) in loads.iter().enumerate() {
        let (r, t) = plant.step(i, l);
        // One completed batch per operating step. Repairs delay the next batch.
        s.output += 1;
        s.inspections +=
            usize::from(policy != "fixed" && policy != "oracle" && r.inspection.is_some());
        let early = if let Some(model) = model {
            history.decide(&r, &model[i], threshold)
        } else if policy == "oracle" {
            t.wear >= 0.96
        } else {
            advisor.decide(policy, i, h, &r, threshold)?
        };
        if t.failed {
            s.failures += 1;
            s.downtime += 8;
        } else if r.age >= 96 || early {
            s.false_alarms += usize::from(r.age < 96 && t.wear < 0.5);
            s.planned += 1;
            s.downtime += 1;
        } else {
            continue;
        }
        plant.service();
    }
    s.deadline_violations = usize::from(s.downtime * 10 > loads.len());
    s.cost = s.cost_units();
    Ok(s)
}
fn tune() -> Result<f64> {
    let mut best = (f64::INFINITY, 0.);
    for threshold in [0.6, 0.7, 0.8, 0.9] {
        let mut cost = 0.;
        for seed in 100..104 {
            let score = run(&plant::workloads(seed, OUTPUT), "condition", threshold)?;
            cost += score.cost + 100. * score.deadline_violations as f64;
        }
        if cost < best.0 {
            best = (cost, threshold);
        }
    }
    Ok(best.1)
}
fn benchmark() -> Result<Value> {
    let threshold = tune()?;
    let mut trials = vec![];
    let mut deltas = [[0.; SEEDS]; POLICIES.len()];
    let mut versus_condition = [0.; SEEDS];
    let mut models = vec![];
    for seed in 0..SEEDS {
        let loads = plant::workloads(seed as u64, OUTPUT);
        let mut scores = vec![];
        for (i, p) in POLICIES.iter().enumerate() {
            let score = run(
                &loads,
                p,
                if *p == "tuned_condition" {
                    threshold
                } else {
                    0.7
                },
            )?;
            ensure!(score.output == 6 * OUTPUT, "unequal output");
            scores.push(score);
            deltas[i][seed] = scores[i].cost - scores[0].cost;
        }
        versus_condition[seed] = scores[2].cost - scores[1].cost;
        trials.push(json!({"seed":seed,"scores":scores}));
    }
    for (i, control) in CONTROLS.iter().enumerate() {
        let mut plant = Plant::default();
        let mut rows = vec![];
        for l in plant::workloads(42, 12000) {
            let (r, t) = plant.step(i, &l);
            rows.push((r.inputs, r.inspection));
            if t.failed || r.age == 96 {
                plant.service();
            }
        }
        models.push(json!({"control":control,"metrics":model::evaluate(555,&rows)}));
    }
    // Two-sided Student t critical value for 16 paired seeds (15 df).
    let interval = |xs: [f64; 16]| {
        let mean = xs.iter().sum::<f64>() / SEEDS as f64;
        let half = 2.13145
            * (xs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ((SEEDS - 1) * SEEDS) as f64)
                .sqrt();
        json!({"mean":mean,"low":mean-half,"high":mean+half})
    };
    Ok(
        json!({"scenario":"synthetic-batches-v1","controls":CONTROLS,"units":plant::UNITS,
        "batches_per_control":OUTPUT,"policies":POLICIES,"tuned_threshold":threshold,
        "trials":trials,"paired_cost_minus_fixed_95":deltas.map(interval),"chains_minus_condition_95":interval(versus_condition),"forecast":models}),
    )
}
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let result = match args.as_slice() {
        [mode] if mode == "exposure" => exposure::evaluate()?,
        [mode] if mode == "challenge" => challenge::evaluate()?,
        [mode] if mode == "bench" => benchmark()?,
        [mode, path] if mode == "study" => return study::run(path, false),
        [mode, path] if mode == "replicate" => return study::run(path, true),
        [mode, path] if mode == "forecast" => study::forecast(path)?,
        [mode, path] if mode == "equipment" => equipment::evaluate(path)?,
        [mode] if mode == "adapt" => return study::next::run(false, false),
        [mode]
            if matches!(
                mode.as_str(),
                "unified" | "develop" | "confirm" | "joint" | "integrated"
            ) =>
        {
            return study::next::unified(mode)
        }
        [mode] if mode == "followup" => return study::next::run(true, false),
        [mode] if mode == "holdout" => return study::next::run(true, true),
        [mode] if mode == "freeze" => study::freeze()?,
        [mode] if mode == "sustained" => sustained::run()?,
        [mode] if mode == "scale" => replay::scale()?,
        [mode, path] if mode == "compressor" => {
            adapter::read(std::io::BufReader::new(std::fs::File::open(path)?))?
        }
        [mode, path] if mode == "replay" => replay::read(std::fs::File::open(path)?)?,
        [mode, path] if mode == "audit" => replay::audit(std::fs::File::open(path)?)?,
        _ => {
            anyhow::bail!("expected integrated | joint | unified | confirm | develop | equipment CSV | holdout | followup | adapt | exposure | challenge | bench | scale | sustained | freeze | study MODEL | replicate MODEL | forecast MODEL | compressor JSONL | replay CSV | audit CSV")
        }
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_replay() -> Result<()> {
        for p in POLICIES {
            let a = run(&plant::workloads(8, 200), p, 0.7)?;
            assert_eq!(a, run(&plant::workloads(8, 200), p, 0.7)?);
            assert_eq!(a.output, 1200);
            assert_eq!(a.downtime, a.planned + 8 * a.failures);
        }
        Ok(())
    }
}
