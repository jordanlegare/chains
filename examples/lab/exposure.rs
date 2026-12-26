//! Per-family cumulative exposure regression fitted only to inspection labels.
use super::*;

const FIT: std::ops::Range<u64> = 300..364;
const DEV: std::ops::Range<u64> = 400..528;
const D: usize = 10;
type Features = [f64; D];
pub type Model = [Features; 6];

#[derive(Default)]
pub struct History {
    x: Features,
    previous: Option<f64>,
    last: f64,
}
impl History {
    pub(super) fn estimate(&mut self, r: &Reading, w: &Features) -> f64 {
        self.observe(r);
        predict(&self.x, w)
    }
    fn observe(&mut self, r: &Reading) {
        if r.age == 1 {
            *self = Self::default();
        }
        let age = r.age as f64 / 96.;
        self.x[0] = age;
        self.x[1] = age * age;
        if let Some([u, y, _]) = r.inputs {
            let travel = self.previous.map_or(0., |old| (y - old).abs());
            let terms = [u, u * u, u.powi(3), y, y * y, (u - y).abs(), travel];
            for (v, z) in self.x[2..9].iter_mut().zip(terms) {
                *v += z / 96.;
            }
            self.previous = Some(y);
        } else {
            self.x[9] += 1. / 96.;
            self.previous = None;
        }
        if let Some(w) = r.inspection {
            self.last = w;
        }
    }
    pub fn decide(&mut self, r: &Reading, w: &Features, threshold: f64) -> bool {
        self.observe(r);
        r.inputs.is_some()
            && (r.inspection.is_some_and(|v| v >= threshold)
                || (self.last >= 0.5 && predict(&self.x, w) >= threshold))
    }
}
fn predict(x: &Features, w: &Features) -> f64 {
    x.iter().zip(w).map(|(a, b)| a * b).sum()
}

// Iteratively reweighted ridge regression. Bound the influence of anomalous
// inspections without consulting the simulator's failure or shock flags.
pub(super) fn fit(data: &[(Features, f64)]) -> Features {
    let mut w = [0.; D];
    for pass in 0..6 {
        let mut a = [[0.; D + 1]; D];
        for (i, row) in a.iter_mut().enumerate() {
            row[i] = 0.0001;
        }
        for (x, y) in data {
            let weight = if pass == 0 {
                1.
            } else {
                (0.025 / (predict(x, &w) - y).abs()).min(1.)
            };
            for (i, row) in a.iter_mut().enumerate() {
                for j in 0..D {
                    row[j] += weight * x[i] * x[j];
                }
                row[D] += weight * x[i] * y;
            }
        }
        // Positive ridge term keeps the small normal system positive definite.
        for i in 0..D {
            let diag = a[i][i];
            for v in &mut a[i] {
                *v /= diag;
            }
            let pivot = a[i];
            for (j, row) in a.iter_mut().enumerate() {
                if j != i {
                    let scale = row[i];
                    for (v, p) in row.iter_mut().zip(pivot) {
                        *v -= scale * p;
                    }
                }
            }
        }
        w = a.map(|row| row[D]);
    }
    w
}
fn train() -> Model {
    let mut rows: [Vec<(Features, f64)>; 6] = std::array::from_fn(|_| Vec::new());
    for seed in FIT {
        let loads = plant::workloads(seed, OUTPUT);
        for (i, samples) in rows.iter_mut().enumerate() {
            let mut plant = Plant::default();
            let mut history = History::default();
            for load in &loads {
                let (r, t) = plant.step(i, load);
                history.observe(&r);
                if let Some(label) = r.inspection {
                    samples.push((history.x, label));
                }
                if t.failed || r.age >= 96 {
                    plant.service();
                }
            }
        }
    }
    rows.map(|data| fit(&data))
}

const TEST: std::ops::Range<u64> = 2000..2512;
const GRID: [u16; 15] = [
    900, 920, 930, 935, 940, 945, 950, 955, 960, 965, 970, 975, 980, 985, 990,
];
const PUBLISHED: f64 = 0.94;
#[derive(Default, Clone, Copy, serde::Serialize)]
struct Stats {
    cost: f64,
    failures: usize,
    deadlines: usize,
}
impl Stats {
    fn objective(&self) -> f64 {
        self.cost + 100. * self.deadlines as f64
    }
}

fn curve(loads: &[Vec<Load>], model: Option<&Model>) -> Result<Vec<[Stats; 6]>> {
    let policy = if model.is_some() {
        "exposure"
    } else {
        "rate_only"
    };
    let mut scores = vec![];
    for k in GRID {
        let mut row = [Stats::default(); 6];
        for (i, total) in row.iter_mut().enumerate() {
            for l in loads {
                let s = run_asset(l, policy, k as f64 / 1000., model, i)?;
                total.cost += s.cost;
                total.failures += s.failures;
                total.deadlines += s.deadline_violations;
            }
        }
        scores.push(row);
    }
    Ok(scores)
}
fn choose(curve: &[[Stats; 6]], caps: &[Stats; 6]) -> Result<[f64; 6]> {
    let mut thresholds = [0.; 6];
    for i in 0..6 {
        // Require no excess development failures for each family individually.
        let (k, _) = GRID
            .into_iter()
            .zip(curve)
            .filter(|(_, row)| row[i].failures <= caps[i].failures)
            .min_by(|(_, a), (_, b)| a[i].objective().total_cmp(&b[i].objective()))
            .context("no admissible threshold for family")?;
        thresholds[i] = k as f64 / 1000.;
    }
    Ok(thresholds)
}

pub fn evaluate() -> Result<Value> {
    let model = train();
    let loads = DEV.map(|s| plant::workloads(s, OUTPUT)).collect::<Vec<_>>();
    let rate = curve(&loads, None)?;
    let exposure = curve(&loads, Some(&model))?;
    let caps = &rate[GRID.iter().position(|&k| k == 940).unwrap()];
    let family_rate = choose(&rate, caps)?;
    let selected = choose(&exposure, caps)?;
    let loss = |row: &[Stats; 6]| row.iter().map(Stats::objective).sum::<f64>();
    let global = GRID
        .into_iter()
        .zip(&rate)
        .min_by(|(_, a), (_, b)| loss(a).total_cmp(&loss(b)))
        .unwrap()
        .0 as f64
        / 1000.;
    let policies = [
        ("fixed", [0.7; 6]),
        ("condition", [0.7; 6]),
        ("chains", [0.7; 6]),
        ("tuned_condition", [0.80; 6]),
        ("retuned_condition", [0.82; 6]),
        ("rate_only", [PUBLISHED; 6]),
        ("retuned_rate", [global; 6]),
        ("family_rate", family_rate),
        ("matched_rate", selected),
        ("exposure", selected),
    ];
    let mut trials = vec![];
    for seed in TEST {
        let loads = plant::workloads(seed, OUTPUT);
        let mut scores = std::collections::BTreeMap::new();
        for (name, thresholds) in policies {
            let policy = match name {
                "retuned_rate" | "family_rate" | "matched_rate" => "rate_only",
                "tuned_condition" | "retuned_condition" => "condition",
                _ => name,
            };
            let s = run_with_model(
                &loads,
                policy,
                thresholds,
                (policy == "exposure").then_some(&model),
            )?;
            ensure!(s.output == CONTROLS.len() * OUTPUT, "unequal batches");
            scores.insert(name, s);
        }
        trials.push((seed, scores));
    }
    let mut comparisons = std::collections::BTreeMap::new();
    for (name, _) in policies {
        if name == "exposure" {
            continue;
        }
        let pairs = trials
            .iter()
            .map(|(_, s)| (&s["exposure"], &s[name]))
            .collect::<Vec<_>>();
        comparisons.insert(name, challenge::compare(&pairs));
    }
    let required = [
        "tuned_condition",
        "retuned_condition",
        "rate_only",
        "retuned_rate",
        "family_rate",
    ];
    let passes = required.iter().all(|&k| comparisons[k].passes);
    let thresholds = policies
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();
    Ok(
        json!({"scenario":"synthetic-batches-v1","controls":CONTROLS,"batches_per_control":OUTPUT,
        "fit_seeds":FIT.collect::<Vec<_>>(),"development_seeds":DEV.collect::<Vec<_>>(),
        "weights":model,"thresholds":thresholds,"grid":GRID.map(|k|k as f64/1000.),
        "development":{"rate_only":rate,"exposure":exposure},
        "exposure_minus_baseline_95":comparisons,"required":required,"passes":passes,
        "trials":trials.into_iter().map(|(seed,scores)|json!({"seed":seed,"scores":scores})).collect::<Vec<_>>()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaps_and_service_cannot_reuse_stale_confirmation() {
        let mut h = History::default();
        let mut w = [0.; D];
        w[0] = 2.;
        let reading = |age, inspection| Reading {
            age,
            inputs: Some([0.6, 0.5, age as f64 / 96.]),
            inspection,
        };
        assert!(!h.decide(&reading(48, None), &w, 0.94));
        assert!(h.decide(&reading(60, Some(0.6)), &w, 0.94));
        assert!(!h.decide(
            &Reading {
                age: 61,
                inputs: None,
                inspection: None
            },
            &w,
            0.94
        ));
        h.decide(&reading(1, None), &w, 0.94);
        assert_eq!(h.x[9], 0.);
        assert_eq!(h.last, 0.);
        assert!(!h.decide(&reading(48, None), &w, 0.94));
    }

    #[test]
    fn robust_fit_with_redundant_features() {
        let mut samples = Vec::new();
        for n in 1..=100 {
            let mut x = [0.; D];
            x[0] = n as f64 / 100.;
            x[1] = x[0];
            samples.push((x, if n == 5 { 1. } else { 0.7 * x[0] }));
        }
        let w = fit(&samples);
        assert!(w.iter().all(|v| v.is_finite()));
        assert!((predict(&samples[99].0, &w) - 0.7).abs() < 0.001);
    }

    #[test]
    fn thresholds_respect_failure_limits() {
        let caps = [Stats::default(); 6];
        let mut curve = vec![caps; GRID.len()];
        curve[0][1].failures = 1;
        assert_eq!(choose(&curve, &caps).unwrap()[1], 0.92);
        for row in &mut curve {
            row[1].failures = 1;
        }
        assert!(choose(&curve, &caps).is_err());
    }

    #[test]
    fn reported_gate_matches_paired_scores() -> Result<()> {
        let report: Value = serde_json::from_str(include_str!("../../reports/exposure.json"))?;
        let rows = report["trials"].as_array().unwrap();
        assert_eq!(rows.len(), TEST.count());
        let mut scores = vec![];
        for (row, seed) in rows.iter().zip(TEST) {
            assert_eq!(row["seed"], seed);
            scores.push(serde_json::from_value::<
                std::collections::BTreeMap<String, Score>,
            >(row["scores"].clone())?);
        }
        for row in &scores {
            for s in row.values() {
                assert_eq!(s.output, OUTPUT * CONTROLS.len());
                assert_eq!(s.downtime, s.planned + 8 * s.failures);
                assert_eq!(s.cost, s.cost_units());
            }
        }
        let mut passed = true;
        for name in [
            "tuned_condition",
            "retuned_condition",
            "rate_only",
            "retuned_rate",
            "family_rate",
            "matched_rate",
        ] {
            let pairs = scores
                .iter()
                .map(|s| (&s["exposure"], &s[name]))
                .collect::<Vec<_>>();
            let result = challenge::compare(&pairs);
            assert_eq!(report["exposure_minus_baseline_95"][name], json!(result));
            if name != "matched_rate" {
                passed &= result.passes;
            }
        }
        assert_eq!(report["passes"], passed);
        Ok(())
    }

    #[test]
    fn held_out_seeds_are_disjoint() {
        assert_eq!(TEST.count(), 512);
        assert!(FIT.end <= DEV.start && DEV.end <= TEST.start && TEST.start >= 1064);
    }
}
