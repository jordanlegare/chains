//! Fresh-seed paired cost comparison, independent of the published bench.
use super::*;

const DEV: std::ops::Range<u64> = 200..216;
const TEST: std::ops::Range<u64> = 1000..1064;
const GRID: [f64; 10] = [0.70, 0.75, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92, 0.94];
const CANDIDATE: &str = "chains_projection";

fn search(policy: &str) -> Result<(f64, Value)> {
    let mut best = (f64::INFINITY, 0.);
    let mut curve = Vec::new();
    for threshold in GRID {
        let mut loss = 0.;
        for seed in DEV {
            let s = run(&plant::workloads(seed, OUTPUT), policy, threshold)?;
            loss += s.cost + 100. * s.deadline_violations as f64;
        }
        if loss < best.0 {
            best = (loss, threshold);
        }
        curve.push(json!({"threshold":threshold,"penalized_cost":loss}));
    }
    Ok((best.1, json!(curve)))
}

#[derive(serde::Serialize)]
pub(super) struct Comparison {
    mean_cost_delta: f64,
    low: f64,
    high: f64,
    wins: usize,
    failure_delta: i64,
    false_alarm_delta: i64,
    deadline_delta: i64,
    planned_delta: i64,
    pub(super) passes: bool,
}
pub(super) fn compare(pairs: &[(&Score, &Score)]) -> Comparison {
    // Two-sided t interval across independent seeds. Six assets share shocks.
    let critical = match pairs.len() {
        64 => 1.99834,
        512 => 1.96462,
        _ => panic!("missing t critical value"),
    };
    let n = pairs.len() as f64;
    let delta = |field: fn(&Score) -> usize| {
        pairs
            .iter()
            .map(|(a, b)| field(a) as i64 - field(b) as i64)
            .sum::<i64>()
    };
    let costs = pairs
        .iter()
        .map(|(a, b)| a.cost - b.cost)
        .collect::<Vec<_>>();
    let mean = costs.iter().sum::<f64>() / n;
    let half =
        critical * (costs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ((n - 1.) * n)).sqrt();
    let failure_delta = delta(|s| s.failures);
    let false_alarm_delta = delta(|s| s.false_alarms);
    let deadline_delta = delta(|s| s.deadline_violations);
    Comparison {
        mean_cost_delta: mean,
        low: mean - half,
        high: mean + half,
        wins: costs.iter().filter(|&&x| x < 0.).count(),
        failure_delta,
        false_alarm_delta,
        deadline_delta,
        planned_delta: delta(|s| s.planned),
        passes: mean + half < 0.
            && failure_delta <= 0
            && false_alarm_delta <= 0
            && deadline_delta <= 0
            && pairs
                .iter()
                .all(|(a, b)| a.output == b.output && a.output == OUTPUT * CONTROLS.len()),
    }
}

pub fn evaluate() -> Result<Value> {
    let published = tune()?;
    let (condition, condition_curve) = search("condition")?;
    let (candidate, candidate_curve) = search(CANDIDATE)?;
    let (rate, rate_curve) = search("rate_only")?;
    let policies = [
        ("fixed", 0.7),
        ("condition", 0.7),
        ("chains", 0.7),
        ("tuned_condition", published),
        ("retuned_condition", condition),
        ("rate_only", rate),
        ("rate_at_candidate_threshold", candidate),
        ("condition_at_candidate_threshold", candidate),
        (CANDIDATE, candidate),
    ];
    let mut trials = Vec::new();
    for seed in TEST {
        let loads = plant::workloads(seed, OUTPUT);
        let mut scores = std::collections::BTreeMap::new();
        for (name, threshold) in policies {
            let policy = match name {
                "retuned_condition" | "tuned_condition" | "condition_at_candidate_threshold" => {
                    "condition"
                }
                "rate_at_candidate_threshold" => "rate_only",
                _ => name,
            };
            let s = run(&loads, policy, threshold)?;
            ensure!(s.output == CONTROLS.len() * OUTPUT, "unequal output");
            scores.insert(name, s);
        }
        trials.push((seed, scores));
    }
    let mut comparisons = std::collections::BTreeMap::new();
    for (name, _) in policies {
        if name == CANDIDATE {
            continue;
        }
        let pairs = trials
            .iter()
            .map(|(_, s)| (&s[CANDIDATE], &s[name]))
            .collect::<Vec<_>>();
        comparisons.insert(name, compare(&pairs));
    }
    let passed = comparisons["tuned_condition"].passes && comparisons["retuned_condition"].passes;
    let thresholds = policies
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();
    Ok(
        json!({"scenario":"synthetic-batches-v1","batches_per_control":OUTPUT,
        "controls":CONTROLS,"candidate":CANDIDATE,"thresholds":thresholds,"development_seeds":DEV.collect::<Vec<_>>(),
        "published_tuning_seeds":[100,101,102,103],
        "search":{"condition":condition_curve,"chains_projection":candidate_curve,"rate_only":rate_curve},
        "candidate_minus_baseline_95":comparisons,"beats_both_condition_baselines":passed,
        "trials":trials.into_iter().map(|(seed,scores)|json!({"seed":seed,"scores":scores})).collect::<Vec<_>>()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forecast_uses_only_current_cycle_readings() -> Result<()> {
        let mut advisor = Advisor::new()?;
        let reading = |age, inspection| Reading {
            age,
            inputs: Some([0.5, 0.4, age as f64 / 96.]),
            inspection,
        };
        assert!(!advisor.decide(CANDIDATE, 0, 0, &reading(48, Some(0.8)), 0.9)?);
        assert_eq!(advisor.project(48, Some(1.)), 0.8);
        assert!((advisor.project(60, None) - 1.).abs() < 1e-10);
        assert!((advisor.project(60, Some(0.)) - 0.95).abs() < 1e-10);
        let gap = Reading {
            age: 60,
            inputs: None,
            inspection: None,
        };
        assert!(!advisor.decide(CANDIDATE, 0, 1, &gap, 0.9)?);
        assert!(advisor.decide(CANDIDATE, 0, 2, &reading(61, None), 0.9)?);
        assert!(!advisor.decide(CANDIDATE, 0, 3, &reading(1, None), 0.9)?);
        assert_eq!(advisor.project(2, Some(1.)), 0.);
        Ok(())
    }

    #[test]
    fn cost_alone_cannot_pass() {
        let baseline = Score {
            cost: 100.,
            output: 7200,
            ..Score::default()
        };
        let mut candidate = Score {
            cost: 99.,
            output: 7200,
            ..Score::default()
        };
        let passes = |c: &Score| compare(&[(c, &baseline); 64]).passes;
        assert!(passes(&candidate));
        assert!(!passes(&baseline));
        candidate.failures = 1;
        assert!(!passes(&candidate));
        candidate.failures = 0;
        candidate.deadline_violations = 1;
        assert!(!passes(&candidate));
        candidate.deadline_violations = 0;
        candidate.false_alarms = 1;
        assert!(!passes(&candidate));
        candidate.false_alarms = 0;
        candidate.output -= 1;
        assert!(!passes(&candidate));
    }

    #[test]
    fn saved_comparisons_match_individual_trials() -> Result<()> {
        let report: Value = serde_json::from_str(include_str!("../../reports/challenge.json"))?;
        let trials = report["trials"].as_array().unwrap();
        assert_eq!(trials.len(), TEST.count());
        let mut scores = Vec::new();
        for (trial, seed) in trials.iter().zip(TEST) {
            assert_eq!(trial["seed"], seed);
            scores.push(serde_json::from_value::<
                std::collections::BTreeMap<String, Score>,
            >(trial["scores"].clone())?);
        }
        for (name, result) in report["candidate_minus_baseline_95"].as_object().unwrap() {
            let pairs = scores
                .iter()
                .map(|s| (&s[CANDIDATE], &s[name]))
                .collect::<Vec<_>>();
            assert_eq!(json!(compare(&pairs)), *result);
        }
        let results = &report["candidate_minus_baseline_95"];
        assert_eq!(
            report["beats_both_condition_baselines"],
            results["tuned_condition"]["passes"] == true
                && results["retuned_condition"]["passes"] == true
        );
        Ok(())
    }

    #[test]
    fn seeds_do_not_overlap() {
        assert_eq!(TEST.count(), 64);
        assert!(TEST
            .into_iter()
            .all(|s| !DEV.contains(&s) && !(100..104).contains(&s) && s >= 16));
    }
}
