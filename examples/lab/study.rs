//! Frozen neural residuals on the original exposure regression.
pub mod next;
use super::*;
use model::Chain;
use serde::{Deserialize, Serialize};
type Window = [[f64; 3]; 2];
#[derive(Serialize, Deserialize)]
pub struct Frozen {
    weights: exposure::Model,
    exposure: [f64; 6],
    rate: [f64; 6],
    neural: [f64; 6],
    nets: Vec<Chain>,
    tuning: Vec<Value>,
}
#[derive(Default)]
struct History {
    base: exposure::History,
    last: f64,
    age: u64,
    previous: [f64; 3],
}
impl History {
    // This path never sees failure flags or latent wear. Update the inspection
    // anchor only after forming a forecast for the current label.
    fn features(&mut self, r: &Reading, w: &[f64; 10]) -> (Window, f64) {
        if r.age == 1 {
            *self = Self::default();
        }
        let base = self.base.estimate(r, w);
        let rate = self.last * r.age as f64 / self.age.max(1) as f64;
        let x = [
            base,
            r.age as f64 / 96.,
            if self.age > 0 {
                (rate - base).clamp(-0.1, 0.1) * 10.
            } else {
                0.
            },
        ];
        let pair = [self.previous, x];
        self.previous = x;
        if let Some(v) = r.inspection {
            self.last = v;
            self.age = r.age;
        }
        (pair, base)
    }
}
#[derive(Default)]
struct Trial {
    score: Score,
    abstain: usize,
    errors: Vec<(usize, f64)>,
}
fn request(r: &Reading, last: f64, threshold: f64, estimate: Option<f64>) -> bool {
    r.inputs.is_some()
        && (r.inspection.is_some_and(|w| w >= threshold)
            || (last >= 0.5 && estimate.is_some_and(|v| v >= threshold)))
}
fn trial(loads: &[Load], i: usize, f: &Frozen, policy: &str, threshold: f64) -> Result<Trial> {
    let mut out = Trial::default();
    let s = &mut out.score;
    let mut plant = Plant::default();
    let mut hist = History::default();
    let mut offset = 0.;
    for (h, l) in loads.iter().enumerate() {
        let (r, t) = plant.step(i, l);
        s.output += 1;
        s.inspections += usize::from(r.inspection.is_some() && policy != "fixed");
        let (x, base) = hist.features(&r, &f.weights[i]);
        let forecast = match policy {
            "neural" | "adaptive" => base + f.nets[i].correction(x) + offset,
            "exposure" | "matched" => base,
            "rate" => hist.last * r.age as f64 / hist.age.max(1) as f64,
            _ => 0.,
        };
        if let Some(w) = r.inspection {
            let error = w - forecast;
            out.errors.push((h, error.abs()));
            if policy == "adaptive" {
                offset = (offset + 0.4 * error.clamp(-0.08, 0.08)).clamp(-0.3, 0.3);
            }
        }
        let available = r.inputs.is_some();
        out.abstain += usize::from(!available && policy != "fixed");
        let early = policy != "fixed" && request(&r, hist.last, threshold, Some(forecast));
        if t.failed {
            s.failures += 1;
            s.downtime += 8;
        } else if r.age >= 96 || early {
            s.planned += 1;
            s.downtime += 1;
            s.false_alarms += usize::from(r.age < 96 && t.wear < 0.5);
        } else {
            continue;
        }
        plant.service();
    }
    s.deadline_violations = usize::from(s.downtime * 10 > loads.len());
    s.cost = s.cost_units();
    ensure!(s.output == OUTPUT, "unequal output");
    Ok(out)
}
pub fn freeze() -> Result<Value> {
    let old: Value = serde_json::from_str(include_str!("../../reports/exposure.json"))?;
    let mut f = Frozen {
        weights: serde_json::from_value(old["weights"].clone())?,
        exposure: serde_json::from_value(old["thresholds"]["exposure"].clone())?,
        rate: serde_json::from_value(old["thresholds"]["family_rate"].clone())?,
        neural: [0.; 6],
        nets: vec![],
        tuning: vec![],
    };
    let train = (3000..3064)
        .map(|seed| plant::workloads(seed, OUTPUT))
        .collect::<Vec<_>>();
    let dev = (3100..3228)
        .map(|seed| plant::workloads(seed, OUTPUT))
        .collect::<Vec<_>>();
    for i in 0..6 {
        let mut samples = vec![];
        for loads in &train {
            let mut p = Plant::default();
            let mut hist = History::default();
            for l in loads {
                let (r, t) = p.step(i, l);
                let (x, base) = hist.features(&r, &f.weights[i]);
                if let Some(w) = r.inspection {
                    samples.push((x, 0.5 + 8. * (w - base).clamp(-0.04, 0.04)));
                }
                if t.failed || r.age == 96 {
                    p.service();
                }
            }
        }
        f.nets.push(Chain::residual(&samples));
        let mut best = (usize::MAX, f64::INFINITY, 0.);
        for k in (920..=980).step_by(5) {
            let threshold = k as f64 / 1000.;
            let mut cost = 0.;
            let mut failures = 0;
            let mut deadlines = 0;
            for loads in &dev {
                let s = trial(loads, i, &f, "neural", threshold)?.score;
                cost += s.cost;
                failures += s.failures;
                deadlines += s.deadline_violations;
            }
            f.tuning.push(json!({"family":CONTROLS[i],"threshold":threshold,"cost":cost,"failures":failures,"deadlines":deadlines}));
            let loss = cost + 100. * deadlines as f64;
            if threshold <= 0.965 && (failures, loss) < (best.0, best.1) {
                best = (failures, loss, threshold);
            }
        }
        f.neural[i] = best.2;
    }
    Ok(serde_json::to_value(f)?)
}

fn load(path: &str) -> Result<Frozen> {
    let f: Frozen = serde_json::from_reader(std::fs::File::open(path)?)?;
    ensure!(
        f.nets.len() == CONTROLS.len()
            && f.nets.iter().all(Chain::valid_width)
            && f.neural
                .iter()
                .chain(&f.exposure)
                .chain(&f.rate)
                .all(|v| (0.0..=1.).contains(v)),
        "invalid frozen study"
    );
    Ok(f)
}
fn recovery(errors: &[(usize, f64)]) -> Option<usize> {
    // First three consecutive inspections within five percentage points.
    errors
        .windows(3)
        .find(|w| w[0].0 >= 600 && w.iter().all(|e| e.1 <= 0.05))
        .map(|w| w[2].0 - 600)
}
pub fn run(path: &str, replicate: bool) -> Result<()> {
    let f = load(path)?;

    let mut out = csv::Writer::from_writer(std::io::stdout().lock());
    out.write_record("scenario,severity,seed,family,policy,output,planned,failures,false_alarms,inspections,downtime,cost,deadlines,abstain,post_labels,post_error,recovery".split(','))?;
    for name in [
        "nominal",
        "square",
        "high",
        "cycling",
        "nonlinear",
        "noise",
        "bias",
        "drift",
        "burst",
        "combined",
        "step",
        "ramp",
    ] {
        if replicate && name != "nominal" {
            continue;
        }
        let levels = if matches!(name, "noise" | "bias" | "drift" | "burst" | "combined") {
            1..=2
        } else {
            0..=0
        };
        for level in levels {
            let seeds = match name {
                "nominal" if replicate => 7000..9048,
                "nominal" => 4000..4512,
                "step" | "ramp" => 6200..6264,
                _ => 5000..5064,
            };
            for seed in seeds {
                let loads = plant::scenario(seed, name, level);
                for (i, control) in CONTROLS.iter().enumerate() {
                    for (policy, t) in [
                        ("fixed", 1.),
                        ("condition", 0.7),
                        ("condition80", 0.8),
                        ("condition82", 0.82),
                        ("rate", f.rate[i]),
                        ("exposure", f.exposure[i]),
                        ("matched", f.neural[i]),
                        ("neural", f.neural[i]),
                        ("adaptive", f.neural[i]),
                    ] {
                        let changing = matches!(name, "step" | "ramp");
                        if (changing && !matches!(policy, "neural" | "adaptive"))
                            || (!changing && policy == "adaptive")
                        {
                            continue;
                        }
                        let v = trial(&loads, i, &f, policy, t)?;
                        let s = v.score;
                        let post = v.errors.iter().filter(|e| e.0 >= 600);
                        let n = post.clone().count();
                        let err = post.map(|e| e.1).sum::<f64>();
                        out.serialize((
                            (name, level, seed, control, policy),
                            (
                                s.output,
                                s.planned,
                                s.failures,
                                s.false_alarms,
                                s.inspections,
                                s.downtime,
                                s.cost,
                                s.deadline_violations,
                            ),
                            (v.abstain, n, err, recovery(&v.errors)),
                        ))?;
                    }
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn interval_request(pred: f64, radius: f64, threshold: f64) -> Option<bool> {
    if (pred - threshold).abs() <= radius {
        None
    } else {
        Some(pred > threshold)
    }
}

// Separate contiguous time blocks. Each new installation begins a new history.
// The current inspection is scored only after the prediction has been formed.
fn residuals(f: &Frozen, i: usize, seeds: std::ops::Range<u64>) -> Vec<(f64, f64)> {
    let mut rows = vec![];
    for seed in seeds {
        let mut p = Plant::default();
        let mut hist = History::default();
        for l in plant::workloads(seed, OUTPUT) {
            let (r, t) = p.step(i, &l);
            let (x, base) = hist.features(&r, &f.weights[i]);
            let prediction = (base + f.nets[i].correction(x)).clamp(0., 1.);
            if let Some(label) = r.inspection {
                rows.push((prediction, (prediction - label).abs()));
            }
            if t.failed || r.age == 96 {
                p.service();
            }
        }
    }
    rows
}

#[derive(Default)]
struct Life {
    absolute: f64,
    warnings: usize,
    lead: usize,
    censored_warnings: usize,
}
impl Life {
    fn record(&mut self, forecasts: &[(usize, [f64; 2])], method: usize, end: usize, failed: bool) {
        let warning = forecasts.iter().find(|(_, v)| v[method] <= 12.);
        if !failed {
            self.censored_warnings += usize::from(warning.is_some());
            return;
        }
        if let Some((h, _)) = warning {
            self.warnings += 1;
            self.lead += end - h;
        }
        for (h, v) in forecasts {
            self.absolute += (v[method] - (end - h) as f64).abs();
        }
    }
    fn report(&self, n: usize) -> Value {
        json!({"mae_batches":average(self.absolute,n),"warned_failures":self.warnings,
            "mean_lead_batches":average(self.lead as f64,self.warnings),"warnings_on_censored_cycles":self.censored_warnings})
    }
}
fn average(x: f64, n: usize) -> Option<f64> {
    (n > 0).then(|| x / n as f64)
}
fn remaining(f: &Frozen, i: usize) -> Value {
    let (mut failures, mut prevented, mut truncated, mut n, mut cold) = (0, 0, 0, 0, 0);
    let mut scores = [Life::default(), Life::default()];
    for seed in 6100..6164 {
        let mut p = Plant::default();
        let mut hist = History::default();
        let mut forecasts = vec![];
        for (h, l) in plant::workloads(seed, OUTPUT).iter().enumerate() {
            let (r, t) = p.step(i, l);
            let (x, base) = hist.features(&r, &f.weights[i]);
            if t.failed || r.age == 96 || h + 1 == OUTPUT {
                if t.failed {
                    failures += 1;
                    n += forecasts.len();
                    cold += usize::from(forecasts.is_empty());
                } else if r.age == 96 {
                    prevented += 1;
                } else {
                    truncated += 1;
                }
                for (method, score) in scores.iter_mut().enumerate() {
                    score.record(&forecasts, method, h, t.failed);
                }
                forecasts.clear();
                p.service();
                continue;
            }
            // Both forecasts issued after this surviving batch for future batches.
            if hist.age > 0 && hist.last > 0. && r.inputs.is_some() {
                let age = r.age as f64;
                let w = base + f.nets[i].correction(x);
                let rate_life = hist.age as f64 / hist.last - age;
                let neural_life = age / w.max(0.001) - age;
                forecasts.push((h, [neural_life.clamp(0., 96.), rate_life.clamp(0., 96.)]));
            }
        }
    }
    json!({"failures":failures,"failures_without_forecasts":cold,"preventive_censored":prevented,"end_censored":truncated,
        "paired_forecasts_on_failed_cycles":n,"neural":scores[0].report(n),"rate":scores[1].report(n)})
}
fn radius(errors: &mut [f64]) -> f64 {
    errors.sort_by(f64::total_cmp);
    let n = errors.len() as f64;
    // Conservative rank with a two-standard-deviation margin. Serial dependence
    // means this is a heuristic, not a coverage guarantee.
    let rank = (0.9 * (n + 1.) + 2. * (0.09 * n).sqrt()).ceil() as usize;
    errors[rank.min(errors.len()) - 1]
}

fn chronological(f: &Frozen, i: usize, seed: u64, conservative: bool) -> Value {
    const BLOCK: usize = 76800;
    let mut plant = Plant::default();
    let mut history = History::default();
    let mut samples = vec![];
    let mut calibration = vec![];
    let mut net = None;
    let mut width = 0.;
    let (mut n, mut covered, mut abstain, mut fallback, mut withheld) = (0, 0, 0, 0, 0);
    for (h, l) in plant::workloads(seed, 3 * BLOCK).iter().enumerate() {
        if h == BLOCK {
            net = Some(Chain::residual(&samples));
        }
        if h == 2 * BLOCK {
            width = if conservative {
                calibration.sort_by(f64::total_cmp);
                let n = calibration.len() as f64;
                let q = (0.9 + (240f64.ln() / (2. * n)).sqrt()).min(1.);
                calibration[(q * n).ceil() as usize - 1]
            } else {
                radius(&mut calibration)
            };
        }
        let (r, t) = plant.step(i, l);
        let (x, base) = history.features(&r, &f.weights[i]);
        if let Some(w) = r.inspection {
            if let Some(net) = &net {
                let prediction = (base + net.correction(x)).clamp(0., 1.);
                let err = (w - prediction).abs();
                if h < 2 * BLOCK {
                    calibration.push(err);
                } else {
                    n += 1;
                    covered += usize::from(err <= width);
                    let threshold = f.neural[i];
                    if interval_request(prediction, width, threshold).is_none() {
                        abstain += 1;
                        if request(&r, history.last, threshold, None) {
                            fallback += 1;
                        } else {
                            withheld += 1;
                        }
                    }
                }
            } else {
                samples.push((x, 0.5 + 8. * (w - base).clamp(-0.04, 0.04)));
            }
        }
        if t.failed || r.age == 96 {
            plant.service();
        }
    }
    json!({"fit":samples.len(),"calibration":calibration.len(),"test":n,"coverage":covered as f64/n as f64,"width":2.*width,"abstentions":abstain,"measured_due":fallback,"withheld":withheld})
}
pub fn forecast(path: &str) -> Result<Value> {
    let f = load(path)?;
    let mut families = vec![];
    for (i, control) in CONTROLS.iter().enumerate() {
        let cal = residuals(&f, i, 3300..3364);
        let radius = radius(&mut cal.iter().map(|r| r.1).collect::<Vec<_>>());
        let test = residuals(&f, i, 6000..6064);
        let hits = test.iter().filter(|(_, e)| *e <= radius).count();
        let abstain = test
            .iter()
            .filter(|(p, _)| interval_request(*p, radius, f.neural[i]).is_none())
            .count();
        families.push(json!({"family":control,"calibration":cal.len(),"evaluation":test.len(),"coverage":hits as f64/test.len() as f64,
            "width":2.*radius,"abstentions":abstain,"chronological":chronological(&f,i,10000,false),"conservative":chronological(&f,i,11000,true),"remaining_life":remaining(&f,i)}));
    }
    Ok(json!(families))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_and_service_block_early_requests() {
        let mut history = History::default();
        let mut r = Reading {
            age: 60,
            inspection: Some(0.8),
            inputs: Some([0.; 3]),
        };
        history.features(&r, &[0.; 10]);
        assert!(request(&r, history.last, 0.95, Some(0.99)));
        r.inspection = None;
        r.inputs = None;
        assert!(!request(&r, history.last, 0.95, Some(0.99)));
        r.age = 1;
        history.features(&r, &[0.; 10]);
        r.inputs = Some([0.; 3]);
        assert!(!request(&r, history.last, 0.95, Some(0.99)));
    }
    #[test]
    fn frozen_comparators_match_original_engine() {
        let f: Frozen =
            serde_json::from_str(include_str!("../../reports/cycle/frozen.json")).unwrap();
        let loads = plant::workloads(4000, OUTPUT);
        for i in 0..6 {
            for (p, old, t, m) in [
                ("exposure", "exposure", f.exposure[i], Some(&f.weights)),
                ("rate", "rate_only", f.rate[i], None),
                ("condition80", "condition", 0.8, None),
                ("fixed", "fixed", 1., None),
            ] {
                assert_eq!(
                    trial(&loads, i, &f, p, t).unwrap().score,
                    run_asset(&loads, old, t, m, i).unwrap()
                );
            }
        }
    }
    #[test]
    fn uncertainty_falls_back() {
        let mut r = Reading {
            age: 60,
            inspection: None,
            inputs: Some([0.; 3]),
        };
        let uncertain = interval_request(0.96, 0.03, 0.95);
        assert_eq!(uncertain, None);
        assert!(!request(&r, 0.8, 0.95, uncertain.map(|_| 0.96)));
        r.inspection = Some(0.98);
        assert!(request(&r, 0.98, 0.95, None));
        assert_eq!(interval_request(0.99, 0.01, 0.95), Some(true));
        assert_eq!(interval_request(0.80, 0.01, 0.95), Some(false));
    }
    #[test]
    fn censored_life_does_not_create_failure() {
        let mut s = Life::default();
        s.record(&[(5, [2., 4.])], 0, 8, false);
        assert_eq!((s.warnings, s.censored_warnings, s.absolute), (0, 1, 0.));
    }
    #[test]
    fn no_current_label_leakage() {
        let mut h = History::default();
        let r = |w| Reading {
            age: 1,
            inputs: Some([0.2, 0.1, 0.01]),
            inspection: Some(w),
        };
        assert_eq!(h.features(&r(1.), &[1.; 10]), h.features(&r(0.), &[1.; 10]));
    }
}
