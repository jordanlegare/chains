//! M24–M28. Observers accept telemetry and estimates, never hidden regime times.
use super::*;
use std::collections::VecDeque;
#[derive(Default)]
struct Observer {
    previous: Option<(f64, f64)>,
    changes: VecDeque<bool>,
    scale: Option<f64>,
    offset: f64,
    alarm: bool,
}
impl Observer {
    fn update(&mut self, r: &Reading, base: f64, needed: usize) -> bool {
        if r.age == 1 {
            self.previous = None;
        }
        let Some(w) = r.inspection else { return false };
        let residual = w - base;
        self.offset =
            (self.offset + 0.4 * (residual - self.offset).clamp(-0.08, 0.08)).clamp(-0.3, 0.3);
        if w >= 0.98 {
            self.previous = None;
            return false;
        }
        if base > 0.06 {
            let ratio = (w / base).clamp(0.6, 2.);
            let old = self.scale.unwrap_or(ratio);
            self.scale = Some(old + 0.55 * (ratio - old));
        }
        if let Some((old, estimate)) = self.previous {
            let growth = base - estimate;
            self.changes
                .push_back(growth > 0.04 && w - old > 1.23 * growth);
            if self.changes.len() > needed + 1 {
                self.changes.pop_front();
            }
        }
        self.previous = Some((w, base));
        let detected = !self.alarm && self.changes.iter().filter(|&&v| v).count() >= needed;
        self.alarm |= detected;
        detected
    }
}
fn fit(f: &Frozen) -> Vec<Chain> {
    let mut samples: [Vec<(Window, f64)>; 6] = std::array::from_fn(|_| Vec::new());
    for seed in 13000..13064 {
        let loads = plant::workloads(seed, OUTPUT);
        for (i, data) in samples.iter_mut().enumerate() {
            let (mut p, mut history) = (Plant::default(), History::default());
            for load in &loads {
                let (r, t) = p.step(i, load);
                let (x, base) = history.features(&r, &f.weights[i]);
                if let Some(w) = r.inspection {
                    data.push((
                        x,
                        0.5 + 8. * (w - base + base / r.age as f64).clamp(-0.04, 0.04),
                    ));
                }
                if r.age == 96 || t.failed {
                    p.service();
                }
            }
        }
    }
    samples.iter().map(|data| Chain::residual(data)).collect()
}
struct Results {
    s: Score,
    alarm: Option<usize>,
    errors: Vec<(usize, f64)>,
    covered: usize,
    abstentions: usize,
}
fn simulate(
    loads: &[Load],
    i: usize,
    f: &Frozen,
    net: &Chain,
    radius: f64,
    policy: &str,
    followup: bool,
) -> Result<Results> {
    let mut hist = History::default();
    let mut observer = Observer::default();
    let mut plant = Plant::default();
    let mut result = Results {
        s: Score::default(),
        alarm: None,
        errors: vec![],
        covered: 0,
        abstentions: 0,
    };
    let s = &mut result.s;
    let threshold = match policy {
        "exposure" => f.exposure[i],
        "rate" => f.rate[i],
        "late" | "guard" => 0.97,
        "condition" => 0.7,
        "condition80" => 0.8,
        "condition82" => 0.82,
        _ => f.neural[i],
    };
    for (h, load) in loads.iter().enumerate() {
        let (r, t) = plant.step(i, load);
        let (x, raw) = hist.features(&r, &f.weights[i]);
        let neural = raw + f.nets[i].correction(x);
        let pred = match policy {
            "exposure" | "matched" | "late" => raw,
            "rate" => hist.last * r.age as f64 / hist.age.max(1) as f64,
            "guard" => raw + net.correction(x),
            "m18" => neural + observer.offset,
            "scaled" if followup => {
                let factor = observer.scale.unwrap_or(1.);
                let reserve = 0.09 * ((factor - 1.05) / 0.25).clamp(0., 1.);
                (neural * factor).max(hist.last * r.age as f64 / hist.age.max(1) as f64) + reserve
            }
            "scaled" => neural * observer.scale.unwrap_or(1.),
            "frozen" | "interval" => neural,
            "fixed" | "condition" | "condition80" | "condition82" => 0.,
            _ => anyhow::bail!("unknown trial policy"),
        };
        if let Some(w) = r.inspection {
            if policy != "fixed" {
                s.inspections += 1;
            }
            result.errors.push((h, (pred - w).abs()));
            result.covered += usize::from((pred - w).abs() <= radius);
        }
        if observer.update(&r, neural, if followup { 4 } else { 3 }) {
            result.alarm = Some(h);
        }
        let mut estimate = Some(pred);
        if policy == "interval"
            && r.inputs.is_some()
            && interval_request(pred, radius, threshold).is_none()
        {
            estimate = None;
            result.abstentions += 1;
        }
        let early = policy != "fixed" && request(&r, hist.last, threshold, estimate);
        s.output += 1;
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
    Ok(result)
}
pub fn run(followup: bool, holdout: bool) -> Result<()> {
    let f: Frozen = serde_json::from_str(include_str!("../../../reports/cycle/frozen.json"))?;
    let intervals: Value =
        serde_json::from_str(include_str!("../../../reports/cycle/forecast.json"))?;
    let nets = fit(&f);
    let mut out = csv::Writer::from_writer(std::io::stdout().lock());
    out.write_record("scenario,seed,family,policy,output,planned,failures,false_alarms,inspections,downtime,cost,deadlines,onset,full,alarm,recovery,post_error,post_n,labels,covered,width,abstain".split(','))?;
    for name in [
        "creep",
        "fouling",
        "stationary",
        "drift",
        "abrupt",
        "gradual",
        "nominal",
        "fatigue",
        "transient",
        "square",
        "high",
        "nonlinear",
        "cycling",
    ] {
        if holdout != matches!(name, "creep" | "fouling") {
            continue;
        }
        let (seeds, policies): (_, &[&str]) = match name {
            "stationary" | "drift" => (12000..12128, &["fixed"]),
            "abrupt" | "gradual" => (12000..12128, &["fixed", "frozen", "m18", "scaled"]),
            "nominal" => (
                14000..14512,
                &[
                    "fixed",
                    "condition",
                    "condition80",
                    "condition82",
                    "exposure",
                    "rate",
                    "matched",
                    "frozen",
                    "interval",
                    "guard",
                    "late",
                ],
            ),
            "creep" | "fouling" => (20000..20512, &["scaled", "rate", "exposure", "frozen"]),
            "fatigue" | "transient" => (15000..15512, &["scaled", "rate", "exposure", "frozen"]),
            _ => (16000..16064, &["scaled", "rate", "exposure", "frozen"]),
        };
        if followup && name == "nominal" {
            continue;
        }
        for original in seeds {
            let seed = if followup && !holdout {
                original + if original < 13000 { 5000 } else { 3000 }
            } else {
                original
            };
            let (loads, onset, full) = plant::reserved(seed, name);
            for (i, control) in CONTROLS.iter().enumerate() {
                ensure!(intervals[i]["family"] == *control, "wrong family");
                let width = intervals[i]["conservative"]["width"]
                    .as_f64()
                    .context("interval")?;
                for &policy in policies {
                    let v = simulate(&loads, i, &f, &nets[i], width / 2., policy, followup)?;
                    let s = v.s;
                    let post = v.errors.iter().filter(|e| e.0 >= full);
                    let recover = v
                        .errors
                        .windows(3)
                        .find(|w| w[0].0 >= full && w.iter().all(|e| e.1 <= 0.05))
                        .map(|w| w[2].0 - full);
                    out.serialize((
                        (name, seed, control, policy),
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
                        (
                            onset,
                            full,
                            v.alarm,
                            recover,
                            post.clone().map(|e| e.1).sum::<f64>(),
                            post.count(),
                            v.errors.len(),
                            v.covered,
                            width,
                            v.abstentions,
                        ),
                    ))?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detector_requires_persistent_increments_and_clears_anchor() {
        let mut o = Observer::default();
        let r = |age, w| Reading {
            age,
            inspection: Some(w),
            inputs: Some([0.; 3]),
        };
        for i in 1..=4 {
            assert!(!o.update(&r(12 * i, 0.15 * i as f64), 0.1 * i as f64, 4));
        }
        let reset = Reading {
            age: 1,
            inspection: None,
            inputs: None,
        };
        assert!(!o.update(&reset, 0., 4));
        assert!(o.previous.is_none());
        assert!(!o.update(&r(12, 0.15), 0.1, 4));
        assert!(o.update(&r(24, 0.30), 0.2, 4));
        assert!(!o.update(&r(36, 0.45), 0.3, 4));
    }
    #[test]
    fn unchanged_baselines_and_m18_replay() -> Result<()> {
        let f: Frozen = serde_json::from_str(include_str!("../../../reports/cycle/frozen.json"))?;
        let (loads, _, _) = plant::reserved(12000, "abrupt");
        for i in 0..6 {
            for (name, old, t) in [
                ("m18", "adaptive", f.neural[i]),
                ("frozen", "neural", f.neural[i]),
                ("rate", "rate", f.rate[i]),
                ("exposure", "exposure", f.exposure[i]),
            ] {
                assert_eq!(
                    simulate(&loads, i, &f, &f.nets[i], 0.02, name, false)?.s,
                    trial(&loads, i, &f, old, t)?.score
                );
            }
            let plain = simulate(&loads, i, &f, &f.nets[i], 0.02, "frozen", false)?;
            let interval = simulate(&loads, i, &f, &f.nets[i], 0., "interval", false)?;
            assert_eq!(plain.s, interval.s);
        }
        Ok(())
    }
    #[test]
    fn spanning_intervals_leave_measured_and_fixed_stops_active() -> Result<()> {
        let f: Frozen = serde_json::from_str(include_str!("../../../reports/cycle/frozen.json"))?;
        let loads = plant::workloads(14000, OUTPUT);
        for i in 0..6 {
            let all = simulate(&loads, i, &f, &f.nets[i], 2., "interval", false)?;
            let baseline = run_asset(&loads, "condition", f.neural[i], None, i)?;
            assert_eq!(all.s, baseline);
            assert!(all.abstentions > 0);
        }
        // A fast-wearing family can fail before planned work. Force each
        // service path on a slow family to check the fallback separately.
        let mut f = f;
        let i = 3;
        let fixed = run_asset(&loads, "fixed", 1., None, i)?;
        assert!(fixed.planned > 0);
        f.neural[i] = 1.;
        let scheduled = simulate(&loads, i, &f, &f.nets[i], 2., "interval", false)?;
        assert_eq!(scheduled.s.planned, fixed.planned);
        f.neural[i] = 0.05;
        let measured = simulate(&loads, i, &f, &f.nets[i], 2., "interval", false)?;
        assert!(measured.s.planned > scheduled.s.planned);
        Ok(())
    }
}
