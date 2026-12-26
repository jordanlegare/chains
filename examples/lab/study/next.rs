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
mod unified;
use unified::{Adaptive, Revision, LIMITS};
struct Results {
    s: Score,
    alarm: Option<usize>,
    errors: Vec<(usize, f64)>,
    covered: usize,
    abstentions: usize,
    width_sum: f64,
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
    simulate_revision(
        loads,
        i,
        f,
        net,
        radius,
        (policy, followup, Revision::Initial),
    )
}

fn simulate_revision(
    loads: &[Load],
    i: usize,
    f: &Frozen,
    net: &Chain,
    radius: f64,
    (policy, followup, revision): (&str, bool, Revision),
) -> Result<Results> {
    let joint = revision != Revision::Initial;
    let mut hist = History::default();
    let mut observer = Observer::default();
    let mut adaptive = Adaptive::new(revision, i);
    let mut stress = unified::Stress::default();
    let mut plant = Plant::default();
    let mut result = Results {
        s: Score::default(),
        alarm: None,
        errors: vec![],
        covered: 0,
        abstentions: 0,
        width_sum: 0.,
    };
    let s = &mut result.s;
    let threshold = match policy {
        "unified" | "point" | "no_net" | "same_limit" => {
            if joint {
                f.neural[i]
            } else {
                LIMITS[i]
            }
        }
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
        let neural = if policy == "no_net" {
            raw
        } else {
            raw + f.nets[i].correction(x)
        };
        let candidate = matches!(policy, "unified" | "point" | "no_net");
        let neural = if candidate {
            let blend = [0.85, 0.15, 0.45, 0.85, 0.85, 0.6][i];
            let blend = if joint {
                // Fall back to reconstructed demand stress as residuals rise.
                let weight = ((adaptive.radius(radius) - 0.03) / 0.03).clamp(0., 1.);
                if i == 4 {
                    0.85
                } else {
                    blend * weight
                }
            } else {
                blend
            };
            (1. - blend) * neural + blend * stress.estimate(i, &r, neural)
        } else {
            neural
        };
        let band = if candidate {
            adaptive.radius(radius)
        } else {
            radius
        };
        let pred = match policy {
            "unified" | "point" | "no_net" => adaptive.predict(neural),
            "same_limit" | "exposure" | "matched" | "late" => raw,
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
            result.covered += usize::from((pred - w).abs() <= band);
            result.width_sum += 2. * band;
        }
        if observer.update(&r, neural, if followup { 4 } else { 3 }) {
            result.alarm = Some(h);
        }
        let mut estimate = Some(pred);
        if candidate {
            estimate = adaptive.decide(&r, &hist, neural, band, threshold, policy != "point");
            result.abstentions += usize::from(estimate.is_none() && r.inputs.is_some());
        }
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
                    write_row(
                        &mut out,
                        (name, seed, control, policy),
                        (onset, full),
                        width,
                        v,
                    )?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn write_row(
    out: &mut csv::Writer<impl std::io::Write>,
    key: (&str, u64, &str, &str),
    (onset, full): (usize, usize),
    width: f64,
    v: Results,
) -> Result<()> {
    let width = if matches!(key.3, "point" | "unified" | "no_net") && !v.errors.is_empty() {
        v.width_sum / v.errors.len() as f64
    } else {
        width
    };
    let s = v.s;
    let post = v.errors.iter().filter(|e| e.0 >= full);
    let recover = v
        .errors
        .windows(3)
        .find(|w| w[0].0 >= full && w.iter().all(|e| e.1 <= 0.05))
        .map(|w| w[2].0 - full);
    out.serialize((
        key,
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
    Ok(())
}

pub fn unified(mode: &str) -> Result<()> {
    let f: Frozen = serde_json::from_str(include_str!("../../../reports/cycle/frozen.json"))?;
    let intervals: Value =
        serde_json::from_str(include_str!("../../../reports/cycle/forecast.json"))?;
    let mut out = csv::Writer::from_writer(std::io::stdout().lock());
    out.write_record("scenario,seed,family,policy,output,planned,failures,false_alarms,inspections,downtime,cost,deadlines,onset,full,alarm,recovery,post_error,post_n,labels,covered,width,abstain".split(','))?;

    let revision = match mode {
        "integrated" => Revision::Integrated,
        "joint" => Revision::Joint,
        _ => Revision::Initial,
    };
    let dev = mode == "develop";
    let replication = mode == "confirm";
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
        "abrupt",
        "gradual",
        "fatigue",
        "transient",
        "creep",
        "fouling",
    ] {
        if replication && name != "nominal" {
            continue;
        }
        let stress = matches!(name, "noise" | "bias" | "drift" | "burst" | "combined");
        for level in if stress { 1..=2 } else { 0..=0 } {
            let label = if stress {
                format!("{name}{level}")
            } else {
                name.to_string()
            };
            for seed in if revision == Revision::Integrated {
                if name == "nominal" {
                    31000..33048
                } else {
                    34000..34128
                }
            } else if revision == Revision::Joint {
                if name == "nominal" {
                    27000..29048
                } else {
                    30000..30128
                }
            } else if replication {
                24000..26048
            } else if dev {
                21000..if name == "nominal" { 21512 } else { 21064 }
            } else if name == "nominal" {
                22000..22512
            } else {
                23000..23128
            } {
                let (loads, onset, full) = match name {
                    "step" => (plant::scenario(seed, name, level), 600, 600),
                    "ramp" => (plant::scenario(seed, name, level), 300, 600),
                    _ if stress => (plant::scenario(seed, name, level), 0, 0),
                    _ => plant::reserved(seed, name),
                };
                for (i, control) in CONTROLS.iter().enumerate() {
                    ensure!(intervals[i]["family"] == *control, "wrong interval");
                    let width = intervals[i]["conservative"]["width"]
                        .as_f64()
                        .context("interval")?;
                    for policy in [
                        "unified",
                        "point",
                        "exposure",
                        "rate",
                        "frozen",
                        "m18",
                        "same_limit",
                        "no_net",
                        "m25",
                        "m28",
                        "interval",
                        "condition80",
                        "condition82",
                        "fixed",
                    ] {
                        if (dev || replication)
                            && !matches!(
                                policy,
                                "unified" | "point" | "no_net" | "exposure" | "rate"
                            )
                        {
                            continue;
                        }
                        let variant = if matches!(policy, "m25" | "m28") {
                            "scaled"
                        } else {
                            policy
                        };
                        let v = simulate_revision(
                            &loads,
                            i,
                            &f,
                            &f.nets[i],
                            width / 2.,
                            (variant, policy != "m25", revision),
                        )?;
                        write_row(
                            &mut out,
                            (&label, seed, control, policy),
                            (onset, full),
                            width,
                            v,
                        )?;
                    }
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
