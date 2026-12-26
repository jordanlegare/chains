//! Read-only adapters. All kernel state lives in memory.
use super::*;
use std::{
    collections::{BTreeMap, HashSet},
    io::Read,
    time::Instant,
};

pub fn scale() -> Result<Value> {
    let mut results = vec![];
    for n in [16, 128, 1024, 4096] {
        let mut kernel = FleetKernel::from_yaml("max_assets: 4096\nbudget_kib: 131072\n")?;
        let mut ns = Vec::with_capacity(n * 12);
        let start = Instant::now();
        for h in 0..12 {
            for i in 0..n {
                let row = json!({"asset":format!("motor-{i}"),"control":"motor","hour":h,
                    "inputs":{"rpm":1400+i%50},"wear":0.01*h as f64});
                let tick = Instant::now();
                kernel.update(row, None)?;
                ns.push(tick.elapsed().as_nanos() as u64);
            }
        }
        let rate = ns.len() as f64 / start.elapsed().as_secs_f64();
        ns.sort_unstable();
        let rss = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|line| line.starts_with("VmRSS:"))?
                    .split_whitespace()
                    .nth(1)?
                    .parse::<u64>()
                    .ok()
            });
        let bytes = serde_json::to_vec(&kernel.checkpoint()?)?.len();
        results.push(json!({"assets":n,"events":ns.len(),"events_per_second":rate,
            "p95_update_ns":ns[(95*ns.len()).div_ceil(100)-1],"rss_kib":rss,"checkpoint_bytes":bytes}));
    }
    Ok(json!(results))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    asset: String,
    unix_seconds: u64,
    unit: String,
    speed: f64,
    wear: Option<f64>,
}

pub fn read(input: impl Read) -> Result<Value> {
    let mut kernel = FleetKernel::from_yaml("observe_every: 1\n")?;
    let mut last = BTreeMap::new();
    let mut gaps = 0;
    let mut rows = 0;
    let mut unlabeled = 0;
    for item in csv::Reader::from_reader(input).deserialize::<Sample>() {
        let s = item?;
        ensure!(
            s.unix_seconds.is_multiple_of(3600),
            "expected whole UTC hours"
        );
        let h = s.unix_seconds / 3600;
        if let Some(prev) = last.insert(s.asset.clone(), h) {
            ensure!(h > prev, "duplicate or reversed timestamp");
            gaps += h - prev - 1;
        }
        let rpm = match s.unit.as_str() {
            "rpm" => s.speed,
            "rad/s" => s.speed * 60. / std::f64::consts::TAU,
            _ => anyhow::bail!("unsupported speed unit"),
        };
        ensure!(
            rpm.is_finite() && rpm >= 0. && s.wear.is_none_or(|v| (0.0..=1.).contains(&v)),
            "invalid speed or wear"
        );
        kernel.update(
            json!({"asset":s.asset,"control":"motor","hour":h,"inputs":{"rpm":rpm},"wear":s.wear}),
            None,
        )?;
        rows += 1;
        unlabeled += usize::from(s.wear.is_none());
    }
    ensure!(rows > 0, "empty replay");
    Ok(
        json!({"rows":rows,"assets":last.len(),"missing_hours":gaps,"unlabeled":unlabeled,
        "checkpoint":kernel.checkpoint()?}),
    )
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    asset: String,
    record_id: String,
    forecast_utc: u64,
    outcome_utc: u64,
    risk: f64,
    failed: bool,
}
pub fn audit(input: impl Read) -> Result<Value> {
    let mut ids = HashSet::new();
    let mut ends = BTreeMap::new();
    let mut bins = [(0usize, 0., 0usize); 5];
    let mut brier = 0.;
    for item in csv::Reader::from_reader(input).deserialize::<Record>() {
        let r = item?;
        ensure!(
            !r.asset.trim().is_empty() && !r.record_id.trim().is_empty() && ids.insert(r.record_id),
            "missing or duplicate record"
        );
        ensure!(
            r.forecast_utc > 0
                && r.outcome_utc.checked_sub(r.forecast_utc) == Some(86400)
                && ends
                    .insert(r.asset, r.outcome_utc)
                    .is_none_or(|t| t <= r.forecast_utc),
            "invalid or overlapping 24h outcome"
        );
        ensure!((0.0..=1.).contains(&r.risk), "invalid risk");
        let bin = &mut bins[((r.risk * 5.) as usize).min(4)];
        bin.0 += 1;
        bin.1 += r.risk;
        bin.2 += usize::from(r.failed);
        brier += (r.risk - f64::from(r.failed)).powi(2);
    }
    ensure!(!ids.is_empty(), "no service records");
    let calibration = bins.map(|(n, sum, events)| {
        if n == 0 {
            return Value::Null;
        }
        json!({"n":n,"mean_risk":sum/n as f64,"observed":events as f64/n as f64})
    });
    Ok(
        json!({"release":false,"fallback":"existing schedule and human review",
        "independence":"unverified","records":ids.len(),"brier":brier/ids.len() as f64,"calibration":calibration}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quality_checks() {
        let parse = |s: &str| {
            read(format!("asset,unix_seconds,unit,speed,wear\na,0,rpm,60,0.1\na,{s}\n").as_bytes())
        };
        let ok = parse("7200,rad/s,6.283185307179586,").unwrap();
        assert_eq!(ok["missing_hours"], 1);
        assert_eq!(ok["unlabeled"], 1);
        assert_eq!(ok, parse("7200,rpm,60,").unwrap());
        for s in [
            "0,rpm,2,",
            "3601,rpm,1,",
            "3600,V,2,",
            "3600,rpm,NaN,",
            "3600,rpm,2,1.1",
        ] {
            assert!(parse(s).is_err());
        }
    }
    #[test]
    fn audit_never_releases() {
        let csv = "asset,record_id,forecast_utc,outcome_utc,risk,failed\na,x,100,86500,0.25,true\n";
        let result = audit(csv.as_bytes()).unwrap();
        assert_eq!(result["release"], false);
        assert_eq!(result["brier"], 0.5625);
        assert!(audit(csv.replace("86500", "100").as_bytes()).is_err());
        assert!(audit(format!("{csv}a,y,110,86510,0.1,false\n").as_bytes()).is_err());
    }
}
