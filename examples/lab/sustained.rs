//! Single-kernel learning and disk checkpoint replay. No equipment IO.
use super::*;
use std::{fs, time::Instant};
fn rss() -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find(|s| s.starts_with("VmRSS:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}
fn event(i: usize, h: usize) -> Value {
    json!({"asset":format!("motor-{i}"),"control":"motor","hour":h,"inputs":{"rpm":1300+(i+h)%200},"wear":((i+h)%100) as f64/100.})
}
pub fn run() -> Result<Value> {
    let mut rows = vec![];
    for n in [10000, 100000] {
        let profile=format!("max_assets: {n}\nbudget_kib: 786432\nobserve_every: 1\ngrowth: {{window: 4, capacity: 4}}\n");
        let mut k = FleetKernel::from_yaml(&profile)?;
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("fleet.json");
        let mut samples = vec![];
        let mut trend = vec![];
        let mut saves = vec![];
        let start = Instant::now();
        for h in 0..36 {
            for i in 0..n {
                let e = event(i, h + h / 12);
                let tick = Instant::now();
                let row = k.update(e, None)?;
                samples.push(tick.elapsed().as_nanos() as u64);
                ensure!(
                    row["trained"] == true && row["samples"] == h + h / 12 + 1,
                    "learning stopped"
                );
            }
            if (h + 1) % 6 == 0 {
                trend.push(json!({"round":h+1,"rss_kib":rss()}));
            }
            if (h + 1) % 12 == 0 {
                let tick = Instant::now();
                let bytes = serde_json::to_vec(&k.checkpoint()?)?;
                fs::write(&path, &bytes)?;
                let save = tick.elapsed().as_secs_f64();
                let tick = Instant::now();
                let mut restored = FleetKernel::from_checkpoint(
                    &profile,
                    serde_json::from_slice(&fs::read(&path)?)?,
                )?;
                let restart = tick.elapsed().as_secs_f64();
                ensure!(
                    serde_json::to_vec(&restored.checkpoint()?)? == bytes,
                    "checkpoint changed"
                );
                // Compare a complete subsequent round, then continue on the restored instance.
                for i in 0..n {
                    let e = event(i, h + h / 12 + 1);
                    ensure!(
                        k.update(e.clone(), None)? == restored.update(e, None)?,
                        "reply mismatch"
                    );
                }
                ensure!(
                    serde_json::to_vec(&k.checkpoint()?)?
                        == serde_json::to_vec(&restored.checkpoint()?)?,
                    "state mismatch"
                );
                saves.push(json!({"round":h+1,"bytes":bytes.len(),"save_s":save,"restart_s":restart,"replay_verified":true}));
                k = restored;
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        samples.sort_unstable();
        rows.push(json!({"assets":n,"elapsed_s":elapsed,"events":samples.len(),"events_per_second":samples.len() as f64/elapsed,"p95_update_ns":samples[(95*samples.len()).div_ceil(100)-1],"rss":trend,"saves":saves}));
    }
    let cpu = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let mem = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    Ok(
        json!({"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"cpu":cpu.lines().find(|s|s.starts_with("model name")),"memory":mem.lines().next(),"threads":std::thread::available_parallelism()?.get(),"runs":rows}),
    )
}
