//! Isolated Linux process for the fleet memory audit and soak.
use anyhow::{ensure, Context, Result};
use industry::FleetKernel;
use serde_json::{json, Value};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};
struct Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
// SAFETY: delegate unchanged pointer/layout pairs to System. The atomics do
// not allocate and track requested bytes, excluding allocator bookkeeping.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOC: Meter = Meter;
fn memory() -> Result<(usize, usize)> {
    let s = fs::read_to_string("/proc/self/status")?;
    let get = |key: &str| -> Result<usize> {
        Ok(s.lines()
            .find(|l| l.starts_with(key))
            .context("missing RSS")?
            .split_whitespace()
            .nth(1)
            .context("missing KiB")?
            .parse()?)
    };
    Ok((get("VmRSS:")?, get("VmHWM:")?))
}
fn sample(mode: &str, cycle: usize, phase: &str, start: Instant) -> Result<()> {
    let live = LIVE.load(Relaxed);
    let peak = PEAK.load(Relaxed);
    let (rss, hwm) = memory()?;
    println!(
        "{}",
        json!({"mode":mode,"cycle":cycle,"phase":phase,"elapsed_s":start.elapsed().as_secs_f64(),"live_bytes":live,"phase_peak_bytes":peak,"rss_kib":rss,"peak_rss_kib":hwm})
    );
    PEAK.store(LIVE.load(Relaxed), Relaxed);
    Ok(())
}
const N: usize = 100000;
const PROFILE: &str =
    "max_assets: 100000\nbudget_kib: 786432\nobserve_every: 1\ngrowth: {window: 4, capacity: 4}\n";
fn event(i: usize, h: usize) -> Value {
    json!({"asset":format!("motor-{i}"),"control":"motor","hour":h,"inputs":{"rpm":1300+(i+h)%200},"wear":((i+h)%100) as f64/100.})
}
fn learn(k: &mut FleetKernel, h: usize, mut twin: Option<&mut FleetKernel>) -> Result<()> {
    for i in 0..N {
        let reply = k.update(event(i, h), None)?;
        ensure!(
            reply["samples"] == h + 1 && reply["trained"] == true,
            "learning stopped"
        );
        if let Some(ref mut other) = twin {
            ensure!(other.update(event(i, h), None)? == reply, "reply mismatch");
        }
    }
    Ok(())
}
fn audit(mode: &str, path: &Path) -> Result<()> {
    let mut k = FleetKernel::from_yaml(PROFILE)?;
    let start = Instant::now();
    for cycle in 1..=6 {
        let h = (cycle - 1) * 13;
        sample(mode, cycle, "before_learning", start)?;
        for t in h..h + 12 {
            learn(&mut k, t, None)?;
        }
        sample(mode, cycle, "learned", start)?;
        if mode == "stream" {
            restart(&mut k, h + 12, path)?;
            sample(mode, cycle, "continued", start)?;
            continue;
        }
        if mode != "learn" {
            let value = k.checkpoint()?;
            sample(mode, cycle, "value", start)?;
            let bytes = serde_json::to_vec(&value)?;
            drop(value);
            fs::write(path, &bytes)?;
            sample(mode, cycle, "saved", start)?;
            if mode != "save" {
                let value = serde_json::from_slice(&fs::read(path)?)?;
                sample(mode, cycle, "parsed", start)?;
                let mut restored = FleetKernel::from_checkpoint(PROFILE, value)?;
                sample(mode, cycle, "restored", start)?;
                if mode == "verify" {
                    ensure!(
                        serde_json::to_vec(&restored.checkpoint()?)? == bytes,
                        "checkpoint mismatch"
                    );
                    learn(&mut k, h + 12, Some(&mut restored))?;
                    ensure!(
                        serde_json::to_vec(&k.checkpoint()?)?
                            == serde_json::to_vec(&restored.checkpoint()?)?,
                        "replay mismatch"
                    );
                    sample(mode, cycle, "verified", start)?;
                }
                k = restored;
            }
            drop(bytes);
            sample(mode, cycle, "dropped", start)?;
        }
        if mode != "verify" {
            learn(&mut k, h + 12, None)?;
        }
        sample(mode, cycle, "continued", start)?;
    }
    drop(k);
    sample(mode, 6, "released", start)
}
fn main() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mode = std::env::args().nth(1).context("choose workload")?;
    match mode.as_str() {
        "stages" => {
            let report = std::env::args()
                .nth(2)
                .context("stages requires a completed soak JSONL")?;
            validate_soak(&fs::read_to_string(report)?)?;
            stages(tmp.path())
        }
        "smoke" | "soak" => soak(&tmp.path().join("fleet.json"), mode == "smoke"),
        "learn" | "save" | "restore" | "verify" | "stream" => {
            audit(&mode, &tmp.path().join("fleet.json"))
        }
        _ => anyhow::bail!("unknown workload"),
    }
}

use std::io::{BufReader, BufWriter, Write};
const SOAK_SECONDS: u64 = 8 * 3600;
const SAVE_PERIOD: u64 = 900;
const RSS_LIMIT: usize = 1_572_864;
const LATENCY_LIMIT: u64 = 25_000;
const STALL_LIMIT: f64 = 120.0;
#[derive(Default)]
struct Latency {
    buckets: Vec<u64>,
    count: u64,
}
impl Latency {
    fn observe(&mut self, ns: u64) {
        if self.buckets.is_empty() {
            self.buckets.resize(10001, 0);
        }
        self.buckets[ns.div_ceil(100).min(10000) as usize] += 1;
        self.count += 1;
    }
    fn p95(&self) -> u64 {
        let mut sum = 0;
        for (i, n) in self.buckets.iter().enumerate() {
            sum += n;
            if sum * 100 >= self.count * 95 {
                return i as u64 * 100;
            }
        }
        unreachable!()
    }
}
fn measured_round(
    k: &mut FleetKernel,
    h: usize,
    window: &mut Latency,
    all: &mut Latency,
) -> Result<()> {
    for i in 0..N {
        let e = event(i, h);
        let tick = Instant::now();
        let reply = k.update(e, None)?;
        let ns = tick.elapsed().as_nanos() as u64;
        window.observe(ns);
        all.observe(ns);
        ensure!(
            reply["samples"] == h + 1 && reply["trained"] == true,
            "sample discontinuity"
        );
    }
    Ok(())
}
fn packed(k: &FleetKernel) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    k.write_checkpoint(&mut v)?;
    Ok(v)
}
fn restart(k: &mut FleetKernel, h: usize, path: &Path) -> Result<Value> {
    let tick = Instant::now();
    let mut w = BufWriter::new(fs::File::create(path)?);
    k.write_checkpoint(&mut w)?;
    w.flush()?;
    w.get_ref().sync_all()?;
    drop(w);
    let save = tick.elapsed().as_secs_f64();
    let tick = Instant::now();
    let mut restored =
        FleetKernel::read_checkpoint(PROFILE, BufReader::new(fs::File::open(path)?))?;
    let load = tick.elapsed().as_secs_f64();
    let bytes = fs::metadata(path)?.len();
    ensure!(
        packed(&restored)? == fs::read(path)?,
        "restart state mismatch"
    );
    learn(k, h, Some(&mut restored))?;
    ensure!(
        packed(k)? == packed(&restored)?,
        "restart continuation mismatch"
    );
    *k = restored;
    Ok(
        json!({"bytes":bytes,"save_s":save,"restore_s":load,"restart_and_check_s":tick.elapsed().as_secs_f64(),"replay_events":N,"exact":true}),
    )
}
fn hardware() -> Result<Value> {
    let cpu = fs::read_to_string("/proc/cpuinfo")?;
    let mem = fs::read_to_string("/proc/meminfo")?;
    Ok(
        json!({"cpu":cpu.lines().find(|s|s.starts_with("model name")),"ram":mem.lines().next(),"parallelism":std::thread::available_parallelism()?.get(),"arch":std::env::consts::ARCH,"os":std::env::consts::OS,"unix_start":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs()}),
    )
}
fn soak(path: &Path, smoke: bool) -> Result<()> {
    let (duration, period) = if smoke {
        (10, 5)
    } else {
        (SOAK_SECONDS, SAVE_PERIOD)
    };
    let mut k = FleetKernel::from_yaml(PROFILE)?;
    println!(
        "{}",
        json!({"mode":if smoke{"smoke"}else{"soak"},"assets":N,"seconds":duration,"save_period":period,"hardware":hardware()?,"max_rss_kib":RSS_LIMIT,"p95_ns_limit":LATENCY_LIMIT,"max_gap_s":STALL_LIMIT})
    );
    let start = Instant::now();
    let mut last = start;
    let mut h = 0;
    let mut saves = 0;
    let mut next_save = period;
    let mut next_report = 60;
    let mut worst_gap = 0f64;
    let mut worst_window = 0;
    let mut window = Latency::default();
    let mut all = Latency::default();
    while saves < duration / period {
        measured_round(&mut k, h, &mut window, &mut all)?;
        h += 1;
        let now = start.elapsed().as_secs();
        let mut verified = None;
        if now >= next_save {
            verified = Some(restart(&mut k, h, path)?);
            h += 1;
            saves += 1;
            next_save += period;
        }
        worst_gap = worst_gap.max(last.elapsed().as_secs_f64());
        last = Instant::now();
        if now >= next_report || verified.is_some() {
            let elapsed = start.elapsed().as_secs_f64();
            let (rss, peak) = memory()?;
            worst_window = worst_window.max(window.p95());
            println!(
                "{}",
                json!({"elapsed_s":elapsed,"events":all.count,"events_per_second":all.count as f64/elapsed,"learned_rounds":h,"window_p95_ns":window.p95(),"p95_ns":all.p95(),"rss_kib":rss,"peak_rss_kib":peak,"live_bytes":LIVE.load(Relaxed),"max_gap_s":worst_gap,"saves":saves,"restart":verified})
            );
            std::io::stdout().flush()?;
            ensure!(
                peak <= RSS_LIMIT && worst_window <= LATENCY_LIMIT && worst_gap <= STALL_LIMIT,
                "soak budget exceeded"
            );
            window = Latency::default();
            next_report = (now / 60 + 1) * 60;
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    ensure!(elapsed >= duration as f64, "short run");
    println!(
        "{}",
        json!({"complete":true,"m23_pass":!smoke,"seconds":elapsed,"saves":saves,"events":all.count,"p95_ns":all.p95(),"max_window_p95_ns":worst_window,"max_gap_s":worst_gap,"peak_rss_kib":memory()?.1})
    );
    Ok(())
}

fn validate_soak(log: &str) -> Result<()> {
    let rows = log
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    let header = rows.first().context("empty soak")?;
    ensure!(
        rows.len() > 2
            && header["mode"] == "soak"
            && header["assets"] == N
            && header["seconds"] == SOAK_SECONDS
            && header["save_period"] == SAVE_PERIOD,
        "need full 100k soak"
    );
    let mut saves = 0;
    let mut previous = 0;
    let mut last = 0.;
    for row in &rows[1..rows.len() - 1] {
        let elapsed = row["elapsed_s"].as_f64().context("elapsed")?;
        let events = row["events"].as_u64().context("events")?;
        ensure!(
            elapsed > last
                && elapsed - last <= 60. + STALL_LIMIT
                && events > previous
                && events.is_multiple_of(N as u64),
            "interrupted learning"
        );
        ensure!(
            row["peak_rss_kib"].as_u64().context("rss")? <= RSS_LIMIT as u64
                && row["window_p95_ns"].as_u64().context("p95")? <= LATENCY_LIMIT
                && row["max_gap_s"].as_f64().context("gap")? <= STALL_LIMIT,
            "soak budget failure"
        );
        if !row["restart"].is_null() {
            saves += 1;
            let due = (saves * SAVE_PERIOD) as f64;
            ensure!(
                (due..=due + STALL_LIMIT).contains(&elapsed)
                    && row["restart"]["exact"] == true
                    && row["restart"]["replay_events"] == N,
                "missing scheduled replay"
            );
        }
        ensure!(
            row["saves"] == saves && row["learned_rounds"] == events / N as u64 + saves,
            "round mismatch"
        );
        previous = events;
        last = elapsed;
    }
    let end = rows.last().unwrap();
    ensure!(
        end["complete"] == true
            && end["m23_pass"] == true
            && end["events"] == previous
            && last >= SOAK_SECONDS as f64
            && saves == SOAK_SECONDS / SAVE_PERIOD
            && end["saves"] == saves,
        "M23 incomplete"
    );
    Ok(())
}

fn stages(dir: &Path) -> Result<()> {
    const CEILING: usize = 3 * 1024 * 1024;
    for count in [2, 5, 10] {
        let mut shards = (0..count)
            .map(|_| FleetKernel::from_yaml(PROFILE))
            .collect::<Result<Vec<_>>>()?;
        let mut all = Latency::default();
        let mut window = Latency::default();
        let start = Instant::now();
        let mut restarts = vec![];
        let mut trend = vec![];
        for h in 0..12 {
            for k in &mut shards {
                measured_round(k, h, &mut window, &mut all)?;
                ensure!(memory()?.1 <= CEILING, "stage RSS ceiling exceeded");
            }
            trend.push(memory()?.0);
        }
        for (index, k) in shards.iter_mut().enumerate() {
            let mut row = restart(k, 12, &dir.join("shard.json"))?;
            row["shard"] = json!(index);
            ensure!(
                row["bytes"].as_u64().context("bytes")? <= 128 * 1024 * 1024,
                "checkpoint ceiling"
            );
            restarts.push(row);
            ensure!(memory()?.1 <= CEILING, "restart RSS ceiling exceeded");
        }
        let elapsed = start.elapsed().as_secs_f64();
        let passed = all.p95() <= LATENCY_LIMIT;
        println!(
            "{}",
            json!({"experimental_shards":count,"assets":count*N,"hardware":hardware()?,"elapsed_s":elapsed,"events":all.count,"events_per_second":all.count as f64/elapsed,"p95_ns":all.p95(),"rss_kib":trend,"peak_rss_kib":memory()?.1,"rss_limit_kib":CEILING,"p95_ns_limit":LATENCY_LIMIT,"checkpoint_limit_mib":128,"restarts":restarts,"passed":passed})
        );
        ensure!(passed, "stage latency ceiling exceeded");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_smoke_and_truncated_logs() {
        assert!(validate_soak(include_str!("../reports/next/smoke.jsonl")).is_err());
        assert!(validate_soak("").is_err());
    }
    #[test]
    fn validates_restart_schedule_and_rejects_gaps() {
        // Schema fixture only. This does not start a soak or any scale stage.
        let mut rows = vec![
            json!({"mode":"soak","assets":N,"seconds":SOAK_SECONDS,"save_period":SAVE_PERIOD}),
        ];
        for t in 1..=480 {
            rows.push(
                json!({"elapsed_s":60*t,"events":N*t,"saves":t/15,"learned_rounds":t+t/15,
                "peak_rss_kib":20000,"window_p95_ns":9000,"max_gap_s":61.,
                "restart":(t%15==0).then(||json!({"exact":true,"replay_events":N}))}),
            );
        }
        rows.push(json!({"complete":true,"m23_pass":true,"events":480*N,"saves":32}));
        let log = |rows: &[Value]| {
            rows.iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert!(validate_soak(&log(&rows)).is_ok());
        rows[30]["restart"]["exact"] = json!(false);
        assert!(validate_soak(&log(&rows)).is_err());
        rows[30]["restart"]["exact"] = json!(true);
        rows[18]["window_p95_ns"] = json!(LATENCY_LIMIT + 1);
        assert!(validate_soak(&log(&rows)).is_err());
    }
    #[test]
    fn histogram_rounds_up() {
        let mut h = Latency::default();
        for _ in 0..95 {
            h.observe(4999);
        }
        for _ in 0..5 {
            h.observe(9001);
        }
        assert_eq!(h.p95(), 5000);
    }
}
