use serde_json::Value;
use std::{fs, path::Path, process::Command};

fn invoke(dir: &Path, args: &[&str], success: bool) -> String {
    let r = Command::new(env!("CARGO_BIN_EXE_industry"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        r.status.success(),
        success,
        "{args:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    String::from_utf8(r.stdout).unwrap()
}

fn trained_ensemble() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    fs::write(
        d.join("industry.yaml"),
        include_str!("../industry.yaml").replace("600", "5"),
    )
    .unwrap();
    fs::write(d.join("example.csv"), include_bytes!("../example.csv")).unwrap();
    invoke(d, &["create"], true);
    invoke(d, &["create"], true);
    tmp
}

#[test]
fn numeric_predictions_survive_restore() {
    let tmp = trained_ensemble();
    let d = tmp.path();
    let before = invoke(d, &["run", "--trace"], true);
    invoke(d, &["save", "backup.chains"], true);
    fs::remove_dir_all(d.join("models")).unwrap();
    fs::remove_file(d.join("example.csv")).unwrap();
    invoke(d, &["restore", "backup.chains"], true);
    assert_eq!(before, invoke(d, &["run", "--trace"], true));
}

#[test]
fn rejects_incomplete_and_unsafe_snapshots_before_installing_models() {
    let tmp = trained_ensemble();
    let d = tmp.path();
    let save = ["save", "backup.chains"];
    invoke(d, &save, true);
    invoke(d, &save, false);
    let data = fs::read_to_string(d.join("backup.chains")).unwrap();
    fs::remove_dir_all(d.join("models")).unwrap();
    for bad in [
        data.lines().take(2).collect::<Vec<_>>().join("\n"),
        data.replacen("chain-", "chain-../../", 1),
    ] {
        fs::write(d.join("bad.chains"), bad).unwrap();
        invoke(d, &["restore", "bad.chains"], false);
        assert_eq!(fs::read_dir(d.join("models")).unwrap().count(), 0);
    }
}

#[test]
fn simulator_compares_policies_without_trained_models() {
    let tmp = tempfile::tempdir().unwrap();
    let result: Value = serde_json::from_str(&invoke(
        tmp.path(),
        &["simulate", "36", "7", "--compare"],
        true,
    ))
    .unwrap();
    for policy in ["adaptive", "fixed"] {
        assert_eq!(result[policy]["hours"], 36);
        assert_eq!(result[policy]["seed"], 7);
        assert_eq!(result[policy]["forecast_rmse"].as_array().unwrap().len(), 3);
    }
}

fn feed(dir: &Path, args: &[&str], text: &str, ok: bool) -> String {
    use std::{io::Write, process::Stdio};
    let mut child = Command::new(env!("CARGO_BIN_EXE_industry"))
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let bytes = text.as_bytes().to_vec();
    let writer = std::thread::spawn(move || input.write_all(&bytes));
    let output = child.wait_with_output().unwrap();
    let result = writer.join().unwrap();
    if ok {
        result.unwrap();
    }
    assert_eq!(
        output.status.success(),
        ok,
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn live_ensemble_preserves_base_and_unlabeled_predictions_are_read_only() {
    let dir = trained_ensemble();
    let d = dir.path();
    fs::write(d.join("live.yaml"), include_str!("../live.yaml")).unwrap();
    let args = ["live", "live.yaml", "--state", "state"];
    let base: Value = serde_json::from_str(&invoke(d, &["run"], true)).unwrap();
    let mut row = serde_json::json!({"inputs":{"a":0.8,"b":0.6,"c":0.9,"d":0.7,"e":0.3,"f":0.5}});
    let query = row.to_string();
    row["actual"] = serde_json::json!(1.5);
    let first: Value = serde_json::from_str(&feed(d, &args, &row.to_string(), true)).unwrap();
    assert_eq!(first["prediction"], base["prediction"]);
    assert_eq!(
        base,
        serde_json::from_str::<Value>(&invoke(d, &["run"], true)).unwrap()
    );
    fs::remove_dir_all(d.join("models")).unwrap();
    let saved = fs::read(d.join("state")).unwrap();
    let next: Value = serde_json::from_str(&feed(d, &args, &query, true)).unwrap();
    assert_eq!(next["samples"], 1);
    assert_ne!(first["prediction"], next["prediction"]);
    assert_eq!(saved, fs::read(d.join("state")).unwrap());
}

#[test]
fn pump_chunks_match_one_run_including_service_and_disturbances() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("pump.yaml"), include_str!("../pump-live.yaml")).unwrap();
    let chunk = |n: &str, state: &str| {
        invoke(
            d,
            &["simulate", n, "--config", "pump.yaml", "--state", state],
            true,
        )
    };
    let a = chunk("181", "split");
    let b = chunk("539", "split");
    let whole = chunk("720", "whole");
    assert!(whole.contains(",service,"));
    assert_eq!(whole, a + b.split_once('\n').unwrap().1);
    assert_eq!(
        fs::read(d.join("whole")).unwrap(),
        fs::read(d.join("split")).unwrap()
    );
    invoke(
        d,
        &[
            "simulate",
            "1",
            "9",
            "--config",
            "pump.yaml",
            "--state",
            "split",
        ],
        false,
    );
}

#[test]
fn pump_stream_preserves_pending_forecast_and_partial_windows() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("pump.yaml"), include_str!("../pump-live.yaml")).unwrap();
    let run = |file: &str, rows: &str| {
        feed(
            d,
            &[
                "simulate",
                "--stream",
                "--config",
                "pump.yaml",
                "--state",
                file,
            ],
            rows,
            true,
        )
    };
    let rows = "[50,3,0.2,1,0.8,0.4,0.5]\n[62,4,0.21,1.1,0.8,0.4,0.5]\n";
    let a = rows.repeat(19);
    let b = rows.repeat(26);
    let first = run("split", &a);
    let second = run("split", &b);
    assert_eq!(first + &second, run("whole", &(a + &b)));
    let last: Value = serde_json::from_str(second.lines().last().unwrap()).unwrap();
    assert_eq!(last["growth"][0]["samples"], 89);
    assert!(last["growth"][0]["added"].as_u64().unwrap() > 0);
}

#[test]
fn profile_mismatch_invalid_state_and_bad_readings_do_not_overwrite() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let config = include_str!("../motor.yaml");
    fs::write(d.join("motor.yaml"), config).unwrap();
    let args = ["live", "motor.yaml", "--state", "state"];
    let input = r#"{"inputs":{"load_pct":75,"ambient_c":25,"vibration_mm_s":3},"actual":65}"#;
    feed(d, &args, input, true);
    let saved = fs::read(d.join("state")).unwrap();
    feed(d, &args, "{\"inputs\":{}}", false);
    fs::write(d.join("motor.yaml"), config.replace("motor-01", "motor-02")).unwrap();
    feed(d, &args, input, false);
    assert_eq!(fs::read(d.join("state")).unwrap(), saved);
    fs::write(d.join("motor.yaml"), config).unwrap();
    fs::write(d.join("state"), "truncated").unwrap();
    feed(d, &args, input, false);
    assert_eq!(fs::read_to_string(d.join("state")).unwrap(), "truncated");
}

#[test]
fn motor_discovers_the_changed_signal_and_resumes_mid_window() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("motor.yaml"), include_str!("../motor.yaml")).unwrap();
    let rows:Vec<_>=(0..240).map(|i|{
        let load=if i%2==0{-1}else{1};
        let ambient=if i%4<2{-1}else{1};
        let y=if i<112{load}else{ambient};
        serde_json::json!({"inputs":{"load_pct":50+25*load,"ambient_c":22+8*ambient,"vibration_mm_s":3},"actual":60+10*y}).to_string()+"\n"
    }).collect();
    let run = |path: &str, records: &[String]| {
        feed(
            d,
            &["live", "motor.yaml", "--state", path],
            &records.concat(),
            true,
        )
    };
    let out = run("whole", &rows);
    let first = run("split", &rows[..89]);
    assert_eq!(out, first + &run("split", &rows[89..]));
    let log: Vec<Value> = out
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(log[95]["selected_inputs"], serde_json::json!(["load_pct"]));
    assert_eq!(
        log[239]["selected_inputs"],
        serde_json::json!(["ambient_c"])
    );
    assert!(log[239]["retired"].as_u64().unwrap() > 0);
    assert!(log[239]["window_rmse"].as_f64().unwrap() < 0.1);
}

#[test]
fn comparison_reports_progress_and_reconciles_every_catalog_control() {
    let output = Command::new(env!("CARGO_BIN_EXE_industry"))
        .args(["simulate", "120", "42", "--compare"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let progress = String::from_utf8(output.stderr).unwrap();
    assert!(progress.contains("Fleet 1/120 h"));
    assert!(progress.contains("Fleet 60/120 h"));
    assert!(progress.contains("Fleet 120/120 h"));
    assert!(progress.lines().last().unwrap().starts_with("TOTAL"));
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let fleet = &result["fleet"];
    let catalog = include_str!("../controls.csv").lines().skip(1);
    let mut groups = std::collections::BTreeMap::new();
    for line in catalog {
        let mut columns = line.split(',');
        let id = columns.next().unwrap();
        let industry = columns.next().unwrap();
        let detail = &fleet["by_control"][id];
        assert_eq!(detail["industry"], industry);
        let summary = &detail["summary"];
        assert_eq!(
            summary["parameters"],
            detail["signals"].as_array().unwrap().len()
        );
        let group = groups.entry(industry).or_insert([0i64; 4]);
        group[0] += 1;
        group[1] += summary["parameters"].as_i64().unwrap();
        for (index, policy) in ["fixed", "adaptive"].into_iter().enumerate() {
            let hours = &summary[policy];
            let worked = hours["work_hours"].as_i64().unwrap();
            assert_eq!(
                worked
                    + hours["planned_downtime"].as_i64().unwrap()
                    + hours["repair_downtime"].as_i64().unwrap(),
                120
            );
            group[index + 2] += worked;
        }
    }
    let check = |summary: &Value, [count, parameters, fixed, adaptive]: [i64; 4]| {
        assert_eq!(summary["controls"], count);
        assert_eq!(summary["parameters"], parameters);
        assert_eq!(summary["fixed"]["work_hours"], fixed);
        assert_eq!(summary["adaptive"]["work_hours"], adaptive);
        assert_eq!(summary["recovered_work_hours"], adaptive - fixed);
    };
    assert_eq!(
        groups.len(),
        fleet["by_industry"].as_object().unwrap().len()
    );
    let mut total = [0; 4];
    for (industry, group) in groups {
        check(&fleet["by_industry"][industry], group);
        for i in 0..4 {
            total[i] += group[i];
        }
    }
    check(&fleet["totals"], total);
    assert_eq!(
        total[0] as usize,
        fleet["by_control"].as_object().unwrap().len()
    );
}
