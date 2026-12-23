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
