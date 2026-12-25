use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

fn run(dir: &Path, args: &[&str], input: &str) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_industry"))
        .arg("fleet")
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}
fn live(d: &Path, input: &str) -> Vec<Value> {
    run(d, &["live", "p.yaml", "--state", "f.ckpt"], input)
}

#[test]
fn catalog_runs_and_services_are_asset_local() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    fs::write(d.join("p.yaml"),"reserve_mib: 0\ncontrols: [{control: custom, industry: test, family: motion, feedback: speed, inspection: test}]\nassets: {x: {control: custom, tasks: {check: {interval: 3}}}}").unwrap();
    let catalog = run(d, &["catalog"], "");
    assert!(catalog.len() >= 68);
    let rows = run(d, &["simulate", "p.yaml", "14", "--all"], "");
    assert_eq!(rows.len(), 14 * (catalog.len() + 2));
    let x: Vec<_> = rows.iter().filter(|v| v["asset"] == "x").collect();
    assert_eq!(x[3]["due"], json!(["check"]));
    assert_eq!(x[4]["completed"], json!(["check"]));
    assert!(x[4]["wear"].as_f64() < x[3]["wear"].as_f64());
    assert_eq!(x[12]["discovered"], json!(["drift"]));
}

#[test]
fn live_recovers_and_persists_dynamic_schedule() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    fs::write(d.join("p.yaml"), "reserve_mib: 0\nmax_inputs: 2").unwrap();
    let rows = live(
        d,
        &format!(
            "{}\n{}",
            "a".repeat(70000),
            r#"bad
{"asset":"a","control":"pump","hour":2,"inputs":{"rpm":10},"wear":0.1,"add_tasks":{"oil":{"interval":8,"limit":{"input":"rpm","high":9}}}}
{"asset":"a","hour":2,"completed":["oil"]}
{"asset":"a","hour":3,"completed":["typo"]}
{"asset":"a","hour":3,"inputs":{"temp":3,"vibration":1}}
{"asset":"b","control":"reaction-wheel","hour":0,"add_tasks":{"joint":{"interval":1}}}
"#
        ),
    );
    for i in [0, 1, 3, 4] {
        assert!(rows[i]["error"].is_string())
    }
    assert_eq!(rows[2]["due"], json!(["oil"]));
    assert_eq!(rows[5]["unchecked"], json!(["oil"]));
    assert_eq!(rows[5]["skipped"], json!(["vibration"]));
    assert_eq!(rows[5]["due"], json!(["oil"]));
    let queue = run(d, &["status", "p.yaml", "--state", "f.ckpt"], "");
    assert_eq!(queue[0]["task"], "oil");
    assert_eq!(queue[1]["task"], "joint");
    let rows = live(
        d,
        r#"{"asset":"a","hour":5,"completed":["oil"],"inputs":{"rpm":0}}
{"asset":"b","hour":3}
"#,
    );
    assert_eq!(rows[0]["next_due"], 13);
    assert_eq!(rows[0]["samples"], 1);
    assert_eq!(rows[0]["due"], json!([]));
    assert_eq!(rows[1]["due"], json!(["joint"]));
}

#[test]
fn online_extension_keeps_prediction_and_budget() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    fs::write(d.join("p.yaml"),"reserve_mib: 0\nbudget_kib: 5\ngrowth: {window: 4, min_gain: 0.00001}\nassets: {x: {control: motor, tasks: {test: {interval: 100, threshold: 0.1}}}}").unwrap();
    let mut input = String::new();
    for i in 0..4 {
        input += &format!(
            "{}\n",
            json!({"asset":"x","hour":i,"inputs":{"a":i%2},"wear":i%2})
        );
    }
    input += r#"{"asset":"x","hour":4,"inputs":{"a":1},"completed":["test"]}"#;
    let first = live(d, &input);
    assert_eq!(first[4]["selected"], json!(["a"]));
    let rows = live(
        d,
        r#"{"asset":"x","hour":5,"inputs":{"a":1,"b":2,"c":3,"d":4}}
{"asset":"y","hour":0,"control":"motor"}
{"asset":"x","hour":6,"wear":0.9}
"#,
    );
    assert_eq!(rows[0]["predicted_wear"], first[4]["predicted_wear"]);
    assert_eq!(rows[0]["review"], json!(["test"]));
    assert_eq!(rows[0]["due"], json!([]));
    assert_eq!(rows[0]["estimated_bytes"], 5120);
    assert_eq!(rows[0]["skipped"], json!(["d"]));
    assert!(rows[1]["error"].is_string());
    assert_eq!(rows[2]["due"], json!(["test"]));
}
