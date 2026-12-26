use serde_json::Value;
use std::{collections::BTreeSet, process::Command};

#[test]
fn worldwide_html_covers_the_panel_and_extends_each_model() {
    let out = Command::new(env!("CARGO_BIN_EXE_industry"))
        .args(["simulate", "13", "42", "--world"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let html = String::from_utf8(out.stdout).unwrap();
    assert!(html.starts_with("<!doctype html>"));
    assert!(html.contains("Global control atlas"));
    assert!(!html.contains("<script src="));
    let data = html
        .split_once("const data=")
        .unwrap()
        .1
        .split_once(";const outlines=")
        .unwrap()
        .0;
    let root: Value = serde_json::from_str(data).unwrap();
    assert_eq!(root["hours"], 13);
    assert_eq!(root["scenario"]["version"], 2);
    assert_eq!(root["scenario"]["inspection_hours"], 24);
    assert_eq!(root["sectors"].as_array().unwrap().len(), 19);
    let mut ids = BTreeSet::new();
    let mut total = 0;
    let mut types = BTreeSet::new();
    for country in root["countries"].as_array().unwrap() {
        assert!(ids.insert(country["iso"].as_str().unwrap()));
        assert!(country["year"].as_u64().unwrap() <= 2024);
        let mut sectors = BTreeSet::new();
        for row in country["rows"].as_array().unwrap() {
            assert!(sectors.insert(row["sector"].as_u64().unwrap()));
            let mut n = 0;
            for (id, count) in row["controls"].as_object().unwrap() {
                assert!(root["controls"][id].is_object());
                types.insert(id);
                n += count.as_u64().unwrap();
            }
            assert_eq!(n, 1 + row["employment"].as_u64().unwrap() / 1_000_000);
            assert_eq!(row["parameters"], 32 * n);
            assert_eq!(row["updates"], n);
            assert_eq!(row["requests"], 0);
            for k in ["fixed", "condition", "chains"] {
                assert_eq!(row[k], 13 * n);
            }
            total += n;
        }
        assert_eq!(sectors.len(), 19);
    }
    assert_eq!(ids.len(), 182);
    assert_eq!(types.len(), 113);
    assert_eq!(total, 6269);
}

#[test]
fn world_rejects_unrelated_pump_modes() {
    let status = Command::new(env!("CARGO_BIN_EXE_industry"))
        .args(["simulate", "1", "--world", "--fixed"])
        .output()
        .unwrap();
    assert!(!status.status.success());
    assert!(status.stdout.is_empty());
}

#[test]
fn workforce_includes_policy_activity_and_adjustable_assumptions() {
    let out = Command::new(env!("CARGO_BIN_EXE_industry"))
        .args(["simulate", "1", "42", "--workforce"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let html = String::from_utf8(out.stdout).unwrap();
    assert!(html.contains("function laborImpact("));
    assert!(html.contains("Workforce assumptions"));
    let json = html
        .split_once("const data=")
        .unwrap()
        .1
        .split_once(";const outlines=")
        .unwrap()
        .0;
    let data: Value = serde_json::from_str(json).unwrap();
    assert_eq!(data["workforce"], true);
    let cell = &data["countries"][0]["rows"][0];
    assert_eq!(cell["fixed_activity"]["inspections"], 0);
    assert_eq!(cell["chains_activity"]["inspections"], cell["chains"]);
    assert_eq!(cell["condition_activity"]["inspections"], cell["condition"]);
    assert_eq!(cell["chains_activity"]["repair"], 0);
    assert_eq!(cell["requests"], 0);
}
