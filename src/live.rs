//! Equipment-specific scalar prediction with optional frozen numeric chains.
use crate::{
    adaptive::{Growth, Layer},
    checkpoint::{pipeline, Store},
    net::Chain,
    Config,
};
use anyhow::{ensure, Context, Result};
use industry::snapshot;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{self, BufRead},
    path::PathBuf,
    sync::Arc,
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Signal {
    name: String,
    center: f64,
    scale: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    asset: String,
    inputs: Vec<Signal>,
    target: Signal,
    ensemble: Option<PathBuf>,
    #[serde(default)]
    growth: Growth,
}
impl Profile {
    fn validate(&self) -> Result<()> {
        self.growth.validate()?;
        ensure!(
            !self.asset.trim().is_empty()
                && (1..=1024).contains(&self.inputs.len())
                && (self.ensemble.is_none() || self.inputs.len() >= 2),
            "Invalid asset or input count"
        );
        let mut names = HashSet::new();
        for s in self.inputs.iter().chain([&self.target]) {
            ensure!(
                !s.name.trim().is_empty()
                    && names.insert(&s.name)
                    && s.center.is_finite()
                    && s.scale.is_finite()
                    && s.scale > 0.,
                "Invalid or duplicate signal {}",
                s.name
            );
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    base: Arc<Vec<Chain>>,
    layer: Layer,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    inputs: BTreeMap<String, f64>,
    actual: Option<f64>,
}

pub fn cli(mut args: impl Iterator<Item = String>) -> Result<()> {
    let usage = "Usage: industry live PROFILE --state FILE";
    let file = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().as_deref() == Some("--state"), "{usage}");
    let path = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let p: Profile = serde_yaml::from_str(&fs::read_to_string(&file)?)?;
    p.validate()?;
    let names: Vec<_> = p.inputs.iter().map(|s| s.name.clone()).collect();

    let (mut store, loaded) = Store::open::<State>(path, json!({"live":p}))?;
    let mut state = if let Some(saved) = loaded {
        saved
    } else {
        let mut base = Vec::new();
        if let Some(config) = &p.ensemble {
            let cfg = Config::load(&file.parent().unwrap().join(config))?;
            ensure!(
                cfg.parameters == names && cfg.target == p.target.name,
                "Numeric chain schema mismatch"
            );
            for path in snapshot::paths(&cfg.models, "chain")? {
                base.push(serde_json::from_slice(&fs::read(path)?)?);
            }
        }
        State {
            base: Arc::new(base),
            layer: Layer::new(names.len()),
        }
    };
    ensure!(
        p.ensemble.is_some() != state.base.is_empty(),
        "Missing or unexpected numeric chains"
    );
    state.layer.validate(names.len(), &p.growth)?;
    pipeline(
        move |tx| {
            let labels: Vec<_> = names.iter().map(String::as_str).collect();
            for (i, line) in io::stdin().lock().lines().enumerate() {
                let row: Observation = serde_json::from_str(&line?)
                    .with_context(|| format!("Invalid observation {}", i + 1))?;
                ensure!(
                    row.inputs.len() == names.len(),
                    "Expected all configured inputs"
                );
                let mut raw = Vec::new();
                let mut x = Vec::new();
                for s in &p.inputs {
                    let v = *row
                        .inputs
                        .get(&s.name)
                        .with_context(|| format!("Missing {}", s.name))?;
                    let z = (v - s.center) / s.scale;
                    ensure!(z.is_finite(), "Rescale {}", s.name);
                    raw.push(v);
                    x.push(z);
                }
                let mut base = p.target.center;
                for (i, chain) in state.base.iter().enumerate() {
                    let (v, _) = chain.predict_schema(&names, &p.target.name, raw.clone())?;
                    base = base * (i as f64 / (i + 1) as f64) + v / (i + 1) as f64;
                }
                let prediction = base + p.target.scale * state.layer.predict(&x);
                ensure!(prediction.is_finite(), "Prediction overflow");
                if let Some(actual) = row.actual {
                    let error = (actual - prediction) / p.target.scale;
                    ensure!(error.abs() <= 1e12, "Rescale target");
                    state.layer.learn(&x, error, &p.growth);
                }
                let layer = &state.layer;
                let units: Vec<_> = layer.neurons(&labels).collect();
                let active: Vec<_> = names
                    .iter()
                    .filter(|name| units.iter().any(|(n, _)| n == *name))
                    .collect();
                let snapshot = row.actual.map(|_| State {
                    base: state.base.clone(),
                    layer: state.layer.clone(),
                });
                let reply = json!({
                    "asset": p.asset, "target": p.target.name, "prediction": prediction,
                    "baseline": base, "trained": row.actual.is_some(), "samples": layer.samples,
                    "neurons": units, "selected_inputs": active, "added": layer.added,
                    "retired": layer.retired,"window_rmse": layer.last_rmse.map(|v|v*p.target.scale)
                });
                tx.send((snapshot, reply))
                    .map_err(|_| anyhow::anyhow!("Writer stopped"))?;
            }
            Ok(())
        },
        |snapshot| store.save(&snapshot),
        io::stdout().lock(),
    )
}
