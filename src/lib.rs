//! Chains industrial intelligence kernel and command-line adapters.
mod adaptive;
mod checkpoint;
mod fleet;
mod live;
mod maintenance;
mod net;
pub mod snapshot;
use anyhow::{ensure, Context, Result};
pub use fleet::FleetKernel;
pub use net::Chain;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashSet},
    env, fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    parameters: Vec<String>,
    target: String,
    csv: PathBuf,
    models: PathBuf,
    epochs: usize,
    hidden: usize,
    learning_rate: f64,
    #[serde(default)]
    inputs: BTreeMap<String, f64>,
    seed: Option<u64>,
}

impl Config {
    fn load(path: &Path) -> Result<Self> {
        let mut c: Self = serde_yaml::from_str(&fs::read_to_string(path)?)?;
        let root = path.parent().unwrap_or(Path::new("."));
        c.csv = root.join(c.csv);
        c.models = root.join(c.models);
        let mut names = HashSet::new();
        ensure!(
            c.parameters.len() >= 2
                && c.parameters
                    .iter()
                    .chain([&c.target])
                    .all(|k| !k.trim().is_empty() && names.insert(k)),
            "Provide at least two unique input names and a distinct target"
        );
        ensure!(
            c.epochs > 0
                && (1..=4096).contains(&c.hidden)
                && c.learning_rate.is_finite()
                && c.learning_rate > 0.,
            "Expected positive epochs and learning_rate, hidden in 1..=4096"
        );
        Ok(c)
    }

    fn data(&self) -> Result<Vec<Vec<f64>>> {
        let mut reader = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_path(&self.csv)?;
        let header = reader.headers()?;
        let mut indices = Vec::new();
        for key in self.parameters.iter().chain([&self.target]) {
            let mut matches = header.iter().enumerate().filter(|(_, s)| *s == key);
            let (idx, _) = matches
                .next()
                .with_context(|| format!("Missing CSV column {key}"))?;
            ensure!(matches.next().is_none(), "Duplicate column {key}");
            indices.push(idx);
        }
        let mut rows = Vec::new();
        for (i, record) in reader.records().enumerate() {
            let record = record?;
            let mut row = Vec::new();
            for &j in &indices {
                let x = record[j].parse::<f64>().with_context(|| {
                    format!("Invalid number at row {}, column {}", i + 2, j + 1)
                })?;
                ensure!(x.is_finite(), "Nonfinite value at row {}", i + 2);
                row.push(x);
            }
            rows.push(row);
        }
        Ok(rows)
    }

    fn create(&self) -> Result<Value> {
        let model = Chain::train(self, self.data()?, self.seed.unwrap_or_else(rand::random))?;
        fs::create_dir_all(&self.models)?;
        let path = self
            .models
            .join(format!("chain-{:032x}.json", rand::random::<u128>()));
        let mut temp = tempfile::NamedTempFile::new_in(&self.models)?;
        serde_json::to_writer(&mut temp, &model)?;
        temp.as_file().sync_all()?;
        temp.persist_noclobber(&path)?;
        Ok(
            json!({"file":path,"networks":self.parameters.len()-1,"seed":model.seed,"epochs":model.epochs,"best_epoch":model.best_epoch,"train_rmse":model.train_rmse}),
        )
    }

    fn run(&self, trace: bool) -> Result<Value> {
        let mut x = Vec::new();
        for k in &self.parameters {
            let v = *self
                .inputs
                .get(k)
                .with_context(|| format!("Missing input {k}"))?;
            ensure!(v.is_finite(), "Nonfinite input {k}");
            x.push(v);
        }
        ensure!(x.len() == self.inputs.len(), "Unexpected input keys");
        let paths = snapshot::paths(&self.models, "chain")?;
        ensure!(
            !paths.is_empty(),
            "No saved chains. Run create or restore first"
        );
        let mut chains = vec![];
        let mut avg = 0.;
        for (i, path) in paths.iter().enumerate() {
            let model: Chain = serde_json::from_slice(&fs::read(path)?)
                .with_context(|| format!("Invalid file {}", path.display()))?;
            let (y, states) = model
                .predict(self, x.clone())
                .with_context(|| format!("Cannot run {}", path.display()))?;
            avg = avg * (i as f64 / (i + 1) as f64) + y / (i + 1) as f64;
            let mut item =
                json!({"file":path.file_name().unwrap().to_string_lossy(),"prediction":y});
            if trace {
                item["states"] = json!(states);
            }
            chains.push(item);
        }
        ensure!(avg.is_finite(), "Prediction overflow");
        Ok(
            json!({"target":self.target,"prediction":avg,"networks":paths.len()*(x.len()-1),"chains":chains}),
        )
    }
}

/// Command-line entry point. Existing CLI and persisted formats are preserved.
pub fn cli() -> Result<()> {
    let mut args = env::args().skip(1);
    let usage = "Usage: industry fleet catalog|simulate|live|status ... | industry live PROFILE --state FILE | industry simulate [hours] [seed] [--fixed | --compare | --world | --workforce | --report | --stream] [--state FILE] [--config FILE] | industry create [config.yaml] | industry run [config.yaml] [--trace] | industry save|restore FILE [config.yaml]";
    let trigger = args.next().context(usage)?;
    if trigger == "fleet" {
        return fleet::cli(args);
    }
    if trigger == "live" {
        return live::cli(args);
    }
    if trigger == "simulate" {
        return maintenance::cli(args);
    }
    if matches!(trigger.as_str(), "save" | "restore") {
        let file = args.next().context(usage)?;
        let config = args.next().unwrap_or_else(|| "industry.yaml".into());
        ensure!(args.next().is_none(), "{usage}");
        let c = Config::load(Path::new(&config))?;
        return snapshot::command(&trigger, &file, &c.models, "chain", |data| {
            let model: Chain = serde_json::from_slice(data)?;
            model.predict(&c, vec![0.; c.parameters.len()])?;
            Ok(())
        });
    }
    let mut trace = false;
    let mut path = None;
    for arg in args {
        if arg == "--trace" && trigger == "run" {
            trace = true;
        } else {
            ensure!(!arg.starts_with('-') && path.is_none(), "{usage}");
            path = Some(arg);
        }
    }
    ensure!(trigger == "run" || trigger == "create", "{usage}");
    let file = path.as_deref().unwrap_or("industry.yaml");
    let c =
        Config::load(Path::new(file)).with_context(|| format!("Invalid configuration {file}"))?;
    let result = if trigger == "create" {
        c.create()?
    } else {
        c.run(trace)?
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (tempfile::TempDir, Config) {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("industry.yaml");
        fs::write(&path, include_str!("../industry.yaml")).unwrap();
        let mut c = Config::load(&path).unwrap();
        fs::write(&c.csv, include_str!("../example.csv")).unwrap();
        c.epochs = 150;
        c.seed = Some(42);
        (tmp, c)
    }

    #[test]
    fn ensemble_reloads_without_training_data() {
        let (_tmp, mut c) = fixture();
        assert!(c.run(false).is_err());
        let first = c.create().unwrap();
        assert!(first["train_rmse"].as_f64().unwrap() < 0.005);
        assert_eq!(first["epochs"], 150);
        let single = c.run(false).unwrap();
        c.seed = Some(123);
        c.create().unwrap();
        fs::remove_file(&c.csv).unwrap();
        let result = c.run(true).unwrap();
        assert_eq!(result["networks"], 10);
        let chains = result["chains"].as_array().unwrap();
        assert_eq!(chains.len(), 2);
        assert!(chains
            .iter()
            .any(|item| item["prediction"] == single["prediction"]));
        let avg = chains
            .iter()
            .map(|item| item["prediction"].as_f64().unwrap())
            .sum::<f64>()
            / 2.;
        assert!((result["prediction"].as_f64().unwrap() - avg).abs() < 1e-12);
        assert!((avg - 0.658333).abs() < 0.01);
        c.parameters.swap(0, 1);
        assert!(c.run(false).is_err());
    }
    #[test]
    fn rejects_missing_inputs_and_corruption() {
        let (_tmp, mut c) = fixture();
        c.epochs = 1;
        c.create().unwrap();
        let v = c.inputs.remove("b").unwrap();
        assert!(c.run(false).is_err());
        c.inputs.insert("b".into(), v);
        fs::write(c.models.join("chain-broken.json"), "{}").unwrap();
        assert!(c.run(false).is_err());
    }

    #[test]
    fn long_chain_uses_first_and_last_parameters() {
        let (_tmp, mut c) = fixture();
        c.epochs = 1;
        c.hidden = 2;
        c.parameters = (0..1024).map(|i| format!("x{i}")).collect();
        c.inputs = c.parameters.iter().map(|k| (k.clone(), 0.)).collect();
        fs::write(
            &c.csv,
            format!(
                "{},score\n{}0\n{}1\n",
                c.parameters.join(","),
                "0,".repeat(1024),
                "1,".repeat(1024)
            ),
        )
        .unwrap();
        c.create().unwrap();
        for key in ["x0", "x1023"] {
            c.inputs.insert(key.into(), 1.);
            let result = c.run(true).unwrap();
            assert_eq!(
                result["chains"][0]["states"].as_array().unwrap().len(),
                1023
            );
            assert!((result["prediction"].as_f64().unwrap() - 1. / 1024.).abs() < 1e-10);
            c.inputs.insert(key.into(), 0.);
        }
    }

    #[test]
    fn invalid_yaml_and_data() {
        let (tmp, c) = fixture();
        let path = tmp.path().join("industry.yaml");
        for invalid in [
            include_str!("../industry.yaml").replace("600", "0"),
            include_str!("../industry.yaml").replace("a, b", "a, a"),
        ] {
            fs::write(&path, invalid).unwrap();
            assert!(Config::load(&path).is_err());
        }
        fs::write(&c.csv, "a,b,c,d,e,f,score\n1,2,3,4,5,NaN,7\n").unwrap();
        assert!(c.create().is_err());
        assert!(!c.models.exists());
    }
}

/// Train a numeric chain independently of the CLI and filesystem.
#[derive(Clone, Debug)]
pub struct NumericTraining {
    pub parameters: Vec<String>,
    pub target: String,
    pub hidden: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub seed: u64,
}

impl NumericTraining {
    pub fn train(&self, rows: Vec<Vec<f64>>) -> Result<Chain> {
        let mut names = HashSet::new();
        ensure!(
            self.parameters.len() >= 2
                && self
                    .parameters
                    .iter()
                    .chain([&self.target])
                    .all(|k| !k.trim().is_empty() && names.insert(k)),
            "Provide at least two unique input names and a distinct target"
        );
        ensure!(
            self.epochs > 0
                && (1..=4096).contains(&self.hidden)
                && self.learning_rate.is_finite()
                && self.learning_rate > 0.,
            "Invalid training settings"
        );
        ensure!(
            rows.iter()
                .all(|r| r.len() == self.parameters.len() + 1 && r.iter().all(|v| v.is_finite())),
            "Invalid training row"
        );
        let config = Config {
            parameters: self.parameters.clone(),
            target: self.target.clone(),
            csv: PathBuf::new(),
            models: PathBuf::new(),
            epochs: self.epochs,
            hidden: self.hidden,
            learning_rate: self.learning_rate,
            inputs: BTreeMap::new(),
            seed: Some(self.seed),
        };
        Chain::train(&config, rows, self.seed)
    }
}
