//! One writer per state path. Never replace a file we could not load.
use anyhow::{ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::PathBuf};
use tempfile::NamedTempFile;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record<T, P = Value> {
    version: u32,
    profile: P,
    state: T,
}

pub struct Store {
    path: PathBuf,
    profile: Value,
    existing: bool,
}
impl Store {
    pub fn open<T: DeserializeOwned>(path: PathBuf, profile: Value) -> Result<(Self, Option<T>)> {
        let state = if path.try_exists()? {
            let r: Record<T> =
                serde_json::from_reader(std::io::BufReader::new(fs::File::open(&path)?))
                    .context("Invalid checkpoint")?;
            ensure!(
                r.version == 1 && r.profile == profile,
                "Checkpoint version or equipment profile mismatch"
            );
            Some(r.state)
        } else {
            None
        };
        Ok((
            Self {
                path,
                profile,
                existing: state.is_some(),
            },
            state,
        ))
    }
    pub fn save<T: Serialize>(&mut self, state: &T) -> Result<()> {
        let mut tmp =
            NamedTempFile::new_in(self.path.parent().context("Missing checkpoint directory")?)?;
        let mut writer = std::io::BufWriter::new(&mut tmp);
        serde_json::to_writer(
            &mut writer,
            &Record {
                version: 1,
                profile: &self.profile,
                state,
            },
        )?;
        std::io::Write::flush(&mut writer)?;
        drop(writer);
        tmp.as_file().sync_all()?;
        if self.existing {
            tmp.persist(&self.path)?;
        } else {
            tmp.persist_noclobber(&self.path)?;
            self.existing = true;
        }
        Ok(())
    }
}
