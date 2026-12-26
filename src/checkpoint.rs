//! One writer per state path. Never replace a file we could not load.
use anyhow::{ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::PathBuf};
use tempfile::NamedTempFile;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Record<T, P = Value> {
    pub(crate) version: u32,
    pub(crate) profile: P,
    pub(crate) state: T,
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

use std::{
    io::Write,
    sync::mpsc::{sync_channel, SyncSender},
    thread,
};

/// A rendezvous lets inference work one event ahead of the single writer.
/// The writer owns stdout so a failed save cannot acknowledge later work.
pub type Replies<T> = SyncSender<(Option<T>, Value)>;

pub fn pipeline<T: Send + 'static>(
    infer: impl FnOnce(Replies<T>) -> Result<()> + Send + 'static,
    mut save: impl FnMut(T) -> Result<()>,
    mut out: impl Write,
) -> Result<()> {
    let (tx, rx) = sync_channel(0);
    // Keep I/O errors on the main thread even if stdin is waiting for more data.
    let worker = thread::Builder::new()
        .name("inference".into())
        .spawn(move || infer(tx))?;
    for (snapshot, row) in rx {
        if let Some(state) = snapshot {
            save(state)?;
        }
        writeln!(out, "{row}")?;
        out.flush()?;
    }
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("Inference thread panicked"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn inference_overlaps_save_but_replies_follow_successful_saves() {
        let (ready, wait) = sync_channel(0);
        let mut saves = vec![];
        let mut output = vec![];
        let result = pipeline(
            move |tx| {
                tx.send((Some(1), json!(1)))?;
                // The second inference can finish while the first save waits.
                ready.send(())?;
                tx.send((Some(2), json!(2)))?;
                Ok(())
            },
            |n| {
                saves.push(n);
                if n == 1 {
                    wait.recv_timeout(std::time::Duration::from_secs(5))?;
                }
                ensure!(n != 2, "storage failed");
                Ok(())
            },
            &mut output,
        );
        assert_eq!(result.unwrap_err().to_string(), "storage failed");
        assert_eq!(saves, [1, 2]);
        assert_eq!(output, b"1\n");
    }
}
