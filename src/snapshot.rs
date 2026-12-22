//! Portable JSON Lines snapshots. Keep original model bytes and filename
//! ordering so floating point results survive a round trip unchanged.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

#[derive(Serialize, Deserialize)]
struct Header {
    version: u32,
    kind: String,
    models: usize,
}
#[derive(Serialize, Deserialize)]
struct Entry {
    name: String,
    data: String,
}

fn matches(name: &str, kind: &str) -> bool {
    name.starts_with(&format!("{kind}-")) && name.ends_with(".json")
}

pub fn paths(dir: &Path, kind: &str) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)
        .with_context(|| format!("Cannot read {}. Run create or restore first", dir.display()))?
    {
        let path = entry?.path();
        if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| matches(s, kind))
        {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

fn check_name(name: &str, kind: &str) -> Result<()> {
    ensure!(
        matches(name, kind)
            && !name.contains(['/', '\\', ':'])
            && !name.chars().any(char::is_control),
        "Invalid model filename {name:?}"
    );
    Ok(())
}

fn save(
    file: &Path,
    dir: &Path,
    kind: &str,
    validate: impl Fn(&[u8]) -> Result<()>,
) -> Result<usize> {
    let list = paths(dir, kind)?;
    ensure!(!list.is_empty(), "No models to save. Run create first");
    ensure!(
        !file
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| matches(n, "chain") || matches(n, "words")),
        "Use a .chains filename to avoid model discovery"
    );
    let mut tmp = NamedTempFile::new_in(file.parent().unwrap_or(Path::new(".")))?;
    serde_json::to_writer(
        &mut tmp,
        &Header {
            version: 1,
            kind: kind.into(),
            models: list.len(),
        },
    )?;
    writeln!(tmp)?;
    for path in &list {
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        check_name(&name, kind)?;
        let data = fs::read_to_string(path)?;
        validate(data.as_bytes()).with_context(|| format!("Invalid model {name}"))?;
        serde_json::to_writer(&mut tmp, &Entry { name, data })?;
        writeln!(tmp)?;
    }
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(file).with_context(|| {
        format!(
            "Cannot save {} without overwriting. Choose a new filename",
            file.display()
        )
    })?;
    Ok(list.len())
}

// Validate and stage all members before publishing any. An identical file
// can stay in place, including when retrying an interrupted restore.
fn restore(
    file: &Path,
    dir: &Path,
    kind: &str,
    validate: impl Fn(&[u8]) -> Result<()>,
) -> Result<usize> {
    let mut lines = BufReader::new(File::open(file)?).lines();
    let header: Header = serde_json::from_str(&lines.next().context("Empty snapshot")??)?;
    ensure!(
        header.version == 1 && header.kind == kind && header.models > 0,
        "Wrong snapshot type or version"
    );
    fs::create_dir_all(dir)?;
    let mut pending = Vec::new();
    let mut names = BTreeSet::new();
    for line in lines {
        let entry: Entry = serde_json::from_str(&line?)?;
        check_name(&entry.name, kind)?;
        ensure!(
            names.insert(entry.name.clone()) && names.len() <= header.models,
            "Duplicate or unexpected snapshot member"
        );
        validate(entry.data.as_bytes()).with_context(|| format!("Invalid model {}", entry.name))?;
        let path = dir.join(entry.name);
        if path.try_exists()? {
            ensure!(
                fs::read(&path)? == entry.data.as_bytes(),
                "Conflicting model {}. Choose a fresh models directory",
                path.display()
            );
        } else {
            let mut tmp = NamedTempFile::new_in(dir)?;
            tmp.write_all(entry.data.as_bytes())?;
            tmp.as_file().sync_all()?;
            pending.push((tmp.into_temp_path(), path));
        }
    }
    ensure!(names.len() == header.models, "Incomplete snapshot");
    for p in paths(dir, kind)? {
        ensure!(
            names.contains(p.file_name().unwrap().to_str().unwrap()),
            "Extra model {}. Choose a fresh models directory",
            p.display()
        );
    }
    for (tmp, path) in pending {
        tmp.persist_noclobber(path)?;
    }
    Ok(header.models)
}

pub fn command(
    action: &str,
    file: &str,
    dir: &Path,
    kind: &str,
    validate: impl Fn(&[u8]) -> Result<()>,
) -> Result<()> {
    let count = match action {
        "save" => save(Path::new(file), dir, kind, validate)?,
        "restore" => restore(Path::new(file), dir, kind, validate)?,
        _ => anyhow::bail!("Unknown snapshot action"),
    };
    println!(
        "{}",
        json!({"action":action,"file":file,"models":count,"directory":dir})
    );
    Ok(())
}
