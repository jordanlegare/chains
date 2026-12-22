use anyhow::{ensure, Context, Result};
use flate2::read::MultiGzDecoder;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufRead, BufReader, Read},
    path::Path,
};
#[derive(Default, Serialize, Deserialize)]
pub(super) struct Contexts(pub BTreeMap<String, BTreeMap<String, u64>>);

impl Contexts {
    pub fn build(dir: &Path, min: u64, cap: usize, years: (u16, u16)) -> Result<Self> {
        ensure!(cap > 0 && cap < usize::MAX / 2, "Invalid context cap");
        let mut paths = vec![];
        for item in fs::read_dir(dir)? {
            let path = item?.path();
            if path.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
                (n.starts_with("2-") || n.starts_with("3-"))
                    && (n.ends_with(".gz") || n.ends_with(".tsv"))
            }) {
                paths.push(path);
            }
        }
        paths.sort();
        ensure!(!paths.is_empty(), "Expected 2-* or 3-* .gz/.tsv shards");
        let mut rows = BTreeMap::<String, u64>::new();
        for path in paths {
            eprintln!("Reading {}", path.display());
            let n = if path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("2-")
            {
                2
            } else {
                3
            };
            let file = File::open(&path)?;
            let input: Box<dyn Read> = if path.extension().unwrap() == "gz" {
                Box::new(MultiGzDecoder::new(file))
            } else {
                Box::new(file)
            };
            for line in BufReader::new(input).lines() {
                let line = line?;
                let mut parts = line.split('\t');
                let phrase = parts.next().unwrap().to_lowercase();
                if phrase.contains('_')
                    || phrase.split_whitespace().count() != n
                    || !phrase
                        .chars()
                        .all(|k| k.is_alphabetic() || " '-".contains(k))
                {
                    continue;
                }
                let mut count = 0u64;
                ensure!(line.contains('\t'), "Missing yearly data");
                for item in parts {
                    let mut fields = item.split(',');
                    let year = fields.next().unwrap().parse::<u16>()?;
                    let matches = fields.next().context("Missing count")?.parse::<u64>()?;
                    fields
                        .next()
                        .context("Missing volume count")?
                        .parse::<u64>()?;
                    ensure!(fields.next().is_none(), "Unexpected field");
                    if (years.0..=years.1).contains(&year) {
                        count = count.checked_add(matches).context("Count overflow")?;
                    }
                }
                if count >= min && count > 0 {
                    let value = rows.entry(phrase).or_default();
                    *value = value.saturating_add(count);
                    if rows.len() >= cap * 2 {
                        prune(&mut rows, cap);
                    }
                }
            }
        }
        ensure!(!rows.is_empty(), "No matching context records");
        prune(&mut rows, cap);
        let mut contexts = Self::default();
        for (phrase, count) in rows {
            let (key, w) = phrase.rsplit_once(' ').unwrap();
            contexts
                .0
                .entry(key.into())
                .or_default()
                .insert(w.into(), count);
        }
        Ok(contexts)
    }
}
fn prune(rows: &mut BTreeMap<String, u64>, cap: usize) {
    if rows.len() <= cap {
        return;
    }
    let mut pairs: Vec<_> = std::mem::take(rows).into_iter().collect();
    pairs.sort_by_key(|v| std::cmp::Reverse(v.1));
    rows.extend(pairs.into_iter().take(cap));
}
