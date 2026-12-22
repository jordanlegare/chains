//! Google Books v3 English unigrams. Partition on disk before selecting
//! the global top K so case variants across different shards count together.
use super::Options;
use anyhow::{ensure, Context, Result};
use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use serde::Deserialize;
use std::sync::Mutex;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap, HashMap},
    fs::{self, File},
    hash::{BuildHasher, RandomState},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Settings {
    pub(super) from_year: u16,
    pub(super) to_year: u16,
    min_count: u64,
    max_words: usize,
    pub(super) power: f64,
}

impl Settings {
    fn parse(&self, line: &str, c: &Options) -> Result<Option<(String, u64)>> {
        let mut fields = line.split('\t');
        let word = fields.next().unwrap();
        // English profile: exclude POS-tagged copies, numbers and OCR debris.
        if word.is_empty()
            || word.len() > c.gru.as_ref().map_or(48, |s| s.max_word_length)
            || word.contains('_')
            || !word.starts_with(|k: char| k.is_ascii_alphabetic())
            || !word.ends_with(|k: char| k.is_ascii_alphabetic())
            || !word
                .chars()
                .all(|k| k.is_ascii_alphabetic() || c.extra.contains(k))
        {
            return Ok(None);
        }
        let mut total = 0u64;
        ensure!(
            line.contains('\t'),
            "Expected Google Books v3 word and year records"
        );
        for field in fields {
            let mut parts = field.split(',');
            let year = parts.next().context("Missing year")?.parse::<u16>()?;
            let matches = parts
                .next()
                .context("Missing match count")?
                .parse::<u64>()?;
            let _volumes = parts
                .next()
                .context("Missing volume count")?
                .parse::<u64>()?;
            ensure!(parts.next().is_none(), "Invalid yearly record");
            if (self.from_year..=self.to_year).contains(&year) {
                total = total.checked_add(matches).context("Count overflow")?;
            }
        }
        Ok((total > 0).then(|| (word.to_ascii_lowercase(), total)))
    }

    fn stream(
        &self,
        path: &Path,
        c: &Options,
        mut emit: impl FnMut(String, u64) -> Result<()>,
    ) -> Result<()> {
        let f = File::open(path)?;
        let input: Box<dyn Read> = if path.extension().is_some_and(|s| s == "gz") {
            Box::new(MultiGzDecoder::new(f))
        } else {
            Box::new(f)
        };
        let mut reader = BufReader::with_capacity(256 * 1024, input);
        let mut line = String::new();
        let mut n = 0;
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            n += 1;
            if let Some((word, count)) = self
                .parse(line.trim_end_matches(['\r', '\n']), c)
                .with_context(|| format!("Invalid line {n}"))?
            {
                emit(word, count)?;
            }
        }
        ensure!(n > 0, "Empty shard");
        Ok(())
    }

    pub(super) fn read(&self, c: &Options) -> Result<BTreeMap<String, u64>> {
        ensure!(
            self.from_year <= self.to_year
                && self.max_words > 0
                && self.power > 0.
                && self.power <= 1.,
            "Invalid google_books range, max_words or power"
        );
        let mut paths = vec![];
        if c.corpus.is_dir() {
            for e in fs::read_dir(&c.corpus)? {
                let p = e?.path();
                if p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.starts_with("1-") && s.ends_with(".gz"))
                {
                    paths.push(p);
                }
            }
            paths.sort();
        } else {
            paths.push(c.corpus.clone());
        }
        ensure!(
            !paths.is_empty(),
            "No 1-*.gz files found in {}",
            c.corpus.display()
        );
        let tmp = tempfile::tempdir()?;
        let buckets: Vec<_> = (0..64).map(|i| tmp.path().join(i.to_string())).collect();
        let writers = buckets
            .iter()
            .map(|p| File::create(p).map(BufWriter::new).map(Mutex::new))
            .collect::<std::io::Result<Vec<_>>>()?;
        let hash = RandomState::new();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(c.compute.cpu_threads)
            .build()?;
        pool.install(|| {
            paths.par_iter().enumerate().try_for_each(|(i, path)| {
                eprintln!("[{}/{}] Reading {}", i + 1, paths.len(), path.display());
                self.stream(path, c, |word, count| {
                    let idx = hash.hash_one(&word) as usize % writers.len();
                    writeln!(writers[idx].lock().unwrap(), "{word}\t{count}")?;
                    Ok(())
                })
                .with_context(|| format!("Cannot ingest {}", path.display()))
            })
        })?;
        for w in writers {
            w.into_inner().unwrap().flush()?;
        }
        let mut top = BinaryHeap::new();
        for path in buckets {
            let mut counts = HashMap::<String, u64>::new();
            for line in BufReader::new(File::open(path)?).lines() {
                let line = line?;
                let (word, n) = line.split_once('\t').context("Invalid temporary record")?;
                let total = counts.entry(word.into()).or_default();
                *total = total
                    .checked_add(n.parse()?)
                    .context("Word count overflow")?;
            }
            for (word, count) in counts {
                if count >= self.min_count {
                    top.push(Reverse((count, word)));
                    if top.len() > self.max_words {
                        top.pop();
                    }
                }
            }
        }
        ensure!(
            !top.is_empty(),
            "No eligible English words. Check shards, years and min_count"
        );
        eprintln!("Training on {} distinct words", top.len());
        Ok(top.into_iter().map(|Reverse((n, w))| (w, n)).collect())
    }
}
