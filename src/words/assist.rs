//! Local ranking SDK. Only explicit feedback updates the profile.
mod bench;
mod context;
mod learning;
use super::{prefix, Options, Predictor};
use anyhow::{ensure, Context, Result};
use context::Contexts;
use fst::{IntoStreamer, Map, Streamer};
use learning::{dot, Features, Profile, Scores};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufRead, Write},
    path::Path,
};

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Event {
    Accept,
    Reject,
    Manual,
    Correct,
}

pub struct Engine {
    config: Options,
    model: Predictor,
    index: Map<Vec<u8>>,
    profile: Profile,
    context: Contexts,
}
struct Ranking {
    x: Features,
    rows: BTreeMap<String, Scores>,
    group: String,
    key: String,
}
impl Ranking {
    fn sorted(&self, profile: &Profile, expert: bool) -> Vec<String> {
        let weights = profile.gate.weights(&self.x);
        let mut items: Vec<_> = self
            .rows
            .iter()
            .filter_map(|(word, s)| {
                let mut scores = *s;
                if !expert {
                    scores[5] = 0.;
                }
                if scores.iter().all(|v| *v == 0.) {
                    return None;
                }
                let score = dot(&weights, &scores);
                Some((word.clone(), score))
            })
            .collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1));
        items.into_iter().map(|(word, _)| word).collect()
    }
}
fn store(path: &Path, v: &impl Serialize) -> Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    serde_json::to_writer(&mut file, v)?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}
fn read<T: serde::de::DeserializeOwned + Default>(path: &Path) -> Result<T> {
    if path.try_exists()? {
        Ok(serde_json::from_slice(&fs::read(path)?)?)
    } else {
        Ok(T::default())
    }
}

impl Engine {
    /// Load a word configuration, compatible ensemble and optional sidecars.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let config = Options::load(path.as_ref())?;
        let mut model = Predictor::load(&config)?;
        let index = Map::from_iter(std::mem::take(&mut model.counts))?;
        let context = read(&config.models.join("context.json"))?;
        let profile = read(&config.models.join("profile.json"))?;
        Ok(Self {
            model,
            config,
            index,
            context,
            profile,
        })
    }
    fn lookup(&self, key: &str, cap: usize) -> Vec<(String, u64)> {
        let mut stream = self.index.range().ge(key).into_stream();
        let mut best = std::collections::BinaryHeap::new();
        while let Some((w, n)) = stream.next() {
            if !w.starts_with(key.as_bytes()) {
                break;
            }
            if best.len() < cap
                || best.peek().is_some_and(
                    |(std::cmp::Reverse(count), _): &(std::cmp::Reverse<u64>, String)| *count < n,
                )
            {
                best.push((std::cmp::Reverse(n), std::str::from_utf8(w).unwrap().into()));
                if best.len() > cap {
                    best.pop();
                }
            }
        }
        best.into_iter()
            .map(|(std::cmp::Reverse(n), w)| (w, n))
            .collect()
    }
    fn rank(&self, line: &str) -> Ranking {
        let part = prefix(&self.config, line);
        let typed = part.to_lowercase();
        let prev: Vec<_> = line[..line.len() - part.len()]
            .rsplit(|k| !self.config.accepts(k))
            .filter(|w| !w.is_empty())
            .take(2)
            .map(str::to_lowercase)
            .collect();
        let history = prev.iter().rev().cloned().collect::<Vec<_>>().join(" ");
        let group: String = typed.chars().take(2).collect();
        let key = format!("{history}|{typed}");
        let mut rows = BTreeMap::<String, Scores>::new();
        let length = typed.chars().count();
        let x = [
            1.,
            (length as f64 / 10.).min(1.),
            prev.len() as f64 / 2.,
            f64::from(typed.contains('_')),
            f64::from(part.chars().any(char::is_uppercase)),
        ];
        if length > 128 {
            return Ranking {
                x,
                rows,
                group,
                key,
            };
        }
        if length > 0 {
            let dictionary = self.lookup(&typed, 32);
            let max = dictionary.iter().map(|(_, n)| *n).max().unwrap_or(1) as f64;
            for (w, n) in dictionary {
                rows.entry(w).or_default()[1] = (n as f64).ln_1p() / max.ln_1p();
            }
            if !rows.is_empty() {
                let limit = self.config.suggestions.max(5);
                let neural = if let Some(net) = &self.model.recurrent {
                    net.search(&typed, limit, false)
                } else {
                    self.model.suggest(&typed, limit)
                };
                for (i, w) in neural.into_iter().enumerate() {
                    rows.entry(w).or_default()[0] = 1. / (i + 1) as f64;
                }
            }
            if length >= 3 {
                for (alt, similarity) in edits(&typed) {
                    for (w, n) in self.lookup(&alt, 3) {
                        if !w.starts_with(&typed) {
                            let slot = &mut rows.entry(w.clone()).or_default()[4];
                            *slot = slot.max(
                                similarity
                                    * (if w == alt { 1. } else { 0.65 })
                                    * (1. + (n as f64).ln_1p() / 60.),
                            );
                        }
                    }
                }
            }
        }
        for (j, ctx) in [
            prev.first().map(String::as_str),
            Some(&history)
                .filter(|_| prev.len() == 2)
                .map(String::as_str),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(counts) = ctx.and_then(|k| self.context.0.get(k)) {
                let range = || {
                    counts
                        .range(typed.clone()..)
                        .take_while(|(w, _)| w.starts_with(&typed))
                };
                let max = *range().map(|(_, n)| n).max().unwrap_or(&1) as f64;
                for (w, n) in range() {
                    rows.entry(w.clone()).or_default()[2] +=
                        [0.65, 1.35][j] * (*n as f64 / max).sqrt();
                }
            }
        }
        if length > 0 {
            for (word, v) in self
                .profile
                .personal
                .range(typed.clone()..)
                .take_while(|(k, _)| k.starts_with(&typed))
            {
                if *v > 0. || rows.contains_key(word) {
                    rows.entry(word.clone()).or_default()[3] = v.tanh();
                }
            }
        }
        if let Some(net) = self.profile.experts.get(&group) {
            for (w, v) in net.distribution(&key) {
                if w.starts_with(&typed) {
                    rows.entry(w).or_default()[5] = v;
                }
            }
        }
        if length > 0 && rows.values().all(|v| v[..5].iter().all(|x| *x == 0.)) {
            for (i, w) in self
                .model
                .suggest(&typed, self.config.suggestions)
                .into_iter()
                .enumerate()
            {
                rows.entry(w).or_default()[0] = 1. / (i + 1) as f64;
            }
        }
        Ranking {
            x,
            rows,
            group,
            key,
        }
    }
    /// Return ranked replacements for the last token. A trailing space requests the next word.
    pub fn predict(&self, line: &str) -> Vec<String> {
        let r = self.rank(line);
        let active = self.profile.experts.get(&r.group).is_some_and(|e| e.active);
        r.sorted(&self.profile, active)
            .into_iter()
            .take(self.config.suggestions)
            .collect()
    }
    /// Persist explicit feedback separately from the foundational weights.
    pub fn feedback(&mut self, line: &str, word: &str, event: Event) -> Result<()> {
        let word = word.to_lowercase();
        ensure!(
            !word.is_empty()
                && word.chars().count() <= 128
                && word.chars().all(|c| self.config.accepts(c)),
            "Feedback requires one valid word"
        );
        let r = self.rank(line);
        let base = r.sorted(&self.profile, false);
        let challenger = r.sorted(&self.profile, true);
        let baseline = base.first().map(String::as_str).unwrap_or("");
        let active = self.profile.experts.get(&r.group).is_some_and(|e| e.active);
        let shown = if active { &challenger } else { &base };
        let best = shown.first().map(String::as_str).unwrap_or("");
        let mut profile = self.profile.clone();
        let reward = match event {
            Event::Accept => {
                if best == word {
                    1.
                } else {
                    0.8
                }
            }
            Event::Manual => 0.3,
            Event::Reject => -0.5,
            Event::Correct => 1.,
        };
        if event != Event::Reject && !r.group.is_empty() {
            profile.observe(
                &r.group,
                &r.key,
                &word,
                baseline,
                challenger.first().map(String::as_str).unwrap_or(""),
            );
        }
        let value = profile.personal.entry(word.clone()).or_default();
        *value = (*value + reward).clamp(-6., 6.);
        if event == Event::Correct && !best.is_empty() && best != word {
            *profile.personal.entry(best.into()).or_default() -= 1.;
        }
        let other = shown
            .iter()
            .find(|w| **w != word)
            .and_then(|w| r.rows.get(w))
            .copied()
            .unwrap_or_default();
        let mut chosen = r.rows.get(&word).copied().unwrap_or_default();
        if event != Event::Reject {
            chosen[3] = 1.;
        }
        profile.gate.learn(&r.x, &chosen, &other, reward);
        let path = self.config.models.join("profile.json");
        store(&self.config.models.join("rollback.json"), &self.profile)?;
        store(&path, &profile)?;
        self.profile = profile;
        Ok(())
    }
    pub fn status(&self) -> Value {
        let p = &self.profile;
        json!({"models":self.model.models,"vocabulary":self.index.len(),"contexts":self.context.0.len(),"personal":p.personal.len(),"created":p.created,"promoted":p.promoted,"retired":p.retired,"active":p.experts.values().filter(|e|e.active).count()})
    }
}

fn edits(word: &str) -> Vec<(String, f64)> {
    let mut out = BTreeMap::new();
    let mut chars: Vec<_> = word.chars().collect();
    let keys = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];
    let position = |c: char| {
        keys.iter().enumerate().find_map(|(i, s)| {
            s.find(c)
                .map(|j| (j as f64 + [0., 0.25, 0.75][i], i as f64))
        })
    };
    for i in 0..chars.len() {
        let old = chars[i];
        if let Some((x, y)) = position(old) {
            for k in 'a'..='z' {
                let (u, v) = position(k).unwrap();
                if k != old && (x - u).hypot(y - v) < 1.31 {
                    chars[i] = k;
                    out.insert(chars.iter().collect(), 0.88);
                }
            }
            chars[i] = old;
        }
        if i + 1 < chars.len() {
            chars.swap(i, i + 1);
            out.insert(chars.iter().collect(), 1.);
            chars.swap(i, i + 1);
        }
        if i > 0 && chars[i - 1] == old {
            chars.remove(i);
            out.insert(chars.iter().collect(), 0.95);
            chars.insert(i, old);
        }
    }
    out.into_iter().collect()
}

#[derive(Deserialize)]
struct Request {
    line: String,
    event: Option<Event>,
    word: Option<String>,
}
fn process(engine: &mut Engine, line: &str) -> Result<Value> {
    let r: Request = serde_json::from_str(line)?;
    if let Some(event) = r.event {
        engine.feedback(&r.line, &r.word.context("Missing word")?, event)?;
    }
    Ok(
        json!({"suggestions":engine.predict(&r.line),"prefix":prefix(&engine.config,&r.line),"status":engine.status()}),
    )
}

pub fn cli(mut args: impl Iterator<Item = String>) -> Result<()> {
    let usage="industry assist CONFIG {context DIR [min_count] [cap]|predict LINE|feedback EVENT LINE WORD|bench FILE|serve|status|rollback}";
    let path = args.next().context(usage)?;
    let action = args.next().context(usage)?;
    if action == "context" {
        let c = Options::load(Path::new(&path))?;
        let dir = args.next().context(usage)?;
        let min = args.next().unwrap_or("1".into()).parse()?;
        let cap = args.next().unwrap_or("250000".into()).parse()?;
        let years = c
            .google_books
            .as_ref()
            .map_or((0, u16::MAX), |b| (b.from_year, b.to_year));
        let data = Contexts::build(Path::new(&dir), min, cap, years)?;
        fs::create_dir_all(&c.models)?;
        store(&c.models.join("context.json"), &data)?;
        println!("{}", json!({"contexts":data.0.len()}));
        return Ok(());
    }
    let mut e = Engine::open(path)?;
    let value = match action.as_str() {
        "predict" => json!({"suggestions":e.predict(&args.next().context(usage)?)}),
        "feedback" => {
            let event = serde_json::from_value(Value::String(args.next().context(usage)?))?;
            e.feedback(
                &args.next().context(usage)?,
                &args.next().context(usage)?,
                event,
            )?;
            e.status()
        }
        "status" => e.status(),
        "rollback" => {
            let next: Profile =
                serde_json::from_slice(&fs::read(e.config.models.join("rollback.json"))?)?;
            store(&e.config.models.join("profile.json"), &next)?;
            e.profile = next;
            e.status()
        }
        "bench" => bench::evaluate(&e, Path::new(&args.next().context(usage)?))?,
        "serve" => {
            for line in io::stdin().lock().lines() {
                let response =
                    process(&mut e, &line?).unwrap_or_else(|err| json!({"error":err.to_string()}));
                println!("{response}");
                io::stdout().flush()?;
            }
            return Ok(());
        }
        _ => anyhow::bail!("{usage}"),
    };
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}
