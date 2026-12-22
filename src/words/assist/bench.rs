use super::*;
use std::time::Instant;
pub(super) fn evaluate(e: &Engine, path: &Path) -> Result<Value> {
    ensure!(
        path.canonicalize().ok() != e.config.corpus.canonicalize().ok(),
        "Use a separate held-out file"
    );
    if let Some(val) = &e.config.compute.validation {
        ensure!(
            path.canonicalize()? != val.canonicalize()?,
            "Keep early stopping and benchmark data separate"
        );
    }
    let text = fs::read_to_string(path)?;
    let mut times = vec![];
    let (mut top1, mut top5, mut saved, mut keys, mut count, mut unseen) = (0, 0, 0, 0, 0, 0);
    for line in text.lines() {
        let target = prefix(&e.config, line);
        let n = target.chars().count();
        if n < 4 {
            continue;
        }
        let history = &line[..line.len() - target.len()];
        let target = target.to_lowercase();
        count += 1;
        keys += n;
        if !e.index.contains_key(&target) {
            unseen += 1;
        }
        let mut query = history.to_string();
        let mut accepted = false;
        for (i, ch) in target.chars().take(n - 1).enumerate() {
            query.push(ch);
            let start = Instant::now();
            let choices = e.predict(&query);
            times.push(start.elapsed().as_secs_f64() * 1000.);
            if i == 2 {
                top1 += usize::from(choices.first() == Some(&target));
                top5 += usize::from(choices.iter().take(5).any(|x| x == &target));
            }
            if !accepted && choices.first() == Some(&target) {
                saved += n - i - 2;
                accepted = true;
            }
        }
    }
    ensure!(
        count > 0,
        "Expected lines ending in a word of at least four characters"
    );
    times.sort_by(f64::total_cmp);
    let percentile = |p: usize| times[(times.len() * p).div_ceil(100) - 1];
    Ok(
        json!({"examples":count,"unseen":unseen,"queries":times.len(),"top1_at_3":top1 as f64/count as f64,"top5_at_3":top5 as f64/count as f64,"keystroke_savings":saved as f64/keys as f64,"p95_ms":percentile(95),"p99_ms":percentile(99)}),
    )
}
