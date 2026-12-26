//! Read-only minute compressor frames, normalized to hourly fleet observations.
use super::*;
use std::{collections::BTreeMap, io::BufRead};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    asset: String,
    unix_seconds: u64,
    pressure: f64,
    pressure_unit: String,
    temperature: f64,
    temperature_unit: String,
    current: f64,
    current_unit: String,
}
impl Frame {
    fn normalized(&self) -> Result<[f64; 3]> {
        let kpa = match self.pressure_unit.as_str() {
            "Pa" => self.pressure / 1000.,
            "kPa" => self.pressure,
            "bar" => self.pressure * 100.,
            _ => anyhow::bail!("expected absolute Pa, kPa or bar"),
        };
        let c = match self.temperature_unit.as_str() {
            "degC" => self.temperature,
            "K" => self.temperature - 273.15,
            "degF" => (self.temperature - 32.) * 5. / 9.,
            _ => anyhow::bail!("unknown temperature unit"),
        };
        let a = match self.current_unit.as_str() {
            "A" => self.current,
            "mA" => self.current / 1000.,
            _ => anyhow::bail!("unknown current unit"),
        };
        ensure!(
            kpa.is_finite()
                && kpa >= 0.
                && c.is_finite()
                && c >= -273.15
                && a.is_finite()
                && a >= 0.,
            "invalid absolute pressure, temperature or RMS current"
        );
        Ok([kpa, c, a])
    }
}
#[derive(Default)]
struct Hour {
    last: u64,
    count: u64,
    sum: [f64; 3],
}
impl Hour {
    fn flush(&self, asset: &str, k: &mut FleetKernel) -> Result<()> {
        let [p, c, a] = self.sum.map(|s| s / self.count as f64);
        ensure!([p, c, a].iter().all(|v| v.is_finite()), "invalid aggregate");
        k.update(
            json!({"asset":asset,"control":"compressor","hour":self.last/3600,
            "inputs":{"pressure_kpa":p,"temperature_c":c,"current_a":a}}),
            None,
        )?;
        Ok(())
    }
}
pub fn read(input: impl BufRead) -> Result<Value> {
    let mut k = FleetKernel::from_yaml("{}")?;
    let mut pending = BTreeMap::<String, Hour>::new();
    let (mut minutes, mut gaps, mut partial, mut hours) = (0u64, 0u64, 0u64, 0u64);
    for line in input.lines() {
        let r: Frame = serde_json::from_str(&line?)?;
        ensure!(
            r.unix_seconds.is_multiple_of(60),
            "expected UTC minute boundary"
        );
        let values = r.normalized()?;
        let h = pending.entry(r.asset.clone()).or_default();
        if h.count > 0 {
            ensure!(r.unix_seconds > h.last, "duplicate or reversed minute");
            gaps = gaps
                .checked_add((r.unix_seconds - h.last) / 60 - 1)
                .context("gap count overflow")?;
            if h.last / 3600 != r.unix_seconds / 3600 {
                h.flush(&r.asset, &mut k)?;
                partial += u64::from(h.count < 60);
                hours += 1;
                *h = Hour::default();
            }
        }
        h.last = r.unix_seconds;
        h.count += 1;
        minutes += 1;
        for (sum, v) in h.sum.iter_mut().zip(values) {
            *sum += v;
        }
    }
    ensure!(minutes > 0, "empty compressor replay");
    for (asset, h) in pending {
        h.flush(&asset, &mut k)?;
        partial += u64::from(h.count < 60);
        hours += 1;
    }
    Ok(
        json!({"minutes":minutes,"missing_minutes":gaps,"partial_hours":partial,"asset_hours":hours,"checkpoint":k.checkpoint()?}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn frame(t: u64) -> Value {
        json!({"asset":"a","unix_seconds":t,"pressure":1.,"pressure_unit":"bar","temperature":68.,"temperature_unit":"degF","current":2500.,"current_unit":"mA"})
    }
    #[test]
    fn normalized_fixture_and_gaps() -> Result<()> {
        let source = format!("{}\n{}\n{}", frame(0), frame(60), frame(3600));
        let result = read(source.as_bytes())?;
        assert_eq!(result["missing_minutes"], 58);
        assert_eq!(result["partial_hours"], 2);
        let mut k = FleetKernel::from_yaml("{}")?;
        for hour in 0..2 {
            k.update(json!({"asset":"a","control":"compressor","hour":hour,"inputs":{"pressure_kpa":100.,"temperature_c":20.,"current_a":2.5}}),None)?;
        }
        assert_eq!(result["checkpoint"], k.checkpoint()?);
        Ok(())
    }
    #[test]
    fn reject_bad_frames() {
        for t in [0, 60, 61] {
            assert!(read(format!("{}\n{}", frame(60), frame(t)).as_bytes()).is_err());
        }
        for (name, value) in [
            ("pressure", json!(-1)),
            ("temperature", json!(-500)),
            ("current", json!(-0.01)),
            ("pressure_unit", json!("psi")),
            ("asset", json!("")),
        ] {
            let mut r = frame(0);
            r[name] = value;
            assert!(read(r.to_string().as_bytes()).is_err());
        }
    }
}
