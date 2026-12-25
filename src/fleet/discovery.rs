//! Provisional classifications from the admitted schema. No unit conversion or device access.
use super::*;

#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Discovery {
    pub alias: Option<String>,
    pub family: Option<Family>,
    pub matched: Option<String>,
    pub evidence: Vec<String>,
}

// Distinctive pairs take precedence over broad family votes. Avoid guessing an
// equipment type from a single field such as temperature or current.
const PAIRS: &[(&str, &str, &str)] = &[
    ("pump", "flow", "pressure"),
    ("compressor", "suction", "discharge"),
    ("motor", "rpm", "current"),
    ("reaction-wheel", "momentum", "rpm"),
    ("servo", "position", "torque"),
    ("valve", "opening", "flow"),
    ("inverter", "dc", "ac"),
    ("chiller", "coolant", "temperature"),
    ("conveyor", "belt", "speed"),
    ("thruster", "thrust", "rpm"),
    ("gripper", "grip", "force"),
    ("transformer", "primary", "secondary"),
];
const GROUPS: &[(Family, &str, &[&str])] = &[
    (
        Family::Rotary,
        "rotary",
        &["rpm", "speed", "torque", "vibration", "momentum"],
    ),
    (
        Family::Fluid,
        "fluid",
        &[
            "flow", "pressure", "psi", "bar", "level", "permeate", "airflow",
        ],
    ),
    (
        Family::Thermal,
        "thermal",
        &["temperature", "temp", "heat", "coolant", "humidity"],
    ),
    (
        Family::Motion,
        "motion",
        &["position", "angle", "travel", "force", "azimuth", "opening"],
    ),
    (
        Family::Power,
        "power",
        &["voltage", "current", "power", "watts", "amps", "kw"],
    ),
    (
        Family::Sensing,
        "sensing",
        &["reading", "latency", "signal", "counts"],
    ),
];

impl Discovery {
    pub fn infer(
        alias: Option<String>,
        signals: &[Signal],
        catalog: &Map<Control>,
    ) -> (String, Self) {
        // A shared type prefix lets producers introduce arbitrary new types
        // without a catalog change, e.g. capstan.speed and capstan.load.
        let prefix = signals
            .first()
            .and_then(|s| s.key.split_once('.'))
            .map(|(p, _)| p)
            .filter(|p| {
                signals.len() >= 2
                    && name(p)
                    && signals.iter().all(|s| {
                        s.key
                            .split_once('.')
                            .is_some_and(|(k, v)| k == *p && name(v))
                    })
            });
        if let Some(id) = prefix.filter(|id| catalog.contains_key(*id)) {
            return (
                alias.clone().unwrap_or_else(|| id.to_owned()),
                Self {
                    alias,
                    family: Some(catalog[id].family),
                    matched: Some(id.to_owned()),
                    evidence: vec![format!("{id}.")],
                },
            );
        }
        let mut words = BTreeSet::new();
        for signal in signals {
            for part in signal
                .key
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|s| !s.is_empty())
            {
                words.insert(part.to_ascii_lowercase());
            }
        }
        let mut matches = PAIRS.iter().filter(|(id, a, b)| {
            catalog.contains_key(*id) && words.contains(*a) && words.contains(*b)
        });
        let mut result = Self {
            alias,
            family: None,
            matched: None,
            evidence: vec![],
        };
        let mut label = "generic";
        if let (Some(&(id, a, b)), None) = (matches.next(), matches.next()) {
            result.family = Some(catalog[id].family);
            result.matched = Some(id.into());
            result.evidence = vec![a.into(), b.into()];
            label = id;
        } else {
            let mut best = 0;
            for &(family, id, terms) in GROUPS {
                let hits: Vec<_> = terms
                    .iter()
                    .filter(|&&t| words.contains(t))
                    .map(|&s| s.to_owned())
                    .collect();
                if hits.len() > best {
                    best = hits.len();
                    result.family = Some(family);
                    label = id;
                    result.evidence = hits;
                } else if hits.len() == best && best > 0 {
                    result.family = None;
                    label = "generic";
                    result.evidence.extend(hits);
                }
            }
        }
        if let Some(id) = prefix {
            result.evidence.insert(0, format!("{id}."));
            return (
                result.alias.clone().unwrap_or_else(|| id.to_owned()),
                result,
            );
        }
        let control = result.alias.clone().unwrap_or_else(|| {
            if result.matched.is_none() && result.family.is_some() {
                format!("auto-{label}")
            } else {
                label.into()
            }
        });
        (control, result)
    }
}

impl Asset {
    pub(super) fn describe(&self, catalog: &Map<Control>) -> Value {
        if let Some(d) = &self.discovery {
            let inspection = d
                .matched
                .as_ref()
                .and_then(|id| catalog.get(id))
                .map(|c| &c.inspection);
            json!({"source":"inferred","family":d.family,"match":d.matched,"evidence":d.evidence,"inspection_hint":inspection})
        } else {
            let c = &catalog[&self.control];
            json!({"source":"declared","family":c.family,"inspection_hint":c.inspection})
        }
    }
}
