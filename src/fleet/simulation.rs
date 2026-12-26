//! Dimensionless first-order response and cumulative damage models.
//! All coefficients and service intervals are synthetic.
use super::*;

#[derive(Default)]
pub(super) struct Plant {
    feedback: f64,
    pub(super) wear: f64,
    previous: f64,
    service: Vec<String>,
}
impl Plant {
    pub(super) fn step(&mut self, hour: u64, index: usize, c: &Control) -> Map<f64> {
        if !self.service.is_empty() {
            self.wear = 0.;
        }
        let phase = hour as f64 + index as f64 * 7.;
        let demand = 0.55 + 0.35 * (phase / 6.).sin();
        let travel = (demand - self.previous).abs();
        self.previous = demand;
        let (response, stress) = match c.family {
            Family::Rotary => (0.45, demand * demand),
            Family::Fluid => (0.32, demand.sqrt()),
            Family::Thermal => (0.10, (self.feedback - demand).abs() + 0.4 * demand),
            Family::Motion => (0.75, travel * 12.),
            Family::Power => (0.92, demand.powi(3)),
            Family::Sensing => (0.60, 0.2 + travel),
        };
        self.feedback += response * (demand * (1. - 0.35 * self.wear) - self.feedback);
        self.wear = (self.wear + 0.003 + stress * 0.018).min(1.);
        let mut inputs = Map::from([
            ("demand".into(), demand),
            (c.feedback.clone(), self.feedback),
            ("stress".into(), stress),
        ]);
        if hour >= 12 {
            inputs.insert(
                "drift".into(),
                (demand - self.feedback) + 0.015 * phase.sin(),
            );
        }
        inputs
    }
}

pub(super) fn run(
    mut config: Config,
    controls: Map<Control>,
    hours: u64,
    all: bool,
    mut out: impl Write,
) -> Result<()> {
    if all {
        for (id, c) in &controls {
            let key = format!("demo-{id}");
            ensure!(
                !config.assets.contains_key(&key),
                "Duplicate demo asset {key}"
            );
            config.assets.insert(
                key,
                Plan {
                    control: id.clone(),
                    tasks: Map::from([(
                        c.inspection.clone(),
                        Task {
                            limit: None,
                            interval: 96,
                            threshold: Some(0.7),
                            first_due: None,
                        },
                    )]),
                },
            );
        }
    }
    ensure!(!config.assets.is_empty(), "Configure assets or use --all");
    let mut fleet = Fleet::new(config, controls, None)?;
    let mut plants: Vec<_> = fleet
        .assets
        .keys()
        .map(|id| (id.clone(), Plant::default()))
        .collect();
    for hour in 0..hours {
        let free = None; // offline runs depend only on the configured logical budget
        for (i, (id, plant)) in plants.iter_mut().enumerate() {
            let c = &fleet.controls[&fleet.assets[id].control];
            let inputs = plant.step(hour, i, c);
            let event = Event {
                asset: id.clone(),
                hour,
                inputs,
                wear: (hour % fleet.c.observe_every == 0).then_some(plant.wear),
                completed: std::mem::take(&mut plant.service),
                ..Default::default()
            };
            let mut update = fleet.update(event, free)?;
            plant.service = update.due.clone();
            update.row["true_wear"] = json!(plant.wear);
            update.row["feedback"] = json!(plant.feedback);
            update.row["demand"] = json!(plant.previous);
            let row = update.output();
            writeln!(out, "{row}")?;
        }
    }
    Ok(())
}
