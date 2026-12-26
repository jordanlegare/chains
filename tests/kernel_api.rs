use industry::{FleetKernel, NumericTraining};
use serde_json::json;

#[test]
fn fleet_checkpoint_replays_identically_and_rejects_wrong_profile() {
    let profile = "observe_every: 1\n";
    let mut direct = FleetKernel::from_yaml(profile).unwrap();
    let event = |hour| {
        json!({"asset":"motor-1","control":"motor","hour":hour,
        "inputs":{"rpm":100.0 + hour as f64},"wear":0.2})
    };
    direct.update(event(0), None).unwrap();
    let saved = direct.checkpoint().unwrap();
    assert!(FleetKernel::from_checkpoint("observe_every: 2\n", saved.clone()).is_err());
    let mut restored = FleetKernel::from_checkpoint(profile, saved).unwrap();
    for hour in 1..40 {
        assert_eq!(
            direct.update(event(hour), None).unwrap(),
            restored.update(event(hour), None).unwrap()
        );
    }
    assert_eq!(direct.checkpoint().unwrap(), restored.checkpoint().unwrap());
    assert!(restored.update(event(39), None).is_err());
}

#[test]
fn numeric_library_rejects_malformed_rows_and_predicts() {
    let spec = NumericTraining {
        parameters: vec!["x".into(), "y".into()],
        target: "z".into(),
        hidden: 2,
        epochs: 20,
        learning_rate: 0.01,
        seed: 42,
    };
    assert!(spec.train(vec![vec![0.], vec![1.]]).is_err());
    let chain = spec
        .train(vec![vec![0., 0., 0.], vec![1., 1., 2.]])
        .unwrap();
    assert!(chain
        .predict_schema(&spec.parameters, &spec.target, vec![0.5, 0.5])
        .unwrap()
        .0
        .is_finite());
    assert!(chain
        .predict_schema(&spec.parameters, &spec.target, vec![f64::NAN, 0.])
        .is_err());
}
