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

#[test]
fn streaming_and_value_records_interoperate() {
    let profile = "observe_every: 1\n";
    let mut k = FleetKernel::from_yaml(profile).unwrap();
    let event =
        |h| json!({"asset":"m","control":"motor","hour":h,"wear":0.52,"inputs":{"rpm":1432.1}});
    for h in 0..40 {
        k.update(event(h), None).unwrap();
    }
    let mut bytes = Vec::new();
    k.write_checkpoint(&mut bytes).unwrap();
    let value = k.checkpoint().unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
        value
    );
    let legacy = serde_json::to_vec(&value).unwrap();
    for data in [&bytes, &legacy] {
        let mut other = FleetKernel::read_checkpoint(profile, data.as_slice()).unwrap();
        let mut original = FleetKernel::from_checkpoint(profile, value.clone()).unwrap();
        assert_eq!(
            other.update(event(40), None).unwrap(),
            original.update(event(40), None).unwrap()
        );
        assert_eq!(other.checkpoint().unwrap(), original.checkpoint().unwrap());
        assert!(FleetKernel::read_checkpoint("observe_every: 2", data.as_slice()).is_err());
        assert!(FleetKernel::read_checkpoint(profile, &data[..data.len() - 2]).is_err());
    }
}
