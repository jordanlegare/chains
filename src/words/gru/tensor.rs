//! Masked batched GRU with Candle autograd. FP32 master weights and logits.
//! In mixed mode only the projection matrix multiplies use half precision.
use super::Network;
use anyhow::Result;
use candle_core::{DType, Device, Tensor, Var};

fn project(x: &Tensor, w: &Tensor, mixed: bool) -> candle_core::Result<Tensor> {
    if mixed {
        x.to_dtype(DType::F16)?
            .matmul(&w.to_dtype(DType::F16)?)?
            .to_dtype(DType::F32)
    } else {
        x.matmul(w)
    }
}
fn sigmoid(x: &Tensor) -> candle_core::Result<Tensor> {
    (x.neg()?.exp()? + 1.)?.recip()
}

pub(super) fn gradient(
    net: &Network,
    batch: &[(Vec<usize>, f64)],
    dev: &Device,
    mixed: bool,
    g: &mut [f64],
) -> Result<f64> {
    let (n, v, h, e) = (batch.len(), net.alphabet.len(), net.h, net.e);
    // Scale down large Books counts before any half-precision gradients.
    let divisor = if mixed {
        batch.iter().map(|(_, n)| *n).sum::<f64>().max(1.)
    } else {
        1.
    };
    let width = e + h + 1;
    let param = Var::from_vec(
        net.weights.iter().map(|w| *w as f32).collect(),
        net.size(),
        dev,
    )?;
    let matrix = |off, rows, cols| param.narrow(0, off, rows * cols)?.reshape((rows, cols));
    let embedding = matrix(0, v, e)?;
    let gates = matrix(net.gates(), 2 * h, width)?.t()?.contiguous()?;
    let candidate = matrix(net.gates() + 2 * h * width, h, width)?
        .t()?
        .contiguous()?;
    let readout = matrix(net.output(), v, h + 1)?.t()?.contiguous()?;
    let mut state = Tensor::zeros((n, h), DType::F32, dev)?;
    let ones = Tensor::ones((n, 1), DType::F32, dev)?;
    let mut loss = Tensor::zeros((), DType::F32, dev)?;
    let max = batch.iter().map(|(ids, _)| ids.len()).max().unwrap();
    for step in 0..=max {
        let mut x = vec![0f32; n * v];
        let mut targets = vec![0f32; n * v];
        for (i, (ids, count)) in batch.iter().enumerate() {
            if step > ids.len() {
                continue;
            }
            let token = if step == 0 { 0 } else { ids[step - 1] };
            x[i * v + token] = 1.;
            targets[i * v + ids.get(step).copied().unwrap_or(0)] = (*count / divisor) as f32;
        }
        let emb = Tensor::from_vec(x, (n, v), dev)?.matmul(&embedding)?;
        let input = Tensor::cat(&[&emb, &state, &ones], 1)?;
        let zr = sigmoid(&project(&input, &gates, mixed)?)?;
        let z = zr.narrow(1, 0, h)?;
        let reset = zr.narrow(1, h, h)?.mul(&state)?;
        let proposal =
            project(&Tensor::cat(&[&emb, &reset, &ones], 1)?, &candidate, mixed)?.tanh()?;
        state = proposal.add(&z.mul(&state.sub(&proposal)?)?)?;
        let logits = project(&Tensor::cat(&[&state, &ones], 1)?, &readout, mixed)?;
        let centered = logits.broadcast_sub(&logits.max_keepdim(1)?.detach())?;
        let logp = centered.broadcast_sub(&centered.exp()?.sum_keepdim(1)?.log()?)?;
        loss = loss.sub(
            &logp
                .mul(&Tensor::from_vec(targets, (n, v), dev)?)?
                .sum_all()?,
        )?;
    }
    let grad = loss.backward()?;
    let values = grad.get(&param).unwrap().to_vec1::<f32>()?;
    for (out, x) in g.iter_mut().zip(values) {
        *out = x as f64 * divisor;
    }
    Ok(loss.to_scalar::<f32>()? as f64 * divisor)
}

#[test]
fn variable_length_batch_matches_scalar() {
    use rand::SeedableRng;
    let net = Network::new(
        &std::collections::BTreeMap::from([("aba".into(), 3)]),
        4,
        5,
        &mut rand::rngs::StdRng::seed_from_u64(7),
    );
    let samples = vec![(vec![1, 2, 1], 2.), (vec![2], 1.)];
    let mut a = vec![0.; net.size()];
    let mut b = a.clone();
    let expected: f64 = samples
        .iter()
        .map(|(ids, n)| net.accumulate(ids, *n, &mut a))
        .sum();
    let actual = gradient(&net, &samples, &Device::Cpu, false, &mut b).unwrap();
    assert!((actual - expected).abs() < 1e-4);
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-4, "{x} vs {y}");
    }
}
