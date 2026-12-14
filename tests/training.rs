use scribblenet::*;

/// Numerically check every parameter gradient of a small MLP.
#[test]
fn mlp_gradients_match_finite_differences() {
    let mut rng = Rng::new(42);
    let mut net = Sequential::new()
        .then(Dense::new(4, 6, &mut rng))
        .then(Relu::default())
        .then(Dense::new(6, 3, &mut rng));
    let x = Tensor::from_vec(&[5, 4], (0..20).map(|_| rng.normal()).collect());
    let labels = [0, 2, 1, 1, 0];

    let (_, g) = softmax_cross_entropy(&net.forward(&x), &labels);
    net.backward(&g);
    let analytic: Vec<Vec<f64>> = net.params().iter().map(|p| p.grad.to_vec()).collect();

    let eps = 1e-6;
    let mut checked = 0;
    for (pi, grads) in analytic.iter().enumerate() {
        for (i, &a) in grads.iter().enumerate() {
            let mut loss_at = |delta: f64| {
                net.params()[pi].value[i] += delta;
                let l = softmax_cross_entropy(&net.forward(&x), &labels).0;
                net.params()[pi].value[i] -= delta;
                l
            };
            let num = (loss_at(eps) - loss_at(-eps)) / (2.0 * eps);
            assert!((num - a).abs() < 1e-6, "param {pi}[{i}]: {num} vs {a}");
            checked += 1;
        }
    }
    assert_eq!(checked, 4 * 6 + 6 + 6 * 3 + 3);
}

/// XOR is not linearly separable, so solving it needs the hidden layer to learn.
#[test]
fn mlp_learns_xor() {
    let mut rng = Rng::new(1);
    let mut net = Sequential::new()
        .then(Dense::new(2, 8, &mut rng))
        .then(Relu::default())
        .then(Dense::new(8, 2, &mut rng));
    let mut opt = Sgd::new(0.1, 0.9);
    let x = Tensor::from_vec(&[4, 2], vec![0., 0., 0., 1., 1., 0., 1., 1.]);
    let labels = [0, 1, 1, 0];
    let mut last = f64::MAX;
    for _ in 0..500 {
        let (loss, g) = softmax_cross_entropy(&net.forward(&x), &labels);
        net.backward(&g);
        opt.step(&mut net);
        last = loss;
    }
    assert!(last < 0.01, "loss {last}");
    let logits = net.forward(&x);
    for (i, &y) in labels.iter().enumerate() {
        let row = &logits.data[i * 2..i * 2 + 2];
        assert_eq!(usize::from(row[1] > row[0]), y);
    }
}
