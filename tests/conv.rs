use scribblenet::*;

fn grad_check(net: &mut Sequential, x: &Tensor, labels: &[usize]) -> usize {
    let (_, g) = softmax_cross_entropy(&net.forward(x), labels);
    net.backward(&g);
    let analytic: Vec<Vec<f64>> = net.params().iter().map(|p| p.grad.to_vec()).collect();
    let eps = 1e-6;
    let mut checked = 0;
    for (pi, grads) in analytic.iter().enumerate() {
        for (i, &a) in grads.iter().enumerate() {
            let mut loss_at = |d: f64| {
                net.params()[pi].value[i] += d;
                let l = softmax_cross_entropy(&net.forward(x), labels).0;
                net.params()[pi].value[i] -= d;
                l
            };
            let num = (loss_at(eps) - loss_at(-eps)) / (2.0 * eps);
            assert!((num - a).abs() < 1e-6, "param {pi}[{i}]: {num} vs {a}");
            checked += 1;
        }
    }
    checked
}

fn small_cnn(rng: &mut Rng) -> Sequential {
    // 2x6x6 -> conv3 (3 ch) -> 3x4x4 -> relu -> pool2 -> 3x2x2 -> dense 3
    Sequential::new()
        .then(Conv2d::new(2, 6, 6, 3, 3, rng))
        .then(Relu::default())
        .then(MaxPool2d::new(3, 4, 4, 2))
        .then(Dense::new(12, 3, rng))
}

#[test]
fn cnn_gradients_match_finite_differences() {
    let mut rng = Rng::new(7);
    let mut net = small_cnn(&mut rng);
    let x = Tensor::from_vec(&[4, 72], (0..4 * 72).map(|_| rng.normal()).collect());
    let checked = grad_check(&mut net, &x, &[0, 1, 2, 1]);
    assert_eq!(checked, 18 * 3 + 3 + 12 * 3 + 3);
}

#[test]
fn conv_input_gradient_matches_finite_differences() {
    let mut rng = Rng::new(11);
    let mut conv = Conv2d::new(2, 5, 5, 2, 3, &mut rng);
    let x = Tensor::from_vec(&[2, 50], (0..100).map(|_| rng.normal()).collect());
    let out = conv.forward(&x);
    let w: Vec<f64> = (0..out.len()).map(|_| rng.normal()).collect();
    let loss = |t: &Tensor| t.data.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>();
    let gx = conv.backward(&Tensor::from_vec(&out.shape, w.clone()));
    let eps = 1e-6;
    for i in 0..x.len() {
        let (mut p, mut m) = (x.clone(), x.clone());
        p.data[i] += eps;
        m.data[i] -= eps;
        let num = (loss(&conv.forward(&p)) - loss(&conv.forward(&m))) / (2.0 * eps);
        assert!(
            (num - gx.data[i]).abs() < 1e-6,
            "x[{i}]: {num} vs {}",
            gx.data[i]
        );
    }
}

#[test]
fn conv_known_result() {
    let mut rng = Rng::new(0);
    let mut conv = Conv2d::new(1, 3, 3, 1, 2, &mut rng);
    conv.w.data = vec![1., 0., 0., -1.]; // top-left minus bottom-right
    conv.b.data = vec![0.5];
    let x = Tensor::from_vec(&[1, 9], (1..=9).map(f64::from).collect());
    // windows: (1-5, 2-6, 4-8, 5-9) + 0.5
    assert_eq!(conv.forward(&x).data, vec![-3.5; 4]);
}

#[test]
fn maxpool_picks_max_and_routes_gradient() {
    let mut pool = MaxPool2d::new(1, 2, 4, 2);
    let x = Tensor::from_vec(&[1, 8], vec![1., 5., 2., 2., 3., 4., 9., 0.]);
    let y = pool.forward(&x);
    assert_eq!(y.data, vec![5., 9.]);
    let gx = pool.backward(&Tensor::from_vec(&[1, 2], vec![10., 20.]));
    assert_eq!(gx.data, vec![0., 10., 0., 0., 0., 0., 20., 0.]);
}

#[test]
fn adam_trains_cnn_on_toy_task() {
    // Class 0: bright top half; class 1: bright bottom half (6x6 images).
    let mut rng = Rng::new(3);
    let mut net = Sequential::new()
        .then(Conv2d::new(1, 6, 6, 4, 3, &mut rng))
        .then(Relu::default())
        .then(MaxPool2d::new(4, 4, 4, 2))
        .then(Dense::new(16, 2, &mut rng));
    let (mut data, mut labels) = (Vec::new(), Vec::new());
    for i in 0..16 {
        let label = i % 2;
        for y in 0..6 {
            for _ in 0..6 {
                let on = (y < 3) == (label == 0);
                data.push(if on { 1.0 } else { 0.0 } + 0.1 * rng.normal());
            }
        }
        labels.push(label);
    }
    let x = Tensor::from_vec(&[16, 36], data);
    let mut opt = Adam::new(0.01);
    let mut last = f64::MAX;
    for _ in 0..150 {
        let (loss, g) = softmax_cross_entropy(&net.forward(&x), &labels);
        net.backward(&g);
        opt.step(&mut net);
        last = loss;
    }
    assert!(last < 0.05, "loss {last}");
}

#[test]
fn adam_first_step_is_lr_sized() {
    // With bias correction the first Adam step is ~lr * sign(grad).
    let mut rng = Rng::new(5);
    let mut net = Sequential::new().then(Dense::new(2, 2, &mut rng));
    let before = serialize::save(&mut net);
    let x = Tensor::from_vec(&[1, 2], vec![1.0, -2.0]);
    let (_, g) = softmax_cross_entropy(&net.forward(&x), &[0]);
    net.backward(&g);
    Adam::new(0.01).step(&mut net);
    let after = serialize::save(&mut net);
    assert_ne!(before, after);
    let w: Vec<f64> = net.params()[0].value.to_vec();
    let mut rng = Rng::new(5);
    let orig = Dense::new(2, 2, &mut rng).w.data;
    for (a, b) in w.iter().zip(&orig) {
        assert!(((a - b).abs() - 0.01).abs() < 1e-6, "{a} {b}");
    }
}

#[test]
fn save_load_roundtrip_is_byte_exact() {
    let mut rng = Rng::new(9);
    let mut a = small_cnn(&mut rng);
    let bytes = serialize::save(&mut a);
    let mut b = small_cnn(&mut Rng::new(1234));
    assert_ne!(serialize::save(&mut b), bytes);
    serialize::load(&mut b, &bytes).unwrap();
    assert_eq!(serialize::save(&mut b), bytes);
    let x = Tensor::from_vec(&[2, 72], (0..144).map(|_| rng.normal()).collect());
    assert_eq!(a.forward(&x), b.forward(&x));
}

#[test]
fn load_rejects_bad_data_without_modifying_model() {
    let mut rng = Rng::new(9);
    let mut net = small_cnn(&mut rng);
    let good = serialize::save(&mut net);
    assert!(serialize::load(&mut net, b"nope").is_err());
    assert!(serialize::load(&mut net, &good[..good.len() - 1]).is_err());
    let mut trailing = good.clone();
    trailing.push(0);
    assert!(serialize::load(&mut net, &trailing).is_err());
    let mut other = Sequential::new().then(Dense::new(2, 2, &mut rng));
    assert!(serialize::load(&mut other, &good).is_err());
    assert_eq!(serialize::save(&mut net), good);
}
