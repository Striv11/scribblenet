use scribblenet::digits::generate;
use scribblenet::train::{accuracy, digit_cnn, train_epoch};
use scribblenet::{Adam, Rng};
use std::time::Instant;

#[test]
fn cnn_reaches_90_percent_on_held_out_digits() {
    let start = Instant::now();
    let train = generate(200, 1); // 2000 samples
    let test = generate(60, 2); // 600 samples, independent seed
    assert!(train.len() >= 2000);

    let mut rng = Rng::new(7);
    let mut net = digit_cnn(&mut rng);
    let mut opt = Adam::new(0.003);
    let before = accuracy(&mut net, &test);
    let mut last = f64::INFINITY;
    for _ in 0..8 {
        last = train_epoch(&mut net, &mut opt, &train, 32, &mut rng);
    }
    let acc = accuracy(&mut net, &test);
    eprintln!(
        "acc {before:.3} -> {acc:.3}, loss {last:.3}, {:?}",
        start.elapsed()
    );
    assert!(
        before < 0.3,
        "untrained net should be near chance: {before}"
    );
    assert!(acc >= 0.90, "held-out accuracy {acc}");
    assert!(start.elapsed().as_secs() < 60);
}

#[test]
fn training_is_deterministic_for_a_seed() {
    let data = generate(10, 3);
    let run = || {
        let mut rng = Rng::new(5);
        let mut net = digit_cnn(&mut rng);
        let mut opt = Adam::new(0.003);
        train_epoch(&mut net, &mut opt, &data, 16, &mut rng)
    };
    assert_eq!(run().to_bits(), run().to_bits());
}
