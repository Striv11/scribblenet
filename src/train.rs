//! Mini-batch training helpers and the reference digit CNN.

use crate::digits::{Dataset, CLASSES, SIDE};
use crate::layers::{Conv2d, Dense, Layer, MaxPool2d, Relu, Sequential};
use crate::loss::softmax_cross_entropy;
use crate::optim::Adam;
use crate::rng::Rng;

/// 1x28x28 -> conv5 (4ch) -> relu -> pool2 -> dense 32 -> relu -> dense 10.
pub fn digit_cnn(rng: &mut Rng) -> Sequential {
    let conv = Conv2d::new(1, SIDE, SIDE, 4, 5, rng);
    let (oh, ow) = (conv.out_h(), conv.out_w());
    Sequential::new()
        .then(conv)
        .then(Relu::default())
        .then(MaxPool2d::new(4, oh, ow, 2))
        .then(Dense::new(4 * (oh / 2) * (ow / 2), 32, rng))
        .then(Relu::default())
        .then(Dense::new(32, CLASSES, rng))
}

/// Run one epoch of shuffled mini-batches; returns the mean batch loss.
pub fn train_epoch(
    model: &mut Sequential,
    opt: &mut Adam,
    data: &Dataset,
    batch: usize,
    rng: &mut Rng,
) -> f64 {
    let mut order: Vec<usize> = (0..data.len()).collect();
    rng.shuffle(&mut order);
    let (mut total, mut batches) = (0.0, 0);
    for idx in order.chunks(batch) {
        let (x, y) = data.batch(idx);
        let (loss, grad) = softmax_cross_entropy(&model.forward(&x), &y);
        model.backward(&grad);
        opt.step(model);
        total += loss;
        batches += 1;
    }
    total / batches as f64
}

/// Fraction of samples whose arg-max logit equals the label.
pub fn accuracy(model: &mut Sequential, data: &Dataset) -> f64 {
    let mut correct = 0;
    for start in (0..data.len()).step_by(256) {
        let idx: Vec<usize> = (start..(start + 256).min(data.len())).collect();
        let (x, y) = data.batch(&idx);
        let logits = model.forward(&x);
        for (row, &label) in logits.data.chunks(CLASSES).zip(&y) {
            let pred = row
                .iter()
                .enumerate()
                .fold(
                    (0, f64::NEG_INFINITY),
                    |b, (i, &v)| if v > b.1 { (i, v) } else { b },
                )
                .0;
            correct += (pred == label) as usize;
        }
    }
    correct as f64 / data.len() as f64
}
