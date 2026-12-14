//! Softmax + cross-entropy, fused for numerical stability.

use crate::tensor::Tensor;

/// Row-wise softmax probabilities.
pub fn softmax(logits: &Tensor) -> Tensor {
    let n = logits.cols();
    let mut out = logits.clone();
    for row in out.data.chunks_mut(n) {
        let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
    out
}

/// Mean cross-entropy loss and its gradient w.r.t. the logits.
pub fn softmax_cross_entropy(logits: &Tensor, labels: &[usize]) -> (f64, Tensor) {
    let (batch, classes) = (logits.rows(), logits.cols());
    assert_eq!(batch, labels.len(), "one label per row");
    let mut probs = softmax(logits);
    let mut loss = 0.0;
    for (i, &y) in labels.iter().enumerate() {
        assert!(y < classes, "label {y} out of range");
        loss -= probs.data[i * classes + y].max(1e-300).ln();
        probs.data[i * classes + y] -= 1.0;
    }
    for g in probs.data.iter_mut() {
        *g /= batch as f64;
    }
    (loss / batch as f64, probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_rows_sum_to_one_and_survive_large_logits() {
        let t = Tensor::from_vec(&[2, 3], vec![1000., 1001., 1002., -5., 0., 5.]);
        let p = softmax(&t);
        for row in p.data.chunks(3) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(row.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn uniform_logits_give_ln_k() {
        let t = Tensor::zeros(&[1, 4]);
        let (loss, _) = softmax_cross_entropy(&t, &[2]);
        assert!((loss - 4f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let logits = Tensor::from_vec(&[2, 3], vec![0.2, -1.0, 0.7, 1.5, 0.1, -0.3]);
        let labels = [2, 0];
        let (_, grad) = softmax_cross_entropy(&logits, &labels);
        let eps = 1e-6;
        for i in 0..logits.len() {
            let mut hi = logits.clone();
            let mut lo = logits.clone();
            hi.data[i] += eps;
            lo.data[i] -= eps;
            let num = (softmax_cross_entropy(&hi, &labels).0
                - softmax_cross_entropy(&lo, &labels).0)
                / (2.0 * eps);
            assert!((num - grad.data[i]).abs() < 1e-7, "idx {i}");
        }
    }
}
