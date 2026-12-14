//! Stochastic gradient descent with optional momentum.

use crate::layers::Layer;

pub struct Sgd {
    pub lr: f64,
    pub momentum: f64,
    velocity: Vec<Vec<f64>>,
}

impl Sgd {
    pub fn new(lr: f64, momentum: f64) -> Self {
        Sgd {
            lr,
            momentum,
            velocity: Vec::new(),
        }
    }

    /// Apply one update using the gradients stored by the last backward pass.
    pub fn step(&mut self, model: &mut dyn Layer) {
        let params = model.params();
        if self.velocity.len() != params.len() {
            self.velocity = params.iter().map(|p| vec![0.0; p.value.len()]).collect();
        }
        for (p, v) in params.into_iter().zip(self.velocity.iter_mut()) {
            for ((w, g), vel) in p.value.iter_mut().zip(p.grad).zip(v.iter_mut()) {
                *vel = self.momentum * *vel - self.lr * g;
                *w += *vel;
            }
        }
    }
}
