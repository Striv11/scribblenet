//! Layers with hand-derived forward and backward passes.
//!
//! Activations are batch-first 2-D tensors `[batch, features]`.

use crate::rng::Rng;
use crate::tensor::Tensor;

/// A trainable parameter block and its gradient.
pub struct Param<'a> {
    pub value: &'a mut [f64],
    pub grad: &'a [f64],
}

pub trait Layer {
    /// Forward pass; caches whatever `backward` needs.
    fn forward(&mut self, x: &Tensor) -> Tensor;
    /// Given dL/d(output), stores parameter gradients and returns dL/d(input).
    fn backward(&mut self, grad_out: &Tensor) -> Tensor;
    fn params(&mut self) -> Vec<Param<'_>> {
        Vec::new()
    }
}

/// Fully connected layer: `y = x W + b`.
pub struct Dense {
    pub w: Tensor,
    pub b: Tensor,
    gw: Tensor,
    gb: Tensor,
    input: Option<Tensor>,
}

impl Dense {
    /// He-normal initialisation, suited to ReLU networks.
    pub fn new(inputs: usize, outputs: usize, rng: &mut Rng) -> Self {
        let scale = (2.0 / inputs as f64).sqrt();
        let data = (0..inputs * outputs)
            .map(|_| rng.normal() * scale)
            .collect();
        Dense {
            w: Tensor::from_vec(&[inputs, outputs], data),
            b: Tensor::zeros(&[1, outputs]),
            gw: Tensor::zeros(&[inputs, outputs]),
            gb: Tensor::zeros(&[1, outputs]),
            input: None,
        }
    }
}

impl Layer for Dense {
    fn forward(&mut self, x: &Tensor) -> Tensor {
        let mut y = x.matmul(&self.w);
        let n = self.b.cols();
        for row in y.data.chunks_mut(n) {
            for (v, b) in row.iter_mut().zip(&self.b.data) {
                *v += b;
            }
        }
        self.input = Some(x.clone());
        y
    }

    fn backward(&mut self, grad_out: &Tensor) -> Tensor {
        let x = self.input.as_ref().expect("backward before forward");
        self.gw = x.transpose().matmul(grad_out);
        let n = grad_out.cols();
        let mut gb = vec![0.0; n];
        for row in grad_out.data.chunks(n) {
            for (g, v) in gb.iter_mut().zip(row) {
                *g += v;
            }
        }
        self.gb = Tensor::from_vec(&[1, n], gb);
        grad_out.matmul(&self.w.transpose())
    }

    fn params(&mut self) -> Vec<Param<'_>> {
        vec![
            Param {
                value: &mut self.w.data,
                grad: &self.gw.data,
            },
            Param {
                value: &mut self.b.data,
                grad: &self.gb.data,
            },
        ]
    }
}

/// Rectified linear unit.
#[derive(Default)]
pub struct Relu {
    mask: Vec<bool>,
}

impl Layer for Relu {
    fn forward(&mut self, x: &Tensor) -> Tensor {
        self.mask = x.data.iter().map(|&v| v > 0.0).collect();
        Tensor::from_vec(&x.shape, x.data.iter().map(|&v| v.max(0.0)).collect())
    }

    fn backward(&mut self, grad_out: &Tensor) -> Tensor {
        let data = grad_out
            .data
            .iter()
            .zip(&self.mask)
            .map(|(&g, &m)| if m { g } else { 0.0 })
            .collect();
        Tensor::from_vec(&grad_out.shape, data)
    }
}

/// A stack of layers applied in order.
#[derive(Default)]
pub struct Sequential {
    pub layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn then(mut self, layer: impl Layer + 'static) -> Self {
        self.layers.push(Box::new(layer));
        self
    }
}

impl Layer for Sequential {
    fn forward(&mut self, x: &Tensor) -> Tensor {
        self.layers
            .iter_mut()
            .fold(x.clone(), |acc, l| l.forward(&acc))
    }

    fn backward(&mut self, grad_out: &Tensor) -> Tensor {
        self.layers
            .iter_mut()
            .rev()
            .fold(grad_out.clone(), |acc, l| l.backward(&acc))
    }

    fn params(&mut self) -> Vec<Param<'_>> {
        self.layers.iter_mut().flat_map(|l| l.params()).collect()
    }
}
