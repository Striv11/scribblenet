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

/// 2-D convolution (valid padding, stride 1) implemented with im2col.
///
/// Each sample is a flattened `[in_c, h, w]` row; the output row is a flattened
/// `[out_c, h - k + 1, w - k + 1]`.
pub struct Conv2d {
    pub w: Tensor, // [in_c * k * k, out_c]
    pub b: Tensor, // [1, out_c]
    gw: Tensor,
    gb: Tensor,
    in_c: usize,
    h: usize,
    wd: usize,
    k: usize,
    out_c: usize,
    cols: Vec<Tensor>, // cached im2col matrix per sample
}

impl Conv2d {
    pub fn new(in_c: usize, h: usize, w: usize, out_c: usize, k: usize, rng: &mut Rng) -> Self {
        assert!(k >= 1 && k <= h && k <= w, "kernel larger than input");
        let fan_in = in_c * k * k;
        let scale = (2.0 / fan_in as f64).sqrt();
        let data = (0..fan_in * out_c).map(|_| rng.normal() * scale).collect();
        Conv2d {
            w: Tensor::from_vec(&[fan_in, out_c], data),
            b: Tensor::zeros(&[1, out_c]),
            gw: Tensor::zeros(&[fan_in, out_c]),
            gb: Tensor::zeros(&[1, out_c]),
            in_c,
            h,
            wd: w,
            k,
            out_c,
            cols: Vec::new(),
        }
    }

    pub fn out_h(&self) -> usize {
        self.h - self.k + 1
    }

    pub fn out_w(&self) -> usize {
        self.wd - self.k + 1
    }

    /// Number of features in one output sample.
    pub fn out_features(&self) -> usize {
        self.out_c * self.out_h() * self.out_w()
    }

    fn im2col(&self, sample: &[f64]) -> Tensor {
        let (oh, ow, k) = (self.out_h(), self.out_w(), self.k);
        let width = self.in_c * k * k;
        let mut col = Tensor::zeros(&[oh * ow, width]);
        for oy in 0..oh {
            for ox in 0..ow {
                let row = &mut col.data[(oy * ow + ox) * width..][..width];
                let mut i = 0;
                for c in 0..self.in_c {
                    for ky in 0..k {
                        let src = (c * self.h + oy + ky) * self.wd + ox;
                        row[i..i + k].copy_from_slice(&sample[src..src + k]);
                        i += k;
                    }
                }
            }
        }
        col
    }
}

impl Layer for Conv2d {
    fn forward(&mut self, x: &Tensor) -> Tensor {
        let in_features = self.in_c * self.h * self.wd;
        assert_eq!(x.cols(), in_features, "Conv2d input feature mismatch");
        let (n, spatial) = (x.rows(), self.out_h() * self.out_w());
        let mut out = Tensor::zeros(&[n, self.out_c * spatial]);
        self.cols.clear();
        for s in 0..n {
            let col = self.im2col(&x.data[s * in_features..(s + 1) * in_features]);
            let y = col.matmul(&self.w); // [spatial, out_c]
            let dst = &mut out.data[s * self.out_c * spatial..(s + 1) * self.out_c * spatial];
            for p in 0..spatial {
                for o in 0..self.out_c {
                    dst[o * spatial + p] = y.data[p * self.out_c + o] + self.b.data[o];
                }
            }
            self.cols.push(col);
        }
        out
    }

    fn backward(&mut self, grad_out: &Tensor) -> Tensor {
        assert_eq!(self.cols.len(), grad_out.rows(), "backward before forward");
        let (oh, ow, k) = (self.out_h(), self.out_w(), self.k);
        let spatial = oh * ow;
        let in_features = self.in_c * self.h * self.wd;
        let width = self.in_c * k * k;
        let mut gw = Tensor::zeros(&[width, self.out_c]);
        let mut gb = vec![0.0; self.out_c];
        let mut gx = Tensor::zeros(&[grad_out.rows(), in_features]);
        for (s, col) in self.cols.iter().enumerate() {
            let g = &grad_out.data[s * self.out_c * spatial..(s + 1) * self.out_c * spatial];
            let mut gt = Tensor::zeros(&[spatial, self.out_c]);
            for o in 0..self.out_c {
                for p in 0..spatial {
                    let v = g[o * spatial + p];
                    gt.data[p * self.out_c + o] = v;
                    gb[o] += v;
                }
            }
            for (a, b) in gw.data.iter_mut().zip(&col.transpose().matmul(&gt).data) {
                *a += b;
            }
            // col2im: scatter-add the column gradients back to input positions.
            let dcol = gt.matmul(&self.w.transpose());
            let dst = &mut gx.data[s * in_features..(s + 1) * in_features];
            for oy in 0..oh {
                for ox in 0..ow {
                    let row = &dcol.data[(oy * ow + ox) * width..][..width];
                    let mut i = 0;
                    for c in 0..self.in_c {
                        for ky in 0..k {
                            let base = (c * self.h + oy + ky) * self.wd + ox;
                            for kx in 0..k {
                                dst[base + kx] += row[i + kx];
                            }
                            i += k;
                        }
                    }
                }
            }
        }
        self.gw = gw;
        self.gb = Tensor::from_vec(&[1, self.out_c], gb);
        gx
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

/// Non-overlapping max pooling over `[c, h, w]` samples (`h`, `w` divisible by `size`).
pub struct MaxPool2d {
    c: usize,
    h: usize,
    w: usize,
    size: usize,
    argmax: Vec<usize>, // flat input index of each output element, across the batch
    in_features: usize,
}

impl MaxPool2d {
    pub fn new(c: usize, h: usize, w: usize, size: usize) -> Self {
        assert!(
            size >= 1 && h.is_multiple_of(size) && w.is_multiple_of(size),
            "size must divide h and w"
        );
        MaxPool2d {
            c,
            h,
            w,
            size,
            argmax: Vec::new(),
            in_features: c * h * w,
        }
    }
}

impl Layer for MaxPool2d {
    fn forward(&mut self, x: &Tensor) -> Tensor {
        assert_eq!(
            x.cols(),
            self.in_features,
            "MaxPool2d input feature mismatch"
        );
        let (oh, ow, s) = (self.h / self.size, self.w / self.size, self.size);
        let mut out = Vec::with_capacity(x.rows() * self.c * oh * ow);
        self.argmax.clear();
        for n in 0..x.rows() {
            for c in 0..self.c {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut best = usize::MAX;
                        for dy in 0..s {
                            for dx in 0..s {
                                let idx = n * self.in_features
                                    + (c * self.h + oy * s + dy) * self.w
                                    + ox * s
                                    + dx;
                                if best == usize::MAX || x.data[idx] > x.data[best] {
                                    best = idx;
                                }
                            }
                        }
                        out.push(x.data[best]);
                        self.argmax.push(best);
                    }
                }
            }
        }
        let rows = x.rows();
        let cols = out.len() / rows.max(1);
        Tensor::from_vec(&[rows, cols], out)
    }

    fn backward(&mut self, grad_out: &Tensor) -> Tensor {
        assert_eq!(self.argmax.len(), grad_out.len(), "backward before forward");
        let rows = grad_out.rows();
        let mut gx = Tensor::zeros(&[rows, self.in_features]);
        for (&idx, &g) in self.argmax.iter().zip(&grad_out.data) {
            gx.data[idx] += g;
        }
        gx
    }
}
