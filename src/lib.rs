//! scribblenet: a from-scratch neural-network engine (tensors, layers,
//! hand-derived backprop, optimizers) with no ML dependencies.

pub mod layers;
pub mod loss;
pub mod optim;
pub mod rng;
pub mod tensor;

pub use layers::{Dense, Layer, Relu, Sequential};
pub use loss::softmax_cross_entropy;
pub use optim::Sgd;
pub use rng::Rng;
pub use tensor::Tensor;
