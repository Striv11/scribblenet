//! scribblenet: a from-scratch neural-network engine (tensors, layers,
//! hand-derived backprop, optimizers) with no ML dependencies.

pub mod digits;
pub mod layers;
pub mod loss;
pub mod optim;
pub mod rng;
pub mod serialize;
pub mod tensor;
pub mod train;

pub use layers::{Conv2d, Dense, Layer, MaxPool2d, Relu, Sequential};
pub use loss::softmax_cross_entropy;
pub use optim::{Adam, Sgd};
pub use rng::Rng;
pub use tensor::Tensor;
