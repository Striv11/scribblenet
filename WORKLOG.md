# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-12-14 (day 1)
- Picked "Neural nets from scratch, live in the browser" from the Cognition & AI backlog section; Rust → WASM so it differs from the recent TypeScript projects.
- Built the core: `Tensor` (matmul/transpose), `Layer` trait with `Dense`, `Relu`, `Sequential`, fused softmax-cross-entropy, SGD with momentum, seeded xorshift RNG.
- Tests: full-network finite-difference gradient check over every parameter, XOR learning, loss/softmax/RNG unit tests. `bash check.sh` passes (fmt, clippy -D warnings, tests).
- Added CI, a GitHub Pages workflow and a static landing placeholder.
- Learned: clippy's `should_implement_trait` flagged a builder method named `add`; renamed to `then`.
- Next: Conv2d via im2col, MaxPool2d, Adam, with gradient-check tests.

## 2026-12-15 (day 2)
- Added `Conv2d` (valid, stride 1, im2col forward; col2im scatter in backward) and `MaxPool2d` (argmax routing), both operating on flattened `[c,h,w]` rows so they compose in `Sequential` unchanged.
- Added `Adam` with bias correction and `serialize::{save,load}`: versioned little-endian format, bit-exact f64s, validated before mutating the model.
- Tests (`tests/conv.rs`): full CNN parameter gradient check, conv input-gradient check, hand-computed conv and pool results, Adam trains a toy CNN, first Adam step is lr-sized, save/load byte-exact and rejects malformed/mismatched data.
- Learned: newer clippy rejects `% n == 0` and `chunks_exact(const)`; use `is_multiple_of` / `as_chunks`.
- Next (day 3): seeded procedural digit generator (>=2000 samples) and a CNN reaching >=90% held-out accuracy within 60 s in release.

## 2026-12-16 (day 3)
- Added `digits`: seeded procedural digit generator (polyline glyphs + random affine, pen width, wobble, noise, anti-aliased 28x28). Deterministic and class-balanced; no downloads.
- Added `train`: `digit_cnn` (conv5x4 -> relu -> pool -> dense32 -> relu -> dense10), `train_epoch` (shuffled mini-batch Adam), `accuracy`.
- Tests (`tests/digits.rs`): 2000-sample train set, independent 600-sample test seed; untrained net near chance, trained net >=90% (observed 99.5%) in ~4 s; training bitwise deterministic. Unit tests for generator.
- Set `[profile.test] opt-level = 3` so the CNN test is fast under plain `check.sh`.
- Learned: the generated set is easy (clean glyphs); real handwriting will be harder, so day 6's learn-from-your-drawings matters. Could raise distortion later.
- Next (day 4): wasm32 C-ABI bindings with shared memory and a Node parity test.
