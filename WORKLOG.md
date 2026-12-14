# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-12-14 (day 1)
- Picked "Neural nets from scratch, live in the browser" from the Cognition & AI backlog section; Rust → WASM so it differs from the recent TypeScript projects.
- Built the core: `Tensor` (matmul/transpose), `Layer` trait with `Dense`, `Relu`, `Sequential`, fused softmax-cross-entropy, SGD with momentum, seeded xorshift RNG.
- Tests: full-network finite-difference gradient check over every parameter, XOR learning, loss/softmax/RNG unit tests. `bash check.sh` passes (fmt, clippy -D warnings, tests).
- Added CI, a GitHub Pages workflow and a static landing placeholder.
- Learned: clippy's `should_implement_trait` flagged a builder method named `add`; renamed to `then`.
- Next: Conv2d via im2col, MaxPool2d, Adam, with gradient-check tests.
