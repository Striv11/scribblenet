# Plan

Seven-day arc. Every milestone has acceptance criteria that can be checked by a test or a command.

| Day | Milestone | Acceptance criteria | Status |
|-----|-----------|---------------------|--------|
| 1 | Engine core | `Tensor` matmul/transpose, `Dense`, `ReLU`, `Sequential`, softmax-CE, SGD+momentum, seeded RNG; every parameter gradient matches finite differences (<1e-6); MLP solves XOR (loss < 0.01); `bash check.sh` passes; landing page + Pages workflow exist | [x] |
| 2 | Convolutions | `Conv2d` (im2col) and `MaxPool2d` with gradient-check tests; Adam optimizer; model save/load round-trips byte-exact | [x] |
| 3 | Digits data + CNN | Bundled procedurally generated digit set (seeded, no download) of ≥2000 samples; small CNN reaches ≥90% held-out accuracy in a `cargo test --release` run under 60 s | [x] |
| 4 | WASM bindings | `wasm32` build exposes create/train_step/predict/activations via C ABI with shared memory; Node test loads the .wasm and predicts identically to native for a fixed seed; pages workflow builds the wasm | [ ] |
| 5 | Drawing UI | Responsive canvas pad, preprocessing (crop, centre, 28×28), live prediction bar chart, empty state, light/dark, keyboard shortcuts (C clear, 0-9 label, Enter add) | [ ] |
| 6 | Live training + visualisation | Train in a Web Worker; loss/accuracy plot; per-layer activation heatmaps; learn from user-labelled drawings and show accuracy improving; loading and error states | [ ] |
| 7 | Quality & launch | Playwright e2e for draw→predict→correct→train; benchmark with budgets (train step, inference latency) enforced in CI; README screenshots; Pages live | [ ] |

## Stretch
- WebGPU matmul path; export/import trained model file; confusion matrix view.
