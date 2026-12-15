# scribblenet

> A neural network written from scratch in Rust → WebAssembly that trains live in your browser on the digits *you* draw.

![CI](https://github.com/Striv11/scribblenet/actions/workflows/ci.yml/badge.svg)

**Live demo:** https://striv11.github.io/scribblenet/ (landing page now; interactive trainer planned, see [PLAN.md](PLAN.md))

## Problem
Neural networks are usually a black box behind a framework. People learning ML (and curious non-developers) rarely get to *see* a network learn: which pixels matter, what each layer responds to, and how a few corrections change its mind. Pretrained digit demos also fail on your own handwriting, which hides why.

## Motivation
Build the whole stack with no ML dependencies: tensors, layers, hand-derived backpropagation verified against finite differences, optimizers, and a CNN, then compile it to WASM so it trains on-device. Ideas explored: gradient checking as a test oracle, deterministic seeded training, im2col convolutions, WASM memory layout for zero-copy canvas↔tensor transfer, and live visualisation of layer activations. Nothing leaves the device.

## Architecture
```
 canvas (draw) ──pixels──▶ preprocess (28x28, centre, normalise)
                                │
 web UI (TypeScript) ◀──WASM──▶ scribblenet core (Rust)
   • drawing pad                  Tensor ─ Layer trait ─ Dense/ReLU/Conv2d/Pool
   • training controls            softmax-cross-entropy ─ SGD(momentum)
   • activation + loss plots      Sequential model, seeded RNG
   digits (procedural, seeded) ─ train (epoch, accuracy)
```
Key invariants: every layer's backward pass equals the numerical gradient (tests); training is deterministic for a given seed; all state stays in the page.

## Setup
Prerequisites: a stable Rust toolchain (with `rustfmt`, `clippy`).
```
bash check.sh        # fmt check, clippy -D warnings, tests
cargo test --release # core engine tests
```
Open `web/index.html` for the current landing page. Later days add `wasm32-unknown-unknown` builds and the web app.

## Demo
**Planned.** Draw digits, label them, hit *train*, and watch the loss curve and per-layer activations update live; the network starts knowing nothing and ends recognising your handwriting. Runnable proof today: `cargo test --test training` (an MLP learns XOR) and `cargo test --release --test digits` (CNN trains to >99% on held-out generated digits in ~4 s), and `cargo test --test conv` (CNN gradients match finite differences; Adam trains a CNN; weights round-trip byte-exact).

## Design decisions & trade-offs
- `f64` tensors in the core: simpler gradient checks; WASM speed is ample for 28×28 digits. May switch to `f32` if the benchmark demands it.
- Explicit per-layer backprop instead of a general autograd tape: smaller, faster and easy to verify, at the cost of flexibility.
- No ML crates, no network calls; weights are trained or stored locally.

## Roadmap
- [x] Tensor, Dense, ReLU, softmax-CE, SGD, gradient checks (day 1)
- [x] Conv2d (im2col), max-pool, Adam, byte-exact model save/load (day 2)
- [x] Small CNN on a procedurally generated digit set (day 3)
- [ ] WASM bindings and drawing UI
- [ ] Live activation visualisation, learn-from-your-drawings
- [ ] Playwright e2e, performance budgets, polish

## License
MIT. See [LICENSE](LICENSE).
