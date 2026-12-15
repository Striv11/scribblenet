//! Procedurally generated handwritten-style digits (no download, fully seeded).
//!
//! Each digit is a set of polylines in a unit box. A sample applies a random
//! affine transform (scale, rotation, shear, shift), a random pen width, and
//! pixel noise, then rasterises with anti-aliasing onto a 28x28 canvas.

use crate::rng::Rng;
use crate::tensor::Tensor;

pub const SIDE: usize = 28;
pub const PIXELS: usize = SIDE * SIDE;
pub const CLASSES: usize = 10;

type Stroke = Vec<(f64, f64)>;

fn ellipse(cx: f64, cy: f64, rx: f64, ry: f64, from: f64, to: f64) -> Stroke {
    let steps = 24;
    (0..=steps)
        .map(|i| {
            let a = from + (to - from) * i as f64 / steps as f64;
            (cx + rx * a.cos(), cy + ry * a.sin())
        })
        .collect()
}

fn strokes(digit: usize) -> Vec<Stroke> {
    use std::f64::consts::TAU;
    let line = |p: &[(f64, f64)]| p.to_vec();
    match digit {
        0 => vec![ellipse(0.5, 0.5, 0.3, 0.42, 0.0, TAU)],
        1 => vec![line(&[(0.35, 0.25), (0.5, 0.08), (0.5, 0.92)])],
        2 => vec![line(&[
            (0.2, 0.3),
            (0.35, 0.12),
            (0.65, 0.12),
            (0.8, 0.3),
            (0.2, 0.9),
            (0.82, 0.9),
        ])],
        3 => vec![line(&[
            (0.2, 0.15),
            (0.8, 0.15),
            (0.5, 0.48),
            (0.8, 0.65),
            (0.7, 0.88),
            (0.3, 0.9),
            (0.18, 0.78),
        ])],
        4 => vec![line(&[
            (0.7, 0.92),
            (0.7, 0.08),
            (0.15, 0.65),
            (0.88, 0.65),
        ])],
        5 => vec![line(&[
            (0.8, 0.12),
            (0.25, 0.12),
            (0.22, 0.48),
            (0.6, 0.42),
            (0.8, 0.6),
            (0.75, 0.85),
            (0.5, 0.92),
            (0.2, 0.82),
        ])],
        6 => vec![line(&[
            (0.7, 0.1),
            (0.35, 0.3),
            (0.22, 0.65),
            (0.35, 0.9),
            (0.65, 0.9),
            (0.78, 0.68),
            (0.6, 0.5),
            (0.3, 0.58),
        ])],
        7 => vec![line(&[(0.15, 0.12), (0.85, 0.12), (0.45, 0.92)])],
        8 => vec![
            ellipse(0.5, 0.29, 0.25, 0.2, 0.0, TAU),
            ellipse(0.5, 0.7, 0.3, 0.23, 0.0, TAU),
        ],
        9 => vec![
            ellipse(0.5, 0.32, 0.27, 0.22, 0.0, TAU),
            line(&[(0.77, 0.32), (0.7, 0.6), (0.45, 0.92)]),
        ],
        _ => panic!("digit {digit} out of range"),
    }
}

fn dist_to_segment(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    let t = if len2 == 0.0 {
        0.0
    } else {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
    };
    let (qx, qy) = (a.0 + t * dx, a.1 + t * dy);
    ((p.0 - qx).powi(2) + (p.1 - qy).powi(2)).sqrt()
}

/// Render one randomised sample of `digit` as 784 intensities in [0, 1].
pub fn render(digit: usize, rng: &mut Rng) -> Vec<f64> {
    let size = 17.0 + 5.0 * rng.uniform(); // glyph box in pixels
    let angle = (rng.uniform() - 0.5) * 0.5; // about +-14 degrees
    let shear = (rng.uniform() - 0.5) * 0.4;
    let aspect = 0.85 + 0.3 * rng.uniform();
    let (cx, cy) = (
        13.5 + (rng.uniform() - 0.5) * 4.0,
        13.5 + (rng.uniform() - 0.5) * 4.0,
    );
    let width = 0.9 + 0.9 * rng.uniform();
    let (sin, cos) = angle.sin_cos();
    let wobble = 0.012 * size;

    let polylines: Vec<Vec<(f64, f64)>> = strokes(digit)
        .into_iter()
        .map(|s| {
            s.into_iter()
                .map(|(x, y)| {
                    let (x, y) = (x - 0.5 + shear * (y - 0.5), y - 0.5);
                    let (x, y) = (x * aspect, y);
                    let (x, y) = (x * cos - y * sin, x * sin + y * cos);
                    (
                        cx + x * size + wobble * rng.normal(),
                        cy + y * size + wobble * rng.normal(),
                    )
                })
                .collect()
        })
        .collect();

    let mut img = vec![0.0; PIXELS];
    for py in 0..SIDE {
        for px in 0..SIDE {
            let p = (px as f64 + 0.5, py as f64 + 0.5);
            let d = polylines
                .iter()
                .flat_map(|s| s.windows(2).map(|w| dist_to_segment(p, w[0], w[1])))
                .fold(f64::INFINITY, f64::min);
            let ink = (width + 0.5 - d).clamp(0.0, 1.0);
            let noise = 0.04 * rng.normal();
            img[py * SIDE + px] = (ink + noise).clamp(0.0, 1.0);
        }
    }
    img
}

/// A labelled set of images stored as a `[n, 784]` tensor.
pub struct Dataset {
    pub x: Tensor,
    pub y: Vec<usize>,
}

impl Dataset {
    pub fn len(&self) -> usize {
        self.y.len()
    }

    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }

    /// Copy the rows at `idx` into a new batch.
    pub fn batch(&self, idx: &[usize]) -> (Tensor, Vec<usize>) {
        let mut data = Vec::with_capacity(idx.len() * PIXELS);
        for &i in idx {
            data.extend_from_slice(&self.x.data[i * PIXELS..(i + 1) * PIXELS]);
        }
        (
            Tensor::from_vec(&[idx.len(), PIXELS], data),
            idx.iter().map(|&i| self.y[i]).collect(),
        )
    }
}

/// Generate `per_class` samples of every digit, shuffled, deterministically.
pub fn generate(per_class: usize, seed: u64) -> Dataset {
    let mut rng = Rng::new(seed);
    let mut items: Vec<(usize, Vec<f64>)> = (0..per_class * CLASSES)
        .map(|i| {
            let d = i % CLASSES;
            (d, render(d, &mut rng))
        })
        .collect();
    rng.shuffle(&mut items);
    let mut data = Vec::with_capacity(items.len() * PIXELS);
    let mut y = Vec::with_capacity(items.len());
    for (d, img) in items {
        y.push(d);
        data.extend(img);
    }
    Dataset {
        x: Tensor::from_vec(&[y.len(), PIXELS], data),
        y,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_is_deterministic_and_balanced() {
        let a = generate(5, 42);
        let b = generate(5, 42);
        assert_eq!(a.x.data, b.x.data);
        assert_eq!(a.y, b.y);
        assert_ne!(a.x.data, generate(5, 43).x.data);
        for d in 0..CLASSES {
            assert_eq!(a.y.iter().filter(|&&y| y == d).count(), 5);
        }
    }

    #[test]
    fn images_have_ink_in_range() {
        let ds = generate(3, 1);
        assert!(ds.x.data.iter().all(|v| (0.0..=1.0).contains(v)));
        for row in ds.x.data.chunks(PIXELS) {
            let ink: f64 = row.iter().sum();
            assert!((20.0..300.0).contains(&ink), "ink {ink}");
        }
    }

    #[test]
    fn different_digits_look_different() {
        let mut rng = Rng::new(9);
        let mean = |d: usize, rng: &mut Rng| {
            let mut m = vec![0.0; PIXELS];
            for _ in 0..20 {
                for (a, b) in m.iter_mut().zip(render(d, rng)) {
                    *a += b / 20.0;
                }
            }
            m
        };
        let (one, zero) = (mean(1, &mut rng), mean(0, &mut rng));
        let diff: f64 = one.iter().zip(&zero).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 40.0, "diff {diff}");
    }

    #[test]
    fn batch_selects_rows() {
        let ds = generate(2, 5);
        let (x, y) = ds.batch(&[3, 0]);
        assert_eq!(x.shape, vec![2, PIXELS]);
        assert_eq!(y, vec![ds.y[3], ds.y[0]]);
        assert_eq!(&x.data[..PIXELS], &ds.x.data[3 * PIXELS..4 * PIXELS]);
    }
}
