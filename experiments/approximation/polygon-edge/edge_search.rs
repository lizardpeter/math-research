//! CPU experiment on the positive polygon edge factor. No crates required.
//! Build with rustc --edition 2021 -O edge_search.rs
use std::f64::consts::{PI, TAU};

const LOW: f32 = 0.875;
const WIDTH: f64 = 1.0 - LOW as f64;
const GRID: usize = 65536;
const DELTA: i32 = 4;

// Reference at a supplied binary32 dot product, before the cross product.
fn target(x: f64) -> f64 {
    if x == 1.0 {
        1.0 / TAU
    } else {
        x.acos() / (TAU * ((1.0 - x) * (1.0 + x)).sqrt())
    }
}

fn solve(points: [f64; 5]) -> [f64; 5] {
    let mut m = [[0.0; 6]; 5];
    for (i, t) in points.into_iter().enumerate() {
        m[i] = [
            1.0,
            t,
            t * t,
            t * t * t,
            if i % 2 == 0 { 1.0 } else { -1.0 },
            target(1.0 - WIDTH * t),
        ];
    }
    for i in 0..5 {
        let best = (i..5)
            .max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))
            .unwrap();
        m.swap(i, best);
        let pivot = m[i][i];
        assert!(pivot.abs() > 1e-12);
        for col in i..6 {
            m[i][col] /= pivot;
        }
        for row in 0..5 {
            if row == i {
                continue;
            }
            let s = m[row][i];
            for col in i..6 {
                m[row][col] -= s * m[i][col];
            }
        }
    }
    m.map(|row| row[5])
}

// Discrete Remez exchange. Keep one extremum in each alternating lobe.
// This seeds a finite search. No claim of exact minimax optimality.
fn seed() -> [f32; 4] {
    let mut points = std::array::from_fn(|i| 0.5 - 0.5 * (PI * i as f64 / 4.0).cos());
    for _ in 0..10 {
        let [a, b, c, d, _] = solve(points);
        let mut extrema: Vec<(f64, f64)> = Vec::new();
        for i in 0..=GRID {
            let t = i as f64 / GRID as f64;
            let error = target(1.0 - WIDTH * t) - (a + t * (b + t * (c + t * d)));
            if error == 0.0 {
                continue;
            }
            match extrema.last_mut() {
                Some((pt, old)) if old.signum() == error.signum() => {
                    if error.abs() > old.abs() {
                        *pt = t;
                        *old = error;
                    }
                }
                _ => extrema.push((t, error)),
            }
        }
        assert_eq!(extrema.len(), 5);
        let next = std::array::from_fn(|i| extrema[i].0);
        if points == next {
            break;
        }
        points = next;
    }
    let [a, b, c, d, _] = solve(points);
    [
        a as f32,
        (b / WIDTH) as f32,
        (c / WIDTH.powi(2)) as f32,
        (d / WIDTH.powi(3)) as f32,
    ]
}

#[inline]
fn mul_add(a: f32, b: f32, c: f32, fused: bool) -> f32 {
    if fused {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline]
fn fit([a, b, c, d]: [f32; 4], x: f32, fused: bool) -> f32 {
    let z = 1.0 - x;
    mul_add(mul_add(mul_add(d, z, c, fused), z, b, fused), z, a, fused)
}

// Positive branch of the public LTC polygon-edge approximation. See README.
// A correctly rounded CPU division does not model all GPU reciprocal paths.
#[inline]
fn rational(x: f32, fused: bool) -> f32 {
    let u = mul_add(mul_add(0.0145206, x, 0.4965155, fused), x, 0.8543985, fused);
    let w = mul_add(4.1616724 + x, x, 3.4175940, fused);
    u / w
}

fn search() -> [f32; 4] {
    let initial = seed();
    let inputs: Vec<_> = (0..=2048)
        .map(|i| {
            let x = 1.0 - (WIDTH * i as f64 / 2048.0) as f32;
            (x, target(x as f64))
        })
        .collect();
    let mut best = (f64::INFINITY, f64::INFINITY, initial);
    let base = 2 * DELTA + 1;
    let count = base.pow(4);
    for mut k in 0..count {
        let poly = initial.map(|v| {
            let offset = k % base - DELTA;
            k /= base;
            f32::from_bits((v.to_bits() as i32 + offset) as u32)
        });
        let mut peak = 0.0f64;
        let mut sse = 0.0f64;
        for &(x, t) in &inputs {
            for fused in [false, true] {
                let error = (fit(poly, x, fused) as f64 - t).abs();
                peak = peak.max(error);
                sse += error * error;
            }
        }
        if (peak, sse) < (best.0, best.1) {
            best = (peak, sse, poly);
        }
    }
    println!(
        "Range [{LOW}, 1], {count} coefficient sets on {} nodes",
        inputs.len()
    );
    println!("Remez seed {initial:?}");
    println!(
        "Selected cubic in 1 - x, ascending coefficients {:?}",
        best.2
    );
    println!(
        "Selected coefficient bits {:08x?}",
        best.2.map(f32::to_bits)
    );
    best.2
}

fn main() {
    let selected = search();
    let p: [f32; 4] = [0.15915494, 0.053053882, 0.021132188, 0.010194059];
    if p != selected {
        println!(
            "Search winner differs on this platform. Checking the shipped Slang coefficients."
        );
    }
    let mut maxima = [(0.0, 0.0); 4];
    let mut max_diff = 0.0f64;
    let mut mixed_peak = 0.0f64;
    for bits in LOW.to_bits()..=1.0_f32.to_bits() {
        let x = f32::from_bits(bits);
        let t = target(x as f64);
        let vals = [
            rational(x, false),
            rational(x, true),
            fit(p, x, false),
            fit(p, x, true),
        ];
        for (i, val) in vals.iter().enumerate() {
            let e = (*val as f64 - t).abs();
            assert!(e.is_finite());
            if e > maxima[i].0 {
                maxima[i] = (e, x);
            }
        }
        for i in 0..2 {
            max_diff = max_diff.max((vals[i] as f64 - vals[i + 2] as f64).abs());
        }
        let z = 1.0 - x;
        for mask in 1..7 {
            let q = mul_add(p[3], z, p[2], mask & 1 != 0);
            let q = mul_add(q, z, p[1], mask & 2 != 0);
            let value = mul_add(q, z, p[0], mask & 4 != 0);
            mixed_peak = mixed_peak.max((value as f64 - t).abs());
        }
    }
    println!(
        "Checked {} binary32 inputs against a binary64 reference",
        1.0_f32.to_bits() - LOW.to_bits() + 1
    );
    for (name, (err, x)) in [
        "Rational, separate",
        "Rational, fused",
        "Cubic, separate",
        "Cubic, fused",
    ]
    .into_iter()
    .zip(maxima)
    {
        println!("{name:<24} max abs {err:.10e} at x = {x:.9}");
    }
    println!("Largest paired rational vs cubic difference {max_diff:.10e}");
    println!("Cubic, six mixed contraction patterns, max abs {mixed_peak:.10e}");
    assert!(mixed_peak < 3e-8);
    assert!(maxima[2].0 < 3e-8 && maxima[3].0 < 3e-8);
}
