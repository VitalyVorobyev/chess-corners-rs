//! Board-free textured images, for counting false corners.

/// Shortest and longest feature size of the texture, px. The shortest is
/// close to the detectors' own support, the longest gives slow shading.
const WAVELENGTHS: [f64; 5] = [64.0, 32.0, 16.0, 8.0, 4.0];
/// Contrast of each octave relative to the next longer one.
const PERSISTENCE: f64 = 0.8;
/// Rotation between octaves (cosine, sine): a 3-4-5 triangle, so no octave's
/// interpolation grid lines up with the pixels or with another octave, and
/// no platform-dependent trigonometry enters.
const TURN: (f64, f64) = (0.8, 0.6);

/// `width × height` texture with no chessboard corner in it: five octaves of
/// smoothly interpolated random values with feature sizes from 64 px to 4 px,
/// stretched so that its values fill `[0, 255]`.
///
/// Add [`add_gaussian_noise`](crate::add_gaussian_noise) for pixel noise. The
/// same `seed` gives the same image on every platform.
pub fn textured_image(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut acc = vec![0.0f64; width * height];
    let (mut cos, mut sin) = TURN;
    let mut gain = 1.0;
    for (octave, wavelength) in WAVELENGTHS.into_iter().enumerate() {
        let key = mix(seed ^ mix(octave as u64 + 1));
        for (y, row) in acc.chunks_exact_mut(width.max(1)).enumerate() {
            for (x, v) in row.iter_mut().enumerate() {
                let (x, y) = (x as f64 / wavelength, y as f64 / wavelength);
                *v += gain * value_noise(key, cos * x - sin * y, sin * x + cos * y);
            }
        }
        gain *= PERSISTENCE;
        (cos, sin) = (cos * TURN.0 - sin * TURN.1, sin * TURN.0 + cos * TURN.1);
    }
    let lo = acc.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = acc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scale = if hi > lo { 255.0 / (hi - lo) } else { 0.0 };
    acc.iter()
        .map(|&v| ((v - lo) * scale).round() as u8)
        .collect()
}

/// Random values in `[0, 1)` on the integer grid, interpolated with the
/// `3t² − 2t³` weight.
fn value_noise(key: u64, x: f64, y: f64) -> f64 {
    let (x0, y0) = (x.floor(), y.floor());
    let fade = |t: f64| t * t * (3.0 - 2.0 * t);
    let (wx, wy) = (fade(x - x0), fade(y - y0));
    let (i, j) = (x0 as i64, y0 as i64);
    let at = |i: i64, j: i64| {
        let h = mix(mix(key ^ i as u64) ^ j as u64);
        (h >> 11) as f64 / (1u64 << 53) as f64
    };
    let top = at(i, j) * (1.0 - wx) + at(i + 1, j) * wx;
    let bottom = at(i, j + 1) * (1.0 - wx) + at(i + 1, j + 1) * wx;
    top * (1.0 - wy) + bottom * wy
}

/// SplitMix64 output function: a bijective 64-bit hash.
fn mix(v: u64) -> u64 {
    let z = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_is_deterministic_and_uses_the_full_range() {
        let a = textured_image(160, 120, 3);
        assert_eq!(a.len(), 160 * 120);
        assert_eq!(a, textured_image(160, 120, 3));
        assert_ne!(a, textured_image(160, 120, 4));
        assert_eq!((a.iter().min(), a.iter().max()), (Some(&0), Some(&255)));
    }

    /// The texture varies at every scale the detectors look at: neighbouring
    /// pixels differ little, pixels a few px apart by tens of gray levels.
    #[test]
    fn texture_is_smooth_but_busy() {
        let (w, h) = (256, 256);
        let img = textured_image(w, h, 1);
        let rms_step = |lag: usize| {
            let (mut sum, mut n) = (0.0, 0);
            for row in img.chunks_exact(w) {
                for x in lag..w {
                    sum += (f64::from(row[x]) - f64::from(row[x - lag])).powi(2);
                    n += 1;
                }
            }
            (sum / f64::from(n)).sqrt()
        };
        let (near, far) = (rms_step(1), rms_step(8));
        assert!(
            near < 10.0 && far > 20.0,
            "lag 1: {near:.1}, lag 8: {far:.1}"
        );
    }
}
