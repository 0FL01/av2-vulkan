//! Finds the first pictures of scenes, which are better key frames than those at fixed distances.
use av2_dsp::plane::Plane;

/// How many samples in both directions one value stands for
const SCALE: usize = 16;
/// The blocks that are compared, and how far they can have moved, in values
const BLOCK: usize = 8;
const RANGE: isize = 3;

/// A cut needs differences of this share of those of each block from its mean.
const LEAST_SHARE: f32 = 1.1;
/// And it needs this mean difference for samples of 8 bits.
const LEAST_DIFFERENCE: f32 = 3.0;

/// A very small version of a picture
pub struct Small {
    width: usize,
    height: usize,
    values: Vec<f32>,
}

impl Small {
    pub fn new(plane: &Plane, bit_depth: u32) -> Self {
        let (width, height) = (plane.width / SCALE, plane.height / SCALE);
        let mut sums = vec![0u32; width * height];
        for y in 0..height * SCALE {
            let row = plane.row(y).chunks_exact(SCALE);
            for (sum, part) in sums[y / SCALE * width..][..width].iter_mut().zip(row) {
                *sum += part.iter().map(|&v| u32::from(v)).sum::<u32>();
            }
        }
        let scale = 1.0 / ((SCALE * SCALE) << (bit_depth - 8)) as f32;
        Self { width, height, values: sums.into_iter().map(|sum| sum as f32 * scale).collect() }
    }

    /// Whether another scene begins with `next`: its blocks are about as far from all near blocks of
    /// this picture as from a single color.
    pub fn is_before_cut(&self, next: &Self) -> bool {
        let (moved, flat) = self.differences(next);
        let count = (next.width * next.height) as f32;
        moved > LEAST_SHARE * flat && moved > LEAST_DIFFERENCE * count
    }

    /// The differences of the blocks of `next` from the best ones here, and from their means
    fn differences(&self, next: &Self) -> (f32, f32) {
        let (mut all_moved, mut all_flat) = (0.0, 0.0);
        for top in (0..next.height).step_by(BLOCK) {
            for left in (0..next.width).step_by(BLOCK) {
                let (w, h) = (BLOCK.min(next.width - left), BLOCK.min(next.height - top));
                let row = |y: usize| &next.values[(top + y) * next.width + left..][..w];
                let mean = (0..h).flat_map(row).sum::<f32>() / (w * h) as f32;
                all_flat += (0..h).flat_map(row).map(|v| (v - mean).abs()).sum::<f32>();
                let mut least = f32::INFINITY;
                for (dy, dx) in (-RANGE..=RANGE).flat_map(|y| (-RANGE..=RANGE).map(move |x| (y, x)))
                {
                    let (Some(y), Some(x)) =
                        (top.checked_add_signed(dy), left.checked_add_signed(dx))
                    else {
                        continue;
                    };
                    if y + h > self.height || x + w > self.width {
                        continue;
                    }
                    let difference = |i: usize| -> f32 {
                        let other = &self.values[(y + i) * self.width + x..][..w];
                        row(i).iter().zip(other).map(|(a, b)| (a - b).abs()).sum()
                    };
                    least = least.min((0..h).map(difference).sum());
                }
                all_moved += least;
            }
        }
        (all_moved, all_flat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(scene: usize, moved: usize) -> Small {
        let mut plane = Plane::new(640, 384);
        for y in 0..384 {
            for (x, out) in plane.block_mut(0, y)[..640].iter_mut().enumerate() {
                let cell = ((x + moved) / 50 + 100 * (y / 40)) as u32;
                let value = cell.wrapping_mul(2_654_435_761) >> 25;
                *out = value as u16 + 100 * scene as u16;
            }
        }
        Small::new(&plane, 8)
    }

    #[test]
    fn only_new_scenes_are_cuts() {
        assert!(picture(0, 0).is_before_cut(&picture(1, 0)));
        assert!(!picture(0, 0).is_before_cut(&picture(0, 0)));
        assert!(!picture(0, 0).is_before_cut(&picture(0, 16)));
        let black = || Small::new(&Plane::new(640, 384), 8);
        assert!(!black().is_before_cut(&black()));
    }
}
