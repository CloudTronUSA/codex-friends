//! Base-colour textures with a mip chain.
//!
//! Characters are drawn far smaller than their textures (a 1024-pixel face
//! texture lands on a few dozen screen pixels), so sampling the full-size image
//! would alias badly. Each texture carries box-filtered mip levels and is
//! sampled trilinearly at a level chosen per triangle.

use anyhow::Result;
use anyhow::bail;

use crate::math::Vec2;
use crate::math::srgb_to_linear;

#[derive(Clone, Debug)]
struct Level {
    width: usize,
    height: usize,
    texels: Vec<[f32; 3]>,
}

#[derive(Clone, Debug)]
pub struct Texture {
    levels: Vec<Level>,
}

impl Texture {
    /// Build a texture from tightly packed 8-bit sRGB rows. Texels are stored in
    /// linear light so that filtering and shading blend correctly.
    pub fn from_rgb8(width: usize, height: usize, rgb: &[u8]) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("texture dimensions must be non-zero");
        }
        if rgb.len() != width * height * 3 {
            bail!(
                "texture has {} bytes, expected {} for {width}x{height} RGB",
                rgb.len(),
                width * height * 3
            );
        }
        let mut decode = [0.0f32; 256];
        for (value, slot) in decode.iter_mut().enumerate() {
            *slot = srgb_to_linear(value as f32 / 255.0);
        }
        let texels = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                [
                    decode[usize::from(p[0])],
                    decode[usize::from(p[1])],
                    decode[usize::from(p[2])],
                ]
            })
            .collect();
        let mut levels = vec![Level {
            width,
            height,
            texels,
        }];
        while let Some(next) = levels.last().and_then(downsample) {
            levels.push(next);
        }
        Ok(Self { levels })
    }

    /// A single-colour texture (linear light), used for materials without an image.
    pub fn solid(color: [f32; 3]) -> Self {
        Self {
            levels: vec![Level {
                width: 1,
                height: 1,
                texels: vec![color],
            }],
        }
    }

    pub fn width(&self) -> usize {
        self.levels[0].width
    }

    pub fn height(&self) -> usize {
        self.levels[0].height
    }

    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Raw texel of a mip level, clamped to the level's bounds.
    #[cfg(test)]
    pub(crate) fn texel(&self, level: usize, x: usize, y: usize) -> [f32; 3] {
        let level = &self.levels[level.min(self.levels.len() - 1)];
        level.texels[y.min(level.height - 1) * level.width + x.min(level.width - 1)]
    }

    /// Iterate the texels of one mip level (clamped to the smallest level).
    pub fn level_texels(&self, level: usize) -> &[[f32; 3]] {
        &self.levels[level.min(self.levels.len() - 1)].texels
    }

    /// Trilinear sample with repeat wrapping. `lod` 0 is the full-size image.
    pub fn sample(&self, uv: Vec2, lod: f32) -> [f32; 3] {
        let max_level = (self.levels.len() - 1) as f32;
        let lod = lod.clamp(0.0, max_level);
        let lower = lod.floor() as usize;
        let fraction = lod - lower as f32;
        let a = bilinear(&self.levels[lower], uv);
        if fraction <= 0.0 || lower + 1 >= self.levels.len() {
            return a;
        }
        let b = bilinear(&self.levels[lower + 1], uv);
        [
            a[0] + (b[0] - a[0]) * fraction,
            a[1] + (b[1] - a[1]) * fraction,
            a[2] + (b[2] - a[2]) * fraction,
        ]
    }
}

fn downsample(level: &Level) -> Option<Level> {
    if level.width == 1 && level.height == 1 {
        return None;
    }
    let width = (level.width / 2).max(1);
    let height = (level.height / 2).max(1);
    let mut texels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let x0 = (x * 2).min(level.width - 1);
            let x1 = (x * 2 + 1).min(level.width - 1);
            let y0 = (y * 2).min(level.height - 1);
            let y1 = (y * 2 + 1).min(level.height - 1);
            let mut sum = [0.0f32; 3];
            for (sx, sy) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
                let texel = level.texels[sy * level.width + sx];
                sum[0] += texel[0];
                sum[1] += texel[1];
                sum[2] += texel[2];
            }
            texels.push([sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25]);
        }
    }
    Some(Level {
        width,
        height,
        texels,
    })
}

fn bilinear(level: &Level, uv: Vec2) -> [f32; 3] {
    let x = uv.x * level.width as f32 - 0.5;
    let y = uv.y * level.height as f32 - 0.5;
    let x_floor = x.floor();
    let y_floor = y.floor();
    let fx = x - x_floor;
    let fy = y - y_floor;
    let x0 = wrap(x_floor as i64, level.width);
    let x1 = wrap(x_floor as i64 + 1, level.width);
    let y0 = wrap(y_floor as i64, level.height);
    let y1 = wrap(y_floor as i64 + 1, level.height);
    let t00 = level.texels[y0 * level.width + x0];
    let t10 = level.texels[y0 * level.width + x1];
    let t01 = level.texels[y1 * level.width + x0];
    let t11 = level.texels[y1 * level.width + x1];
    let mut out = [0.0f32; 3];
    for channel in 0..3 {
        let top = t00[channel] + (t10[channel] - t00[channel]) * fx;
        let bottom = t01[channel] + (t11[channel] - t01[channel]) * fx;
        out[channel] = top + (bottom - top) * fy;
    }
    out
}

fn wrap(value: i64, size: usize) -> usize {
    value.rem_euclid(size as i64) as usize
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    fn checker() -> Texture {
        // 2x2: black, white / white, black.
        Texture::from_rgb8(2, 2, &[0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0]).unwrap()
    }

    #[test]
    fn builds_mip_chain_down_to_one_texel() {
        let texture = Texture::from_rgb8(4, 2, &[128; 24]).unwrap();

        assert_eq!(texture.level_count(), 3);
        assert_eq!(texture.level_texels(1).len(), 2);
        assert_eq!(texture.level_texels(2).len(), 1);
    }

    #[test]
    fn samples_texel_centres_exactly() {
        let texture = checker();

        assert_eq!(texture.sample(Vec2::new(0.25, 0.25), 0.0), [0.0, 0.0, 0.0]);
        assert_eq!(texture.sample(Vec2::new(0.75, 0.25), 0.0), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn interpolates_between_texels_and_levels() {
        let texture = checker();

        assert_eq!(texture.sample(Vec2::new(0.5, 0.25), 0.0), [0.5, 0.5, 0.5]);
        assert_eq!(texture.sample(Vec2::new(0.25, 0.25), 1.0), [0.5, 0.5, 0.5]);
        assert_eq!(
            texture.sample(Vec2::new(0.25, 0.25), 0.5),
            [0.25, 0.25, 0.25]
        );
    }

    #[test]
    fn wraps_coordinates_outside_unit_square() {
        let texture = checker();

        assert_eq!(
            texture.sample(Vec2::new(1.25, -0.75), 0.0),
            texture.sample(Vec2::new(0.25, 0.25), 0.0)
        );
    }

    #[test]
    fn rejects_wrong_buffer_length() {
        let err = Texture::from_rgb8(2, 2, &[0; 5]).unwrap_err();

        assert_eq!(
            err.to_string(),
            "texture has 5 bytes, expected 12 for 2x2 RGB"
        );
    }
}
