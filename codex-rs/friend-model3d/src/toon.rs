//! Anime-style shading over the geometry buffers.
//!
//! The lighting follows the MToon 1.0 specification (`VRMC_materials_mtoon`):
//! the light angle is shifted, pushed through a narrow linear ramp, and used to
//! mix a shade colour with the base colour. On top of that sit techniques that
//! production toon shaders add and MToon leaves out:
//!
//! - a second, deeper shade step (Unity Toon Shader);
//! - a floor on how dark a surface may get, used for faces (NiloToon example);
//! - richer, more saturated shade colours instead of grey ones;
//! - a rim light of constant on-screen width found by comparing depths, as in
//!   NiloToon, Genshin Impact and Blue Protocol;
//! - a flat "2D" shadow that hair drops onto the face;
//! - eye and eyebrow line art showing through the fringe.
//!
//! Outlines are separate geometry (see `Renderer`): shells pushed outward and
//! drawn inside-out. This module only colours them. All arithmetic here is in
//! linear light; `resolve` converts to sRGB.

use crate::config::MaterialStyle;
use crate::math::Vec3;
use crate::math::linear_to_srgb;
use crate::math::linearstep;
use crate::math::smoothstep;
use crate::math::srgb_color_to_linear;
use crate::raster::FLAG_OUTLINE;
use crate::raster::FLAG_UNLIT;
use crate::raster::GBuffer;

/// Depth gap that counts as stepping off a surface for the rim light, as a
/// share of the character's height.
const RIM_DEPTH_GAP: f32 = 0.02145;
/// Half-width of the blend between first and second shade, in light-angle cosine.
const SHADE2_FEATHER: f32 = 0.04;
/// Share of full light that the drawn parts of an eye keep under a cast shadow.
const DECAL_SHADOW_RELIEF: f32 = 0.7;
/// How far behind the hair an eye may sit and still show through it, as a
/// share of the character's height.
const EYES_THROUGH_REACH: f32 = 0.08044;

/// A material's shading settings converted to linear light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadeStyle {
    pub shade_color: [f32; 3],
    pub shade_saturation: f32,
    pub shading_shift: f32,
    pub shading_toony: f32,
    pub shade2_color: [f32; 3],
    pub shade2_step: f32,
    pub min_light: f32,
    pub rim_color: [f32; 3],
    pub rim_width: f32,
    pub rim_lighting_mix: f32,
    pub outline_color: [f32; 3],
    pub outline_lighting_mix: f32,
    pub outline_saturation: f32,
}

impl From<&MaterialStyle> for ShadeStyle {
    fn from(style: &MaterialStyle) -> Self {
        Self {
            shade_color: srgb_color_to_linear(style.shade_color),
            shade_saturation: style.shade_saturation,
            shading_shift: style.shading_shift,
            shading_toony: style.shading_toony.clamp(0.0, 1.0),
            shade2_color: srgb_color_to_linear(style.shade2_color),
            shade2_step: style.shade2_step,
            min_light: style.min_light.clamp(0.0, 1.0),
            rim_color: srgb_color_to_linear(style.rim_color),
            rim_width: style.rim_width.max(0.0),
            rim_lighting_mix: style.rim_lighting_mix.clamp(0.0, 1.0),
            outline_color: srgb_color_to_linear(style.outline_color),
            outline_lighting_mix: style.outline_lighting_mix.clamp(0.0, 1.0),
            outline_saturation: style.outline_saturation.max(0.0),
        }
    }
}

/// Strength of the key light and of the directionless ambient light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightLevels {
    pub intensity: f32,
    pub ambient: f32,
}

impl ShadeStyle {
    /// MToon's shading term: 0 is fully in shade, 1 fully lit.
    pub fn lit_amount(&self, n_dot_l: f32) -> f32 {
        let shading = n_dot_l + self.shading_shift;
        let lit = linearstep(-1.0 + self.shading_toony, 1.0 - self.shading_toony, shading);
        self.min_light + (1.0 - self.min_light) * lit
    }

    /// How much of the second shade replaces the first at this light angle.
    pub fn deep_amount(&self, n_dot_l: f32) -> f32 {
        if self.shade2_step <= -1.0 {
            return 0.0;
        }
        1.0 - linearstep(
            self.shade2_step - SHADE2_FEATHER,
            self.shade2_step + SHADE2_FEATHER,
            n_dot_l,
        )
    }

    /// Colour of a surface whose texture colour is `base`.
    ///
    /// `lit` and `deep` come from [`Self::lit_amount`] and [`Self::deep_amount`].
    pub fn surface_color(
        &self,
        base: [f32; 3],
        lit: f32,
        deep: f32,
        light: LightLevels,
    ) -> [f32; 3] {
        let mut shade = saturate_color(multiply(base, self.shade_color), self.shade_saturation);
        if deep > 0.0 {
            let deeper = saturate_color(multiply(base, self.shade2_color), self.shade_saturation);
            shade = mix(shade, deeper, deep);
        }
        let direct = mix(shade, base, lit);
        [
            direct[0] * light.intensity + base[0] * light.ambient,
            direct[1] * light.intensity + base[1] * light.ambient,
            direct[2] * light.intensity + base[2] * light.ambient,
        ]
    }

    /// Colour of this material's outline over a surface whose texture colour is `base`.
    pub fn outline_color(&self, base: [f32; 3], light: LightLevels) -> [f32; 3] {
        let level = light.intensity + light.ambient;
        let mut out = [0.0; 3];
        for channel in 0..3 {
            let lit = base[channel] * level;
            out[channel] =
                self.outline_color[channel] * (1.0 + (lit - 1.0) * self.outline_lighting_mix);
        }
        saturate_color(out, self.outline_saturation)
    }

    /// The same style with its shade colours swapped for the skin ones.
    fn with_skin_shade(&self, skin: &SkinParams) -> Self {
        Self {
            shade_color: skin.shade_color,
            shade2_color: skin.shade_color,
            shade_saturation: skin.shade_saturation,
            ..*self
        }
    }

    /// [`Self::surface_color`], using the skin shade where `base` is skin-coloured.
    pub fn surface_color_with_skin(
        &self,
        base: [f32; 3],
        lit: f32,
        deep: f32,
        light: LightLevels,
        skin: Option<&SkinParams>,
    ) -> [f32; 3] {
        let plain = self.surface_color(base, lit, deep, light);
        let Some(skin) = skin else {
            return plain;
        };
        let likeness = skin.likeness(base);
        if likeness <= 0.0 {
            return plain;
        }
        let as_skin = self
            .with_skin_shade(skin)
            .surface_color(base, lit, /*deep*/ 0.0, light);
        mix(plain, as_skin, likeness)
    }
}

/// Shade colour for bare skin, applied by matching texture colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinParams {
    /// Reference skin colour, linear light.
    pub color: [f32; 3],
    pub shade_color: [f32; 3],
    pub shade_saturation: f32,
    pub tolerance: f32,
}

impl SkinParams {
    /// How skin-like a texture colour is, from 0 to 1.
    pub fn likeness(&self, base: [f32; 3]) -> f32 {
        1.0 - smoothstep(
            self.tolerance * 0.5,
            self.tolerance,
            difference(base, self.color),
        )
    }
}

/// Shadows dropped by any nearer part onto the surface behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelfShadowParams {
    /// How far the shadow falls, as a fraction of the frame height.
    pub offset: f32,
    /// How much nearer the casting part must be, in model units.
    pub gap: f32,
}

fn multiply(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Scale a colour's distance from its own grey level.
fn saturate_color(color: [f32; 3], amount: f32) -> [f32; 3] {
    let grey = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
    [
        (grey + (color[0] - grey) * amount).max(0.0),
        (grey + (color[1] - grey) * amount).max(0.0),
        (grey + (color[2] - grey) * amount).max(0.0),
    ]
}

/// A flat shadow that one material drops onto another.
#[derive(Clone, Copy, Debug)]
pub struct CastShadowParams {
    pub caster: u8,
    pub receiver: u8,
    /// How far the shadow falls from its caster, as a fraction of the frame height.
    pub offset: f32,
}

/// Line art drawn on a hidden layer that shows through one material.
pub struct EyesThroughParams<'a> {
    /// Buffers holding only the eye geometry, same size as the main buffers.
    pub layer: &'a GBuffer,
    /// Material the eyes show through.
    pub through: u8,
    pub opacity: f32,
    /// Plain skin colour of the eye drawing; pixels of this colour stay hidden.
    pub skin: [f32; 3],
}

pub struct ShadeParams<'a> {
    /// The character's height in model units. Depths in the buffers are in
    /// those units, and are judged against shares of it.
    pub height: f32,
    /// Style of each material, indexed by the material id stored in the buffers.
    pub styles: &'a [ShadeStyle],
    /// Unit direction toward the light, in view space.
    pub light_direction: Vec3,
    pub light: LightLevels,
    pub cast_shadow: Option<CastShadowParams>,
    pub self_shadow: Option<SelfShadowParams>,
    pub skin: Option<SkinParams>,
    /// Plain skin colour of the eye and mouth drawings. Where a cast shadow
    /// crosses a drawing, skin takes the full shadow while the drawn parts
    /// (eye whites, irises) keep most of their brightness.
    pub decal_skin: Option<[f32; 3]>,
    pub eyes_through: Option<EyesThroughParams<'a>>,
}

/// Shade every covered pixel of `buffer` into `color` (same dimensions, linear light).
pub fn shade(buffer: &GBuffer, params: &ShadeParams<'_>, color: &mut Vec<[f32; 3]>) {
    color.clear();
    color.resize(buffer.width * buffer.height, [0.0; 3]);
    let Some(fallback) = params.styles.first() else {
        return;
    };

    let frame_height = buffer.height as f32;
    let light = params.light_direction;
    // Direction toward the light on screen (y points down in the buffers).
    let light_on_screen = normalize2(light.x, -light.y);
    let shadow_step = params.cast_shadow.map(|cast| {
        let length = cast.offset * frame_height;
        (
            (light_on_screen.0 * length).round() as isize,
            (light_on_screen.1 * length).round() as isize,
        )
    });

    let self_shadow_step = params.self_shadow.map(|shadow| {
        let length = shadow.offset * frame_height;
        (
            (light_on_screen.0 * length).round() as isize,
            (light_on_screen.1 * length).round() as isize,
        )
    });

    for y in 0..buffer.height {
        for x in 0..buffer.width {
            let index = y * buffer.width + x;
            if !buffer.covered(index) {
                continue;
            }
            let material = buffer.material[index];
            let style = params.styles.get(usize::from(material)).unwrap_or(fallback);
            let base = buffer.albedo[index];
            let flags = buffer.flags[index];
            if flags & FLAG_OUTLINE != 0 {
                color[index] = style.outline_color(base, params.light);
                continue;
            }

            let normal = buffer.normal[index];
            let depth = buffer.depth[index];
            let n_dot_l = normal.dot(light);
            let (mut lit, deep) = if flags & FLAG_UNLIT != 0 {
                (1.0, 0.0)
            } else {
                (style.lit_amount(n_dot_l), style.deep_amount(n_dot_l))
            };

            if let (Some(cast), Some(step)) = (params.cast_shadow, shadow_step)
                && material == cast.receiver
                && let Some(other) = neighbour(buffer, x, y, step.0, step.1)
                && buffer.material[other] == cast.caster
                && buffer.depth[other] < depth
            {
                lit = 0.0;
                if flags & FLAG_UNLIT != 0
                    && let Some(skin) = params.decal_skin
                {
                    lit = DECAL_SHADOW_RELIEF * smoothstep(0.02, 0.12, difference(base, skin));
                }
            }

            if let (Some(shadow), Some(step)) = (params.self_shadow, self_shadow_step)
                && flags & FLAG_UNLIT == 0
                && let Some(other) = neighbour(buffer, x, y, step.0, step.1)
                && depth - buffer.depth[other] > shadow.gap
            {
                lit = 0.0;
            }

            let mut shaded =
                style.surface_color_with_skin(base, lit, deep, params.light, params.skin.as_ref());

            if flags & FLAG_UNLIT == 0 && style.rim_width > 0.0 && style.rim_color != [0.0; 3] {
                let amount = rim_amount(
                    buffer,
                    (x, y),
                    normal,
                    light_on_screen,
                    style.rim_width,
                    RIM_DEPTH_GAP * params.height,
                );
                if amount > 0.0 {
                    let lighting = params.light.intensity * lit + params.light.ambient;
                    let scale = amount * (1.0 + (lighting - 1.0) * style.rim_lighting_mix);
                    for (shaded, rim) in shaded.iter_mut().zip(style.rim_color) {
                        *shaded += rim * scale;
                    }
                }
            }

            if let Some(eyes) = &params.eyes_through
                && material == eyes.through
                && eyes.layer.covered(index)
            {
                let behind = eyes.layer.depth[index] - depth;
                if behind > 0.0 && behind < EYES_THROUGH_REACH * params.height {
                    let drawing = eyes.layer.albedo[index];
                    let alpha =
                        eyes.opacity * smoothstep(0.02, 0.12, difference(drawing, eyes.skin));
                    let level = params.light.intensity + params.light.ambient;
                    for channel in 0..3 {
                        shaded[channel] += (drawing[channel] * level - shaded[channel]) * alpha;
                    }
                }
            }

            color[index] = shaded;
        }
    }
}

/// Largest per-channel difference between two colours.
fn difference(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3)
        .map(|channel| (a[channel] - b[channel]).abs())
        .fold(0.0, f32::max)
}

fn normalize2(x: f32, y: f32) -> (f32, f32) {
    let length = (x * x + y * y).sqrt();
    if length > 1e-6 {
        (x / length, y / length)
    } else {
        (0.0, 0.0)
    }
}

/// Index of the covered pixel at an offset from `(x, y)`, if there is one.
fn neighbour(buffer: &GBuffer, x: usize, y: usize, dx: isize, dy: isize) -> Option<usize> {
    let nx = x as isize + dx;
    let ny = y as isize + dy;
    if nx < 0 || ny < 0 || nx >= buffer.width as isize || ny >= buffer.height as isize {
        return None;
    }
    let index = ny as usize * buffer.width + nx as usize;
    buffer.covered(index).then_some(index)
}

/// Rim light strength at a pixel, from 0 to 1.
///
/// The pixel is on the rim when a point a fixed distance away on screen, in the
/// direction its surface faces, is no longer on the same surface. Because the
/// distance is measured in pixels the band has the same width everywhere. The
/// rim is kept to the side of the form that faces the light.
fn rim_amount(
    buffer: &GBuffer,
    (x, y): (usize, usize),
    normal: Vec3,
    light_on_screen: (f32, f32),
    rim_width: f32,
    depth_gap: f32,
) -> f32 {
    let facing = normalize2(normal.x, -normal.y);
    if facing == (0.0, 0.0) {
        return 0.0;
    }
    let toward_light = facing.0 * light_on_screen.0 + facing.1 * light_on_screen.1;
    let side = linearstep(0.0, 0.5, toward_light);
    if side <= 0.0 {
        return 0.0;
    }
    let length = (rim_width * buffer.height as f32).max(1.0);
    let dx = (facing.0 * length).round() as isize;
    let dy = (facing.1 * length).round() as isize;
    if dx == 0 && dy == 0 {
        return 0.0;
    }
    let off_surface = match neighbour(buffer, x, y, dx, dy) {
        Some(other) => {
            buffer.flags[other] & FLAG_OUTLINE != 0
                || buffer.depth[other] - buffer.depth[y * buffer.width + x] > depth_gap
        }
        None => true,
    };
    if off_surface { side } else { 0.0 }
}

/// Downsample shaded buffer pixels to 8-bit sRGB output pixels.
///
/// Each output pixel averages its covered samples in linear light, and its
/// alpha is the fraction of samples that were covered, which anti-aliases the
/// silhouette. `rgba` receives `width * height * 4` bytes.
pub fn resolve(
    buffer: &GBuffer,
    color: &[[f32; 3]],
    supersample: usize,
    rgba: &mut Vec<u8>,
) -> (usize, usize) {
    let scale = supersample.max(1);
    let width = buffer.width / scale;
    let height = buffer.height / scale;
    rgba.clear();
    rgba.resize(width * height * 4, 0);
    let samples = (scale * scale) as f32;

    for y in 0..height {
        for x in 0..width {
            let mut sum = [0.0f32; 3];
            let mut covered = 0usize;
            for sy in 0..scale {
                let row = (y * scale + sy) * buffer.width;
                for sx in 0..scale {
                    let index = row + x * scale + sx;
                    if buffer.covered(index) {
                        covered += 1;
                        let sample = color[index];
                        sum[0] += sample[0];
                        sum[1] += sample[1];
                        sum[2] += sample[2];
                    }
                }
            }
            if covered == 0 {
                continue;
            }
            let out = (y * width + x) * 4;
            let inv = 1.0 / covered as f32;
            for channel in 0..3 {
                rgba[out + channel] = (linear_to_srgb(sum[channel] * inv) * 255.0).round() as u8;
            }
            rgba[out + 3] = (covered as f32 / samples * 255.0).round() as u8;
        }
    }
    (width, height)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use pretty_assertions::assert_eq;

    use super::*;

    const SIZE: usize = 64;
    const WHITE: [f32; 3] = [1.0, 1.0, 1.0];
    /// The buffers in these tests hold a figure this tall.
    const FIGURE_HEIGHT: f32 = 1.865;
    const FULL_LIGHT: LightLevels = LightLevels {
        intensity: 1.0,
        ambient: 0.0,
    };

    /// A style with linear-space values chosen for easy arithmetic.
    fn plain_style() -> ShadeStyle {
        ShadeStyle {
            shade_color: [0.5, 0.5, 0.5],
            shade_saturation: 1.0,
            shading_shift: 0.0,
            shading_toony: 1.0,
            shade2_color: [0.25, 0.25, 0.25],
            shade2_step: -1.0,
            min_light: 0.0,
            rim_color: [0.0, 0.0, 0.0],
            rim_width: 0.0,
            rim_lighting_mix: 1.0,
            outline_color: [0.2, 0.2, 0.2],
            outline_lighting_mix: 1.0,
            outline_saturation: 1.0,
        }
    }

    /// Geometry buffers of a white sphere seen head-on, filled analytically.
    fn sphere_buffer() -> GBuffer {
        sphere_buffer_with_radius(/*radius*/ 1.0)
    }

    /// The same picture for a sphere of the given radius in model units, which
    /// sets how quickly depth changes from pixel to pixel.
    fn sphere_buffer_with_radius(model_radius: f32) -> GBuffer {
        let mut buffer = GBuffer::new(SIZE, SIZE);
        let radius = SIZE as f32 * 0.4;
        let center = SIZE as f32 * 0.5;
        for y in 0..SIZE {
            for x in 0..SIZE {
                let dx = (x as f32 + 0.5 - center) / radius;
                let dy = (center - (y as f32 + 0.5)) / radius;
                let r2 = dx * dx + dy * dy;
                if r2 > 1.0 {
                    continue;
                }
                let dz = (1.0 - r2).sqrt();
                let index = y * SIZE + x;
                buffer.depth[index] = 5.0 - dz * model_radius;
                buffer.normal[index] = Vec3::new(dx, dy, dz);
                buffer.albedo[index] = WHITE;
                buffer.material[index] = 0;
            }
        }
        buffer
    }

    /// A flat wall facing the camera, with the given material in each column.
    fn wall(width: usize, height: usize, material: impl Fn(usize) -> u8) -> GBuffer {
        let mut buffer = GBuffer::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                buffer.depth[index] = 2.0;
                buffer.normal[index] = Vec3::new(0.0, 0.0, 1.0);
                buffer.albedo[index] = WHITE;
                buffer.material[index] = material(x);
            }
        }
        buffer
    }

    fn params<'a>(styles: &'a [ShadeStyle], light_direction: Vec3) -> ShadeParams<'a> {
        ShadeParams {
            height: FIGURE_HEIGHT,
            styles,
            light_direction,
            light: FULL_LIGHT,
            cast_shadow: None,
            self_shadow: None,
            skin: None,
            decal_skin: None,
            eyes_through: None,
        }
    }

    fn shaded(buffer: &GBuffer, params: &ShadeParams<'_>) -> Vec<[f32; 3]> {
        let mut color = Vec::new();
        shade(buffer, params, &mut color);
        color
    }

    #[test]
    fn lit_amount_follows_the_mtoon_ramp() {
        let mut style = plain_style();
        style.shading_toony = 0.9;

        let near = |actual: f32, expected: f32| (actual - expected).abs() < 1e-5;
        // The ramp runs from -0.1 to +0.1.
        assert_eq!(style.lit_amount(-0.2), 0.0);
        assert!(near(style.lit_amount(0.0), 0.5));
        assert!(near(style.lit_amount(0.05), 0.75));
        assert_eq!(style.lit_amount(0.2), 1.0);

        // A positive shift lights more of the surface.
        style.shading_shift = 0.1;
        assert!(near(style.lit_amount(0.0), 1.0));
        assert!(near(style.lit_amount(-0.1), 0.5));
    }

    #[test]
    fn min_light_keeps_a_surface_out_of_full_shade() {
        let mut style = plain_style();
        style.min_light = 0.5;

        assert_eq!(style.lit_amount(-1.0), 0.5);
        assert_eq!(style.lit_amount(1.0), 1.0);
        assert_eq!(
            style.surface_color(WHITE, style.lit_amount(-1.0), 0.0, FULL_LIGHT),
            [0.75, 0.75, 0.75]
        );
    }

    #[test]
    fn surface_colour_mixes_shade_and_base_then_adds_ambient() {
        let style = plain_style();
        let light = LightLevels {
            intensity: 0.8,
            ambient: 0.2,
        };
        let base = [1.0, 0.5, 0.0];

        assert_eq!(style.surface_color(base, 1.0, 0.0, light), [1.0, 0.5, 0.0]);
        // Shade is base * 0.5; then 0.8 of that plus 0.2 of the base.
        let shade = style.surface_color(base, 0.0, 0.0, light);
        assert!((shade[0] - 0.6).abs() < 1e-6 && (shade[1] - 0.3).abs() < 1e-6);
        assert_eq!(shade[2], 0.0);
    }

    #[test]
    fn saturation_pushes_shade_away_from_grey() {
        let mut style = plain_style();
        style.shade_saturation = 2.0;
        let base = [1.0, 0.5, 0.5];

        let rich = style.surface_color(base, 0.0, 0.0, FULL_LIGHT);
        style.shade_saturation = 1.0;
        let plain = style.surface_color(base, 0.0, 0.0, FULL_LIGHT);

        assert!(rich[0] > plain[0], "red should rise: {rich:?} vs {plain:?}");
        assert!(
            rich[1] < plain[1],
            "green should fall: {rich:?} vs {plain:?}"
        );
    }

    #[test]
    fn sphere_is_shaded_in_exactly_two_tones() {
        let buffer = sphere_buffer();
        let styles = [plain_style()];

        let color = shaded(&buffer, &params(&styles, Vec3::new(1.0, 0.0, 0.0)));

        let tones: BTreeSet<i32> = (0..SIZE * SIZE)
            .filter(|index| buffer.covered(*index))
            .map(|index| (color[index][0] * 100.0).round() as i32)
            .collect();
        assert_eq!(tones, BTreeSet::from([50, 100]));
        // Lit on the side facing the light (+X), shaded on the other.
        assert_eq!(color[32 * SIZE + 44], [1.0, 1.0, 1.0]);
        assert_eq!(color[32 * SIZE + 20], [0.5, 0.5, 0.5]);
    }

    #[test]
    fn second_shade_appears_where_the_surface_turns_far_from_the_light() {
        let buffer = sphere_buffer();
        let mut style = plain_style();
        style.shade2_step = -0.5;
        let styles = [style];

        let color = shaded(&buffer, &params(&styles, Vec3::new(1.0, 0.0, 0.0)));

        // Centre row: x = 44 faces the light, x = 28 is just past the
        // terminator, x = 8 faces well away from the light.
        assert_eq!(color[32 * SIZE + 44], [1.0, 1.0, 1.0]);
        assert_eq!(color[32 * SIZE + 28], [0.5, 0.5, 0.5]);
        assert_eq!(color[32 * SIZE + 8], [0.25, 0.25, 0.25]);
    }

    #[test]
    fn outline_pixels_take_the_outline_colour_times_the_lit_surface() {
        let mut buffer = wall(4, 1, |_| 0);
        buffer.albedo[1] = [0.5, 1.0, 0.0];
        buffer.flags[1] = FLAG_OUTLINE;
        buffer.flags[2] = FLAG_OUTLINE;
        let mut unmixed = plain_style();
        unmixed.outline_lighting_mix = 0.0;

        let mixed = shaded(&buffer, &params(&[plain_style()], Vec3::new(0.0, 0.0, 1.0)));
        let flat = shaded(&buffer, &params(&[unmixed], Vec3::new(0.0, 0.0, 1.0)));

        assert_eq!(mixed[1], [0.1, 0.2, 0.0]);
        assert_eq!(mixed[2], [0.2, 0.2, 0.2]);
        assert_eq!(flat[1], [0.2, 0.2, 0.2]);
        // Ordinary surface pixels are untouched by the outline settings.
        assert_eq!(mixed[0], [1.0, 1.0, 1.0]);
    }

    #[test]
    fn unlit_pixels_ignore_the_light_direction() {
        let mut buffer = wall(2, 1, |_| 0);
        buffer.flags[0] = FLAG_UNLIT;

        // Light from behind: the lit pixel falls into shade, the unlit one does not.
        let color = shaded(
            &buffer,
            &params(&[plain_style()], Vec3::new(0.0, 0.0, -1.0)),
        );

        assert_eq!(color[0], [1.0, 1.0, 1.0]);
        assert_eq!(color[1], [0.5, 0.5, 0.5]);
    }

    #[test]
    fn caster_drops_a_flat_shadow_onto_the_receiver() {
        // Columns 0-3 are "hair" (material 1) in front; 4-11 are "face" (material 0).
        let mut buffer = wall(12, 1, |x| u8::from(x < 4));
        for x in 0..4 {
            buffer.depth[x] = 1.9;
        }
        let styles = [plain_style(), plain_style()];
        let mut params = params(&styles, Vec3::new(-0.6, 0.0, 0.8));
        params.cast_shadow = Some(CastShadowParams {
            caster: 1,
            receiver: 0,
            offset: 3.0,
        });

        let color = shaded(&buffer, &params);

        let row: Vec<f32> = (0..12).map(|x| color[x][0]).collect();
        // The light comes from the left, so the shadow falls three pixels to the right.
        assert_eq!(
            row,
            vec![1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn nearer_part_shadows_the_surface_behind_it_but_not_itself() {
        // Columns 0-3 are a part 0.1 units nearer than the wall behind it.
        let mut buffer = wall(12, 1, |_| 0);
        for x in 0..4 {
            buffer.depth[x] = 1.9;
        }
        let styles = [plain_style()];
        let mut params = params(&styles, Vec3::new(-0.6, 0.0, 0.8));
        params.self_shadow = Some(SelfShadowParams {
            offset: 2.0,
            gap: 0.05,
        });

        let color = shaded(&buffer, &params);

        let row: Vec<f32> = (0..12).map(|x| color[x][0]).collect();
        // Light from the left: a two-pixel shadow on the wall just right of the part.
        assert_eq!(
            row,
            vec![1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn skin_coloured_texels_use_the_skin_shade() {
        let skin_color = [0.8, 0.6, 0.5];
        let mut buffer = wall(2, 1, |_| 0);
        buffer.albedo[0] = skin_color;
        buffer.albedo[1] = [0.2, 0.2, 0.8];
        let styles = [plain_style()];
        // Light from behind puts both pixels in shade.
        let mut params = params(&styles, Vec3::new(0.0, 0.0, -1.0));
        params.skin = Some(SkinParams {
            color: skin_color,
            shade_color: [1.0, 0.5, 0.5],
            shade_saturation: 1.0,
            tolerance: 0.1,
        });

        let color = shaded(&buffer, &params);

        // Skin takes the skin shade colour; cloth keeps the material's grey shade.
        assert_eq!(color[0], [0.8, 0.3, 0.25]);
        assert_eq!(color[1], [0.1, 0.1, 0.4]);
    }

    #[test]
    fn rim_light_is_a_constant_width_band_on_the_lit_side_only() {
        // A head-sized sphere: depth changes slowly except at the silhouette.
        let buffer = sphere_buffer_with_radius(/*radius*/ 0.1);
        let mut style = plain_style();
        style.rim_color = [0.25, 0.25, 0.25];
        // Three pixels of a 64-pixel frame.
        style.rim_width = 3.0 / SIZE as f32;
        let styles = [style];

        let color = shaded(&buffer, &params(&styles, Vec3::new(0.7, 0.0, 0.7)));

        let row: Vec<i32> = (0..SIZE)
            .map(|x| (color[32 * SIZE + x][0] * 100.0).round() as i32)
            .collect();
        let covered: Vec<usize> = (0..SIZE)
            .filter(|x| buffer.covered(32 * SIZE + x))
            .collect();
        let (left_edge, right_edge) = (covered[0], covered[covered.len() - 1]);
        // The lit (right) edge carries a band brighter than the lit colour,
        // three pixels wide; nothing else on the row does.
        let band: Vec<usize> = (0..SIZE).filter(|x| row[*x] > 100).collect();
        assert_eq!(band, vec![right_edge - 2, right_edge - 1, right_edge]);
        assert!(band.iter().all(|x| row[*x] == 125));
        assert_eq!(row[right_edge - 3], 100);
        // The shaded (left) edge has no rim.
        assert_eq!(row[left_edge], 50);
    }

    #[test]
    fn eye_line_art_shows_through_hair_but_skin_does_not() {
        // Hair (material 1) covers everything; behind it the eye layer holds a
        // dark line at x = 1 and plain skin at x = 2.
        let buffer = wall(4, 1, |_| 1);
        let skin = [0.8, 0.6, 0.5];
        let mut layer = GBuffer::new(4, 1);
        for (x, drawing) in [(1, [0.0, 0.0, 0.0]), (2, skin)] {
            layer.depth[x] = 2.05;
            layer.albedo[x] = drawing;
        }
        let styles = [plain_style(), plain_style()];
        let mut params = params(&styles, Vec3::new(0.0, 0.0, 1.0));
        params.eyes_through = Some(EyesThroughParams {
            layer: &layer,
            through: 1,
            opacity: 0.5,
            skin,
        });

        let color = shaded(&buffer, &params);

        assert_eq!(color[0], [1.0, 1.0, 1.0]);
        assert_eq!(color[1], [0.5, 0.5, 0.5]);
        assert_eq!(color[2], [1.0, 1.0, 1.0]);
    }

    #[test]
    fn resolve_averages_in_linear_light_and_reports_coverage_as_alpha() {
        // 4x2 buffer at 2x supersampling -> 2x1 output.
        let mut buffer = GBuffer::new(4, 2);
        let mut color = vec![[0.0f32; 3]; 8];
        // Left output pixel: all four samples covered, half white and half black.
        for (index, value) in [(0, 1.0), (1, 1.0), (4, 0.0), (5, 0.0)] {
            buffer.depth[index] = 1.0;
            color[index] = [value, value, value];
        }
        // Right output pixel: one of four samples covered, white.
        buffer.depth[2] = 1.0;
        color[2] = [1.0, 1.0, 1.0];
        let mut rgba = Vec::new();

        let size = resolve(&buffer, &color, /*supersample*/ 2, &mut rgba);

        assert_eq!(size, (2, 1));
        // Linear 0.5 encodes to sRGB 188, not 128.
        assert_eq!(rgba, vec![188, 188, 188, 255, 255, 255, 255, 64]);
    }
}
