//! Fixed colour palette for sixel output.
//!
//! Sixel images are palette-based. Choosing a new palette for every frame makes
//! colours shimmer as the character moves, so the palette is built once per
//! character from the colours its surfaces can take, and every frame is mapped
//! onto it through a precomputed lookup table.

/// Largest palette this module builds. Index 255 is reserved for "transparent".
pub const MAX_COLORS: usize = 255;
pub const TRANSPARENT: u8 = 255;

const HISTOGRAM_BITS: u32 = 6;
const HISTOGRAM_SIDE: usize = 1 << HISTOGRAM_BITS;
const LUT_BITS: u32 = 5;
const LUT_SIDE: usize = 1 << LUT_BITS;

/// Accumulates colour samples before a palette is cut from them.
pub struct PaletteBuilder {
    counts: Vec<f32>,
}

impl Default for PaletteBuilder {
    fn default() -> Self {
        Self {
            counts: vec![0.0; HISTOGRAM_SIDE * HISTOGRAM_SIDE * HISTOGRAM_SIDE],
        }
    }
}

impl PaletteBuilder {
    /// Record a colour with channels in `0.0..=1.0`.
    pub fn add(&mut self, color: [f32; 3], weight: f32) {
        let bin = |value: f32| {
            ((value.clamp(0.0, 1.0) * (HISTOGRAM_SIDE as f32 - 1.0)).round() as usize)
                .min(HISTOGRAM_SIDE - 1)
        };
        let index =
            (bin(color[0]) * HISTOGRAM_SIDE + bin(color[1])) * HISTOGRAM_SIDE + bin(color[2]);
        self.counts[index] += weight;
    }

    /// Cut the recorded colours into at most `max_colors` palette entries.
    ///
    /// Bins are weighted by the square root of their sample count so that small
    /// but important areas (eyes, a badge) keep their own colours instead of
    /// being absorbed by large flat regions such as skin.
    pub fn build(&self, max_colors: usize) -> Palette {
        let max_colors = max_colors.clamp(1, MAX_COLORS);
        let mut entries = Vec::new();
        let scale = 255.0 / (HISTOGRAM_SIDE as f32 - 1.0);
        for (index, count) in self.counts.iter().enumerate() {
            if *count <= 0.0 {
                continue;
            }
            let r = index / (HISTOGRAM_SIDE * HISTOGRAM_SIDE);
            let g = (index / HISTOGRAM_SIDE) % HISTOGRAM_SIDE;
            let b = index % HISTOGRAM_SIDE;
            entries.push(Entry {
                color: [r as f32 * scale, g as f32 * scale, b as f32 * scale],
                weight: count.sqrt(),
            });
        }
        if entries.is_empty() {
            return Palette::from_colors(vec![[0, 0, 0]]);
        }

        let mut boxes = vec![entries];
        while boxes.len() < max_colors {
            let Some((split_index, axis)) = widest_box(&boxes) else {
                break;
            };
            let mut entries = boxes.swap_remove(split_index);
            entries.sort_by(|a, b| a.color[axis].total_cmp(&b.color[axis]));
            let total: f32 = entries.iter().map(|entry| entry.weight).sum();
            let mut running = 0.0;
            let mut cut = entries.len() / 2;
            for (position, entry) in entries.iter().enumerate() {
                running += entry.weight;
                if running >= total * 0.5 {
                    cut = position + 1;
                    break;
                }
            }
            let cut = cut.clamp(1, entries.len() - 1);
            let upper = entries.split_off(cut);
            boxes.push(entries);
            boxes.push(upper);
        }

        let mut colors: Vec<[u8; 3]> = boxes.iter().map(|entries| mean_color(entries)).collect();
        colors.sort_unstable();
        colors.dedup();
        Palette::from_colors(colors)
    }
}

#[derive(Clone, Copy)]
struct Entry {
    color: [f32; 3],
    weight: f32,
}

/// Pick the box with the largest weighted extent and the axis along which to split it.
fn widest_box(boxes: &[Vec<Entry>]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, f32)> = None;
    for (index, entries) in boxes.iter().enumerate() {
        if entries.len() < 2 {
            continue;
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut weight = 0.0;
        for entry in entries {
            weight += entry.weight;
            for axis in 0..3 {
                min[axis] = min[axis].min(entry.color[axis]);
                max[axis] = max[axis].max(entry.color[axis]);
            }
        }
        // Green differences are the most visible, blue the least.
        let extents = [
            (max[0] - min[0]) * 0.8,
            max[1] - min[1],
            (max[2] - min[2]) * 0.6,
        ];
        let axis = (0..3)
            .max_by(|a, b| extents[*a].total_cmp(&extents[*b]))
            .unwrap_or(1);
        let score = extents[axis] * weight.sqrt();
        if best.is_none_or(|(_, _, best_score)| score > best_score) {
            best = Some((index, axis, score));
        }
    }
    best.map(|(index, axis, _)| (index, axis))
}

fn mean_color(entries: &[Entry]) -> [u8; 3] {
    let mut sum = [0.0f32; 3];
    let mut total = 0.0;
    for entry in entries {
        total += entry.weight;
        for (sum, channel) in sum.iter_mut().zip(entry.color) {
            *sum += channel * entry.weight;
        }
    }
    let channel = |value: f32| (value / total).round().clamp(0.0, 255.0) as u8;
    [channel(sum[0]), channel(sum[1]), channel(sum[2])]
}

#[derive(Clone, Debug)]
pub struct Palette {
    colors: Vec<[u8; 3]>,
    lut: Vec<u8>,
}

impl Palette {
    /// Build a palette from explicit colours (at most [`MAX_COLORS`] are kept).
    pub fn from_colors(mut colors: Vec<[u8; 3]>) -> Self {
        colors.truncate(MAX_COLORS);
        if colors.is_empty() {
            colors.push([0, 0, 0]);
        }
        let mut lut = Vec::with_capacity(LUT_SIDE * LUT_SIDE * LUT_SIDE);
        let center = |cell: usize| ((cell << (8 - LUT_BITS)) + (1 << (7 - LUT_BITS))) as i32;
        for r in 0..LUT_SIDE {
            for g in 0..LUT_SIDE {
                for b in 0..LUT_SIDE {
                    lut.push(nearest(&colors, [center(r), center(g), center(b)]));
                }
            }
        }
        Self { colors, lut }
    }

    pub fn colors(&self) -> &[[u8; 3]] {
        &self.colors
    }

    /// Palette index closest to an 8-bit colour.
    pub fn index_of(&self, color: [u8; 3]) -> u8 {
        let shift = 8 - LUT_BITS;
        let r = (color[0] >> shift) as usize;
        let g = (color[1] >> shift) as usize;
        let b = (color[2] >> shift) as usize;
        self.lut[(r * LUT_SIDE + g) * LUT_SIDE + b]
    }
}

fn nearest(colors: &[[u8; 3]], target: [i32; 3]) -> u8 {
    let mut best = 0usize;
    let mut best_distance = i32::MAX;
    for (index, color) in colors.iter().enumerate() {
        let dr = i32::from(color[0]) - target[0];
        let dg = i32::from(color[1]) - target[1];
        let db = i32::from(color[2]) - target[2];
        let distance = 2 * dr * dr + 4 * dg * dg + db * db;
        if distance < best_distance {
            best_distance = distance;
            best = index;
        }
    }
    best as u8
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn distinct_colours_each_get_an_entry() {
        let mut builder = PaletteBuilder::default();
        builder.add([1.0, 0.0, 0.0], 10.0);
        builder.add([0.0, 1.0, 0.0], 10.0);
        builder.add([0.0, 0.0, 1.0], 10.0);

        let palette = builder.build(/*max_colors*/ 8);

        assert_eq!(palette.colors(), &[[0, 0, 255], [0, 255, 0], [255, 0, 0]]);
    }

    #[test]
    fn rare_colour_survives_next_to_a_dominant_one() {
        let mut builder = PaletteBuilder::default();
        builder.add([0.9, 0.8, 0.7], 100_000.0);
        builder.add([0.6, 0.1, 0.1], 4.0);

        let palette = builder.build(/*max_colors*/ 2);

        assert_eq!(palette.colors().len(), 2);
        let rare = palette.index_of([153, 26, 26]);
        let dominant = palette.index_of([230, 204, 179]);
        assert_ne!(rare, dominant);
    }

    #[test]
    fn palette_size_is_capped() {
        let mut builder = PaletteBuilder::default();
        for step in 0..64 {
            let value = step as f32 / 63.0;
            builder.add([value, value, value], 1.0);
        }

        assert_eq!(builder.build(/*max_colors*/ 16).colors().len(), 16);
        assert!(builder.build(/*max_colors*/ 1000).colors().len() <= MAX_COLORS);
    }

    #[test]
    fn lookup_returns_closest_entry() {
        let palette = Palette::from_colors(vec![[0, 0, 0], [255, 255, 255], [200, 30, 30]]);

        assert_eq!(palette.index_of([10, 12, 8]), 0);
        assert_eq!(palette.index_of([250, 240, 245]), 1);
        assert_eq!(palette.index_of([190, 40, 50]), 2);
    }

    #[test]
    fn empty_builder_yields_single_black_entry() {
        let palette = PaletteBuilder::default().build(/*max_colors*/ 16);

        assert_eq!(palette.colors(), &[[0, 0, 0]]);
    }
}
