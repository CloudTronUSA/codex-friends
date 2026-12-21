//! Sixel encoder for palette-indexed frames.
//!
//! Sixel draws six pixel rows at a time. Within each band, every colour gets
//! one pass of characters whose low six bits say which of the band's rows that
//! colour paints in each column. Pixels marked transparent are never painted,
//! so whatever the terminal already shows there stays visible.

use std::io::Write;

use crate::palette::TRANSPARENT;

const BAND_HEIGHT: usize = 6;
/// Device control string start: aspect 0, transparent background, default grid.
const START: &[u8] = b"\x1bP0;1;0q";
const END: &[u8] = b"\x1b\\";

/// Encode `width * height` palette indices as a sixel image.
///
/// Indices equal to [`TRANSPARENT`] are left unpainted. Indices that fall
/// outside `colors` are treated as transparent as well. Only the colours the
/// frame actually uses are defined, which keeps small frames small.
pub fn encode(width: usize, height: usize, indices: &[u8], colors: &[[u8; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height / 2 + 1024);
    out.extend_from_slice(START);
    if width == 0 || height == 0 || indices.len() != width * height {
        out.extend_from_slice(END);
        return out;
    }
    // Raster attributes: square pixels and the image size.
    let _ = write!(out, "\"1;1;{width};{height}");

    let mut used = [false; 256];
    for index in indices {
        used[usize::from(*index)] = true;
    }
    used[usize::from(TRANSPARENT)] = false;
    for (index, color) in colors.iter().enumerate().take(usize::from(TRANSPARENT)) {
        if used[index] {
            let _ = write!(
                out,
                "#{index};2;{};{};{}",
                percent(color[0]),
                percent(color[1]),
                percent(color[2])
            );
        }
    }

    let band_count = height.div_ceil(BAND_HEIGHT);
    let mut band_used = [false; 256];
    let mut row = vec![0u8; width];
    for band in 0..band_count {
        let top = band * BAND_HEIGHT;
        let bottom = (top + BAND_HEIGHT).min(height);

        band_used.fill(false);
        for index in &indices[top * width..bottom * width] {
            band_used[usize::from(*index)] = true;
        }

        let mut first_pass = true;
        let drawable = colors.len().min(usize::from(TRANSPARENT));
        for (color, used) in band_used.iter().enumerate().take(drawable) {
            if !used {
                continue;
            }
            row.fill(0);
            for y in top..bottom {
                let bit = 1u8 << (y - top);
                let line = &indices[y * width..(y + 1) * width];
                for (cell, index) in row.iter_mut().zip(line) {
                    if usize::from(*index) == color {
                        *cell |= bit;
                    }
                }
            }
            if !first_pass {
                // Return to the start of the band for the next colour.
                out.push(b'$');
            }
            first_pass = false;
            let _ = write!(out, "#{color}");
            write_runs(&mut out, &row);
        }

        if band + 1 < band_count {
            out.push(b'-');
        }
    }

    out.extend_from_slice(END);
    out
}

/// Write one colour pass, run-length encoded, without trailing blank columns.
fn write_runs(out: &mut Vec<u8>, row: &[u8]) {
    let end = row
        .iter()
        .rposition(|mask| *mask != 0)
        .map_or(0, |last| last + 1);
    let mut start = 0;
    while start < end {
        let mask = row[start];
        let mut length = 1;
        while start + length < end && row[start + length] == mask {
            length += 1;
        }
        let symbol = b'?' + mask;
        if length > 3 {
            let _ = write!(out, "!{length}");
            out.push(symbol);
        } else {
            out.extend(std::iter::repeat_n(symbol, length));
        }
        start += length;
    }
}

fn percent(channel: u8) -> u32 {
    (u32::from(channel) * 100 + 127) / 255
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    const RED: [u8; 3] = [255, 0, 0];
    const BLUE: [u8; 3] = [0, 0, 255];
    const T: u8 = TRANSPARENT;

    fn encode_str(width: usize, height: usize, indices: &[u8], colors: &[[u8; 3]]) -> String {
        String::from_utf8(encode(width, height, indices, colors)).unwrap()
    }

    #[test]
    fn single_pixel() {
        assert_eq!(
            encode_str(1, 1, &[0], &[RED]),
            "\x1bP0;1;0q\"1;1;1;1#0;2;100;0;0#0@\x1b\\"
        );
    }

    #[test]
    fn transparent_pixels_emit_no_colour_or_data() {
        assert_eq!(
            encode_str(2, 1, &[T, T], &[RED]),
            "\x1bP0;1;0q\"1;1;2;1\x1b\\"
        );
    }

    #[test]
    fn only_used_colours_are_defined() {
        let sixel = encode_str(1, 1, &[1], &[RED, BLUE]);

        assert_eq!(sixel, "\x1bP0;1;0q\"1;1;1;1#1;2;0;0;100#1@\x1b\\");
    }

    #[test]
    fn colours_in_one_band_overprint_with_carriage_return() {
        // Column 0 is red on top of blue; column 1 is blue on top of red.
        let sixel = encode_str(2, 2, &[0, 1, 1, 0], &[RED, BLUE]);

        assert_eq!(
            sixel,
            "\x1bP0;1;0q\"1;1;2;2#0;2;100;0;0#1;2;0;0;100#0@A$#1A@\x1b\\"
        );
    }

    #[test]
    fn seventh_row_starts_a_new_band() {
        let sixel = encode_str(1, 7, &[0; 7], &[RED]);

        assert_eq!(sixel, "\x1bP0;1;0q\"1;1;1;7#0;2;100;0;0#0~-#0@\x1b\\");
    }

    #[test]
    fn long_runs_are_run_length_encoded_and_trailing_blanks_dropped() {
        let sixel = encode_str(8, 1, &[0, 0, 0, 0, 0, T, T, T], &[RED]);

        assert_eq!(sixel, "\x1bP0;1;0q\"1;1;8;1#0;2;100;0;0#0!5@\x1b\\");
    }

    #[test]
    fn blank_band_between_painted_bands_is_skipped_cleanly() {
        let mut indices = vec![T; 13];
        indices[0] = 0;
        indices[12] = 0;

        let sixel = encode_str(1, 13, &indices, &[RED]);

        assert_eq!(sixel, "\x1bP0;1;0q\"1;1;1;13#0;2;100;0;0#0@--#0@\x1b\\");
    }

    #[test]
    fn mismatched_buffer_yields_empty_image() {
        assert_eq!(encode_str(2, 2, &[0], &[RED]), "\x1bP0;1;0q\x1b\\");
    }
}
