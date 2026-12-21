//! Triangle rasteriser that fills geometry buffers instead of final colours.
//!
//! Shading and outlines run afterwards over these buffers (see `toon`), which
//! keeps the per-triangle work small and gives the outline pass the depth,
//! normal and material of every pixel.

use crate::math::Vec2;
use crate::math::Vec3;
use crate::texture::Texture;

/// Pixel is drawn with its texture colour only; no light or shade is applied.
pub const FLAG_UNLIT: u8 = 1;
/// Pixel belongs to an outline shell rather than to the surface itself.
pub const FLAG_OUTLINE: u8 = 2;

/// Which side of a triangle is discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cull {
    /// Draw front faces only: the usual choice for closed surfaces.
    Back,
    /// Draw back faces only: used for outline shells, which are seen from inside.
    Front,
    /// Draw both sides; back faces have their normals flipped toward the camera.
    None,
}

/// Pixel centres this far outside a triangle (in barycentric units) still
/// count as inside. Without it, rounding can drop a centre that lies exactly
/// on the edge shared by two triangles from both of them, leaving a pinhole.
const EDGE_TOLERANCE: f32 = 1e-5;

/// A projected vertex. `x`/`y` are pixel coordinates with `y` pointing down;
/// `inv_w` is one over the distance in front of the camera.
#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub x: f32,
    pub y: f32,
    pub inv_w: f32,
    /// View-space normal.
    pub normal: Vec3,
    pub uv: Vec2,
}

/// Everything about a triangle that is constant across its pixels.
#[derive(Clone, Copy)]
pub struct Surface<'a> {
    pub texture: &'a Texture,
    pub tint: [f32; 3],
    pub uv_offset: Vec2,
    pub material: u8,
    pub flags: u8,
    pub cull: Cull,
    /// Added to the depth of every pixel, in model units. Positive values push
    /// the triangle away from the camera without moving it on screen.
    pub depth_bias: f32,
}

#[derive(Clone, Debug)]
pub struct GBuffer {
    pub width: usize,
    pub height: usize,
    /// Distance in front of the camera; infinite where nothing was drawn.
    pub depth: Vec<f32>,
    pub normal: Vec<Vec3>,
    pub albedo: Vec<[f32; 3]>,
    pub material: Vec<u8>,
    pub flags: Vec<u8>,
}

impl GBuffer {
    pub fn new(width: usize, height: usize) -> Self {
        let len = width * height;
        Self {
            width,
            height,
            depth: vec![f32::INFINITY; len],
            normal: vec![Vec3::ZERO; len],
            albedo: vec![[0.0; 3]; len],
            material: vec![0; len],
            flags: vec![0; len],
        }
    }

    pub fn clear(&mut self) {
        self.depth.fill(f32::INFINITY);
    }

    pub fn covered(&self, index: usize) -> bool {
        self.depth[index].is_finite()
    }

    /// Rasterise one triangle with depth testing.
    ///
    /// Triangles wound counter-clockwise as seen by the camera are front faces.
    /// `surface.cull` decides which side is drawn; back faces that are drawn
    /// have their normals flipped to face the camera.
    pub fn draw_triangle(&mut self, v0: &Vertex, v1: &Vertex, v2: &Vertex, surface: &Surface<'_>) {
        let area = edge(v0, v1, v2.x, v2.y);
        if area == 0.0 || !area.is_finite() {
            return;
        }
        // With y pointing down, counter-clockwise triangles have negative area.
        let back_facing = area > 0.0;
        match surface.cull {
            Cull::Back if back_facing => return,
            Cull::Front if !back_facing => return,
            _ => {}
        }

        let min_x = v0.x.min(v1.x).min(v2.x).floor().max(0.0) as usize;
        let min_y = v0.y.min(v1.y).min(v2.y).floor().max(0.0) as usize;
        let max_x = v0.x.max(v1.x).max(v2.x).ceil();
        let max_y = v0.y.max(v1.y).max(v2.y).ceil();
        if max_x < 0.0 || max_y < 0.0 || min_x >= self.width || min_y >= self.height {
            return;
        }
        let max_x = (max_x as usize).min(self.width - 1);
        let max_y = (max_y as usize).min(self.height - 1);

        let lod = mip_level(v0, v1, v2, area, surface.texture);
        let inv_area = 1.0 / area;

        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let b0 = edge(v1, v2, px, py) * inv_area;
                let b1 = edge(v2, v0, px, py) * inv_area;
                let b2 = edge(v0, v1, px, py) * inv_area;
                if b0 < -EDGE_TOLERANCE || b1 < -EDGE_TOLERANCE || b2 < -EDGE_TOLERANCE {
                    continue;
                }

                let inv_w = b0 * v0.inv_w + b1 * v1.inv_w + b2 * v2.inv_w;
                if inv_w <= 0.0 {
                    continue;
                }
                let surface_depth = 1.0 / inv_w;
                let depth = surface_depth + surface.depth_bias;
                let index = y * self.width + x;
                if depth >= self.depth[index] {
                    continue;
                }

                // Perspective-correct weights.
                let c0 = b0 * v0.inv_w * surface_depth;
                let c1 = b1 * v1.inv_w * surface_depth;
                let c2 = b2 * v2.inv_w * surface_depth;
                let uv = Vec2::new(
                    c0 * v0.uv.x + c1 * v1.uv.x + c2 * v2.uv.x + surface.uv_offset.x,
                    c0 * v0.uv.y + c1 * v1.uv.y + c2 * v2.uv.y + surface.uv_offset.y,
                );
                let mut normal = (v0.normal * c0 + v1.normal * c1 + v2.normal * c2).normalized();
                if back_facing {
                    normal = -normal;
                }
                let texel = surface.texture.sample(uv, lod);

                self.depth[index] = depth;
                self.normal[index] = normal;
                self.albedo[index] = [
                    texel[0] * surface.tint[0],
                    texel[1] * surface.tint[1],
                    texel[2] * surface.tint[2],
                ];
                self.material[index] = surface.material;
                self.flags[index] = surface.flags;
            }
        }
    }
}

fn edge(a: &Vertex, b: &Vertex, px: f32, py: f32) -> f32 {
    (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x)
}

/// Mip level at which one texel covers about one pixel of this triangle.
fn mip_level(v0: &Vertex, v1: &Vertex, v2: &Vertex, pixel_area: f32, texture: &Texture) -> f32 {
    let uv_area = ((v1.uv.x - v0.uv.x) * (v2.uv.y - v0.uv.y)
        - (v1.uv.y - v0.uv.y) * (v2.uv.x - v0.uv.x))
        .abs();
    let texel_area = uv_area * texture.width() as f32 * texture.height() as f32;
    let ratio = texel_area / pixel_area.abs();
    if ratio > 1.0 { 0.5 * ratio.log2() } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    fn vertex(x: f32, y: f32, depth: f32) -> Vertex {
        Vertex {
            x,
            y,
            inv_w: 1.0 / depth,
            normal: Vec3::new(0.0, 0.0, 1.0),
            uv: Vec2::new(0.5, 0.5),
        }
    }

    fn surface(texture: &Texture, material: u8, cull: Cull) -> Surface<'_> {
        Surface {
            texture,
            tint: [1.0, 1.0, 1.0],
            uv_offset: Vec2::new(0.0, 0.0),
            material,
            flags: 0,
            cull,
            depth_bias: 0.0,
        }
    }

    fn coverage(buffer: &GBuffer) -> Vec<String> {
        (0..buffer.height)
            .map(|y| {
                (0..buffer.width)
                    .map(|x| {
                        if buffer.covered(y * buffer.width + x) {
                            '#'
                        } else {
                            '.'
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Counter-clockwise on screen (y down): right angle at the top-left corner.
    fn front_triangle(depth: f32) -> [Vertex; 3] {
        [
            vertex(0.0, 0.0, depth),
            vertex(0.0, 4.0, depth),
            vertex(4.0, 0.0, depth),
        ]
    }

    #[test]
    fn front_facing_triangle_covers_expected_pixels() {
        let texture = Texture::solid([0.2, 0.4, 0.6]);
        let mut buffer = GBuffer::new(4, 4);
        let [a, b, c] = front_triangle(2.0);

        buffer.draw_triangle(&a, &b, &c, &surface(&texture, 3, Cull::Back));

        assert_eq!(coverage(&buffer), vec!["####", "###.", "##..", "#..."]);
        assert_eq!(buffer.depth[0], 2.0);
        assert_eq!(buffer.albedo[0], [0.2, 0.4, 0.6]);
        assert_eq!(buffer.material[0], 3);
        assert_eq!(buffer.normal[0], Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn nearer_triangle_wins_regardless_of_draw_order() {
        let near = Texture::solid([1.0, 0.0, 0.0]);
        let far = Texture::solid([0.0, 0.0, 1.0]);
        let [a, b, c] = front_triangle(2.0);
        let [d, e, f] = front_triangle(5.0);

        let mut near_first = GBuffer::new(4, 4);
        near_first.draw_triangle(&a, &b, &c, &surface(&near, 1, Cull::Back));
        near_first.draw_triangle(&d, &e, &f, &surface(&far, 2, Cull::Back));
        let mut far_first = GBuffer::new(4, 4);
        far_first.draw_triangle(&d, &e, &f, &surface(&far, 2, Cull::Back));
        far_first.draw_triangle(&a, &b, &c, &surface(&near, 1, Cull::Back));

        assert_eq!(near_first.material[0], 1);
        assert_eq!(far_first.material[0], 1);
        assert_eq!(near_first.albedo[0], [1.0, 0.0, 0.0]);
        assert_eq!(far_first.depth[0], 2.0);
    }

    #[test]
    fn back_faces_are_culled_unless_double_sided() {
        let texture = Texture::solid([1.0, 1.0, 1.0]);
        let [a, b, c] = front_triangle(2.0);

        let mut culled = GBuffer::new(4, 4);
        culled.draw_triangle(&a, &c, &b, &surface(&texture, 1, Cull::Back));
        let mut double_sided = GBuffer::new(4, 4);
        double_sided.draw_triangle(&a, &c, &b, &surface(&texture, 1, Cull::None));

        assert!(!culled.covered(0));
        assert!(double_sided.covered(0));
        // The back face's normal is flipped toward the camera.
        assert_eq!(double_sided.normal[0], Vec3::new(0.0, 0.0, -1.0));
    }

    #[test]
    fn triangles_sharing_an_edge_leave_no_gaps() {
        let texture = Texture::solid([1.0, 1.0, 1.0]);
        let mut buffer = GBuffer::new(9, 9);
        // Two triangles forming a square whose diagonal runs through pixel centres.
        let corners = [
            vertex(0.0, 0.0, 2.0),
            vertex(0.0, 9.0, 2.0),
            vertex(9.0, 9.0, 2.0),
            vertex(9.0, 0.0, 2.0),
        ];
        let paint = surface(&texture, 1, Cull::Back);

        buffer.draw_triangle(&corners[0], &corners[1], &corners[2], &paint);
        buffer.draw_triangle(&corners[0], &corners[2], &corners[3], &paint);

        assert_eq!(coverage(&buffer), vec!["#########"; 9]);
    }

    #[test]
    fn front_culling_keeps_only_back_faces() {
        let texture = Texture::solid([1.0, 1.0, 1.0]);
        let [a, b, c] = front_triangle(2.0);

        let mut front = GBuffer::new(4, 4);
        front.draw_triangle(&a, &b, &c, &surface(&texture, 1, Cull::Front));
        let mut back = GBuffer::new(4, 4);
        back.draw_triangle(&a, &c, &b, &surface(&texture, 1, Cull::Front));

        assert!(!front.covered(0));
        assert!(back.covered(0));
    }

    #[test]
    fn depth_bias_pushes_a_triangle_behind_an_equal_one() {
        let first = Texture::solid([1.0, 0.0, 0.0]);
        let biased = Texture::solid([0.0, 0.0, 1.0]);
        let [a, b, c] = front_triangle(2.0);
        let mut pushed_back = surface(&biased, 2, Cull::Back);
        pushed_back.depth_bias = 0.5;

        // Drawn first, the biased triangle would win a plain depth test.
        let mut buffer = GBuffer::new(4, 4);
        buffer.draw_triangle(&a, &b, &c, &pushed_back);
        buffer.draw_triangle(&a, &b, &c, &surface(&first, 1, Cull::Back));

        assert_eq!(buffer.material[0], 1);
        assert_eq!(buffer.depth[0], 2.0);
    }

    #[test]
    fn clear_empties_the_buffer() {
        let texture = Texture::solid([1.0, 1.0, 1.0]);
        let mut buffer = GBuffer::new(4, 4);
        let [a, b, c] = front_triangle(2.0);
        buffer.draw_triangle(&a, &b, &c, &surface(&texture, 1, Cull::Back));

        buffer.clear();

        assert_eq!(coverage(&buffer), vec!["....", "....", "....", "...."]);
    }
}
