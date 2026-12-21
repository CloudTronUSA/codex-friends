//! Software renderer that draws a skinned 3D character as an anime-style 2D
//! image for terminal image protocols.
//!
//! The pipeline is: pose the skeleton, skin the meshes, rasterise the surfaces
//! and their outline shells into geometry buffers at a multiple of the output
//! size, shade them with the MToon lighting model plus the extras listed in
//! [`toon`], downsample with anti-aliasing, and map onto a palette fixed per
//! character. The result can be encoded as sixel with [`Frame::to_sixel`].
//!
//! Outlines use the inverted-hull method common to MToon, Unity Toon Shader
//! and Arc System Works' games: each mesh is drawn a second time, pushed
//! outward along smoothed normals and showing only its inside faces, so a rim
//! of it peeks out around the real surface.
//!
//! This crate knows nothing about the TUI. It turns a [`Character`], a
//! [`Pose`], a [`FaceState`] and a [`Camera`] into pixels.

pub mod anim;
pub mod config;
pub mod glb;
pub mod math;
pub mod palette;
pub mod raster;
pub mod sixel;
pub mod skeleton;
pub mod texture;
pub mod toon;

use std::collections::HashMap;
use std::path::Path;
use std::path::PathBuf;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;

use crate::config::CharacterConfig;
use crate::config::Framing;
use crate::config::MaterialStyle;
use crate::glb::Model;
use crate::math::Mat4;
use crate::math::Vec2;
use crate::math::Vec3;
use crate::palette::Palette;
use crate::palette::PaletteBuilder;
use crate::palette::TRANSPARENT;
use crate::raster::Cull;
use crate::raster::FLAG_OUTLINE;
use crate::raster::FLAG_UNLIT;
use crate::raster::GBuffer;
use crate::raster::Surface;
use crate::raster::Vertex;
pub use crate::skeleton::Pose;
use crate::texture::Texture;
use crate::toon::CastShadowParams;
use crate::toon::EyesThroughParams;
use crate::toon::LightLevels;
use crate::toon::SelfShadowParams;
use crate::toon::ShadeParams;
use crate::toon::ShadeStyle;
use crate::toon::SkinParams;

/// Geometry closer to the camera than this is not drawn, as a share of the
/// character's height.
const NEAR_PLANE: f32 = 0.00536;
/// Vertices closer together than this share of the character's height count
/// as one point when outline normals are smoothed.
const WELD_DISTANCE: f32 = 0.0000268;
const DEFAULT_FOV_DEGREES: f32 = 20.0;
const DEFAULT_SUPERSAMPLE: usize = 3;
/// Output pixels less covered than this are left transparent in indexed frames.
const INDEXED_ALPHA_CUTOFF: u8 = 40;
/// Outlines never get thinner than this many output pixels, so they survive
/// at terminal sizes.
const MIN_OUTLINE_PIXELS: f32 = 0.7;
/// Outline shells stop growing where the surface faces the camera this squarely.
const OUTLINE_FACING_FADE: f32 = 0.35;

const PATCH_NONE: u8 = 0;
const PATCH_EYES: u8 = 1;
const PATCH_MOUTH: u8 = 2;

/// A loaded model together with everything derived from its friend file.
pub struct Character {
    pub model: Model,
    pub config: CharacterConfig,
    pub palette: Palette,
    /// The folder the friend file is in, which its paths are relative to.
    folder: PathBuf,
    styles: Vec<MaterialStyle>,
    shade_styles: Vec<ShadeStyle>,
    /// For every mesh, which face patch each triangle belongs to.
    patches: Vec<Vec<u8>>,
    /// For every mesh, per-vertex normals averaged across vertices that share
    /// a position, so outline shells do not split open at hard edges.
    smooth_normals: Vec<Vec<Vec3>>,
    cast_shadow: Option<CastShadowParams>,
    /// Plain skin colour of the face drawings, in linear light.
    face_skin: Option<[f32; 3]>,
    skin: Option<SkinParams>,
    eyes_through: Option<EyesThroughBinding>,
    head: Option<HeadBinding>,
    rest_pose: Pose,
    fallback_texture: Texture,
}

struct EyesThroughBinding {
    material: u8,
    opacity: f32,
    skin: [f32; 3],
}

struct HeadBinding {
    /// Index into the skin's joint list.
    joint: usize,
    center: Vec3,
}

impl Character {
    /// Load a friend file and the model it points to.
    pub fn load(friend_file: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(friend_file)
            .with_context(|| format!("read {}", friend_file.display()))?;
        let config = CharacterConfig::from_json(&json)
            .with_context(|| format!("load {}", friend_file.display()))?;
        let folder = friend_file.parent().unwrap_or_else(|| Path::new("."));
        let model_path = folder.join(&config.model.file);
        let bytes =
            std::fs::read(&model_path).with_context(|| format!("read {}", model_path.display()))?;
        let model = Model::from_glb_bytes(&bytes)
            .with_context(|| format!("load model {}", model_path.display()))?;
        let mut character = Self::from_parts(model, config)
            .with_context(|| format!("load {}", friend_file.display()))?;
        character.folder = folder.to_path_buf();
        Ok(character)
    }

    /// The file of the character's actions, as its friend file names it.
    pub fn actions_path(&self) -> PathBuf {
        self.folder.join(&self.config.motion.actions)
    }

    /// Combine an already-loaded model with its settings, checking that every
    /// name the settings mention exists in the model.
    pub fn from_parts(model: Model, config: CharacterConfig) -> Result<Self> {
        let profile = &config.model;
        if model.materials.len() > usize::from(u8::MAX) {
            bail!(
                "model has {} materials; at most 255 are supported",
                model.materials.len()
            );
        }
        for name in profile.materials.keys() {
            if model.material_index(name).is_none() {
                bail!("materials styles {name:?}, which the model does not have");
            }
        }
        let styles = model
            .materials
            .iter()
            .map(|material| {
                let mut style = *profile.material_style(&material.name);
                style.double_sided |= material.double_sided;
                style
            })
            .collect::<Vec<_>>();
        let shade_styles = styles.iter().map(ShadeStyle::from).collect::<Vec<_>>();

        let material_id = |name: &str, role: &str| -> Result<u8> {
            model
                .material_index(name)
                .map(|index| index as u8)
                .with_context(|| format!("{role} material {name:?} does not exist"))
        };
        let cast_shadow = match &profile.cast_shadow {
            Some(cast) => Some(CastShadowParams {
                caster: material_id(&cast.caster, "cast shadow caster")?,
                receiver: material_id(&cast.receiver, "cast shadow receiver")?,
                offset: cast.offset,
            }),
            None => None,
        };
        let face_skin = match &profile.face {
            Some(face) => {
                let face_material = material_id(&face.material, "face")?;
                let texture = model.materials[usize::from(face_material)].texture;
                face.skin_sample.zip(texture).map(|(sample, index)| {
                    model.textures[index].sample(Vec2::new(sample[0], sample[1]), 0.0)
                })
            }
            None => None,
        };
        let eyes_through = match profile
            .face
            .as_ref()
            .and_then(|face| face.eyes_through.as_ref())
        {
            Some(eyes) => Some(EyesThroughBinding {
                material: material_id(&eyes.material, "eyes-through")?,
                opacity: eyes.opacity.clamp(0.0, 1.0),
                skin: face_skin.unwrap_or([1.0, 1.0, 1.0]),
            }),
            None => None,
        };

        let head = match &profile.head {
            Some(head) => {
                let node = model
                    .node_index(&head.joint)
                    .with_context(|| format!("head joint {:?} does not exist", head.joint))?;
                let joint = model
                    .joints
                    .iter()
                    .position(|joint| *joint == node)
                    .with_context(|| {
                        format!("head joint {:?} is not part of the skin", head.joint)
                    })?;
                Some(HeadBinding {
                    joint,
                    center: Vec3::from_array(head.center),
                })
            }
            None => None,
        };

        let patches = classify_patches(&model, &config)?;
        let smooth_normals = model
            .meshes
            .iter()
            .map(|mesh| smooth_normals(mesh, model.height * WELD_DISTANCE))
            .collect();

        let mut rest_pose = Pose::bind(&model);
        for step in &profile.rest_pose {
            let node = model
                .node_index(&step.joint)
                .with_context(|| format!("rest pose joint {:?} does not exist", step.joint))?;
            rest_pose.rotate_in_model_space(
                &model,
                node,
                Vec3::from_array(step.axis),
                step.degrees.to_radians(),
            );
        }

        let light = LightLevels {
            intensity: profile.light.intensity,
            ambient: profile.light.ambient,
        };
        let skin = match (&profile.skin, face_skin) {
            (Some(skin), Some(color)) => Some(SkinParams {
                color,
                shade_color: math::srgb_color_to_linear(skin.shade_color),
                shade_saturation: skin.shade_saturation,
                tolerance: skin.tolerance,
            }),
            (Some(_), None) => {
                bail!("skin shading needs a face material with a texture to take skin colour from")
            }
            (None, _) => None,
        };
        let palette = build_palette(&model, &shade_styles, light, skin.as_ref());

        Ok(Self {
            model,
            config,
            palette,
            folder: PathBuf::from("."),
            styles,
            shade_styles,
            patches,
            smooth_normals,
            cast_shadow,
            face_skin,
            skin,
            eyes_through,
            head,
            rest_pose,
            fallback_texture: Texture::solid([1.0, 1.0, 1.0]),
        })
    }

    /// The resting pose (the model's own pose when the friend file sets none).
    pub fn rest_pose(&self) -> Pose {
        self.rest_pose.clone()
    }

    /// The view the character is drawn in.
    pub fn framing(&self) -> Framing {
        self.config.model.framing
    }
}

fn classify_patches(model: &Model, config: &CharacterConfig) -> Result<Vec<Vec<u8>>> {
    let profile = &config.model;
    let face_material = match &profile.face {
        Some(face) => Some(
            model
                .material_index(&face.material)
                .with_context(|| format!("face material {:?} does not exist", face.material))?,
        ),
        None => None,
    };
    let mut patches = Vec::with_capacity(model.meshes.len());
    for mesh in &model.meshes {
        let mut kinds = vec![PATCH_NONE; mesh.indices.len() / 3];
        if let Some(face) = &profile.face
            && face_material == Some(mesh.material)
        {
            for (kind, triangle) in kinds.iter_mut().zip(mesh.indices.as_chunks::<3>().0) {
                let inside = |patch: &config::FacePatch| {
                    triangle.iter().all(|index| {
                        let uv = mesh.uvs[*index as usize];
                        patch.contains(uv.x, uv.y)
                    })
                };
                if inside(&face.eyes) {
                    *kind = PATCH_EYES;
                } else if inside(&face.mouth) {
                    *kind = PATCH_MOUTH;
                }
            }
        }
        patches.push(kinds);
    }
    Ok(patches)
}

/// Normals averaged over all vertices of a mesh that share a position.
fn smooth_normals(mesh: &glb::Mesh, weld_distance: f32) -> Vec<Vec3> {
    let key = |position: Vec3| {
        let quantize = |value: f32| (value / weld_distance).round() as i64;
        (
            quantize(position.x),
            quantize(position.y),
            quantize(position.z),
        )
    };
    let mut sums: HashMap<(i64, i64, i64), Vec3> = HashMap::new();
    for (position, normal) in mesh.positions.iter().zip(&mesh.normals) {
        let sum = sums.entry(key(*position)).or_insert(Vec3::ZERO);
        *sum = *sum + *normal;
    }
    mesh.positions
        .iter()
        .zip(&mesh.normals)
        .map(|(position, normal)| {
            let smoothed = sums.get(&key(*position)).copied().unwrap_or(*normal);
            if smoothed.length() > 1e-4 {
                smoothed.normalized()
            } else {
                *normal
            }
        })
        .collect()
}

/// Collect the colours each material can show (lit, shaded, outlined) into a palette.
fn build_palette(
    model: &Model,
    styles: &[ShadeStyle],
    light: LightLevels,
    skin: Option<&SkinParams>,
) -> Palette {
    let mut builder = PaletteBuilder::default();
    let fallback = Texture::solid([1.0, 1.0, 1.0]);
    let mut add = |color: [f32; 3], weight: f32| {
        builder.add(
            [
                math::linear_to_srgb(color[0]),
                math::linear_to_srgb(color[1]),
                math::linear_to_srgb(color[2]),
            ],
            weight,
        );
    };
    let mut seen = vec![false; model.materials.len()];
    for mesh in &model.meshes {
        if std::mem::replace(&mut seen[mesh.material], true) {
            continue;
        }
        let material = &model.materials[mesh.material];
        let style = &styles[mesh.material];
        let texture = material
            .texture
            .map_or(&fallback, |index| &model.textures[index]);
        // One level down from full size is closer to what reaches the screen
        // and a quarter of the work.
        let level = 1.min(texture.level_count() - 1);
        for texel in texture.level_texels(level) {
            let base = [
                texel[0] * material.base_color[0],
                texel[1] * material.base_color[1],
                texel[2] * material.base_color[2],
            ];
            let lit = style.surface_color(base, 1.0, 0.0, light);
            let shade = style.surface_color_with_skin(base, style.min_light, 0.0, light, skin);
            let cast = style.surface_color_with_skin(base, 0.0, 0.0, light, skin);
            let outline = style.outline_color(base, light);
            add(lit, 1.0);
            add(shade, 1.0);
            add(outline, 0.5);
            add(cast, 0.5);
            if style.shade2_step > -1.0 {
                add(
                    style.surface_color_with_skin(base, 0.0, 1.0, light, skin),
                    0.5,
                );
            }
            if style.rim_color != [0.0; 3] {
                add(
                    [
                        lit[0] + style.rim_color[0],
                        lit[1] + style.rim_color[1],
                        lit[2] + style.rim_color[2],
                    ],
                    0.25,
                );
            }
            // Anti-aliased edges blend the outline into the surface and into
            // whatever lies behind the character.
            for step in [0.33, 0.66] {
                add(
                    [
                        outline[0] + (lit[0] - outline[0]) * step,
                        outline[1] + (lit[1] - outline[1]) * step,
                        outline[2] + (lit[2] - outline[2]) * step,
                    ],
                    0.25,
                );
                add(
                    [outline[0] * step, outline[1] * step, outline[2] * step],
                    0.1,
                );
            }
        }
    }
    builder.build(palette::MAX_COLORS)
}

/// Which eye and mouth drawings to show, by the names the friend file gives them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FaceState {
    pub eyes: String,
    pub mouth: String,
}

/// An orbiting camera aimed at a point on the character.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub target: Vec3,
    /// World height visible at the target's distance.
    pub view_height: f32,
    /// Rotation about the vertical axis, in radians. Zero looks at the character's front.
    pub yaw: f32,
    /// Elevation in radians; positive looks down from above.
    pub pitch: f32,
    /// Vertical field of view in radians. Narrow values flatten perspective.
    pub fov_y: f32,
}

impl Camera {
    pub fn from_framing(framing: &Framing) -> Self {
        Self {
            target: Vec3::from_array(framing.center),
            view_height: framing.height,
            yaw: 0.0,
            pitch: framing.pitch.to_radians(),
            fov_y: DEFAULT_FOV_DEGREES.to_radians(),
        }
    }

    fn distance(&self) -> f32 {
        (self.view_height * 0.5) / (self.fov_y * 0.5).tan()
    }

    /// Where the camera is, in model space.
    pub fn eye(&self) -> Vec3 {
        let distance = self.distance();
        self.target
            + Vec3::new(
                self.yaw.sin() * self.pitch.cos(),
                self.pitch.sin(),
                self.yaw.cos() * self.pitch.cos(),
            ) * distance
    }

    fn view_matrix(&self) -> Mat4 {
        Mat4::look_at(self.eye(), self.target, Vec3::new(0.0, 1.0, 0.0))
    }
}

/// One rendered image.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    /// Full-colour sRGB pixels, four bytes each. Alpha is the fraction of the
    /// pixel the character covers, so silhouette edges are anti-aliased.
    pub rgba: Vec<u8>,
    /// The same pixels as palette indices; [`TRANSPARENT`] where nothing is drawn.
    /// Sixel has no partial transparency, so edge pixels are blended against
    /// the renderer's background colour when one is set.
    pub indices: Vec<u8>,
}

impl Frame {
    /// The frame as it will appear once limited to the palette.
    pub fn quantized_rgba(&self, palette: &Palette) -> Vec<u8> {
        let colors = palette.colors();
        let mut out = Vec::with_capacity(self.indices.len() * 4);
        for index in &self.indices {
            match colors.get(usize::from(*index)) {
                Some(color) if *index != TRANSPARENT => {
                    out.extend_from_slice(&[color[0], color[1], color[2], 255]);
                }
                _ => out.extend_from_slice(&[0, 0, 0, 0]),
            }
        }
        out
    }

    pub fn to_sixel(&self, palette: &Palette) -> Vec<u8> {
        sixel::encode(self.width, self.height, &self.indices, palette.colors())
    }
}

/// Reusable render state for one output size.
pub struct Renderer {
    width: usize,
    height: usize,
    supersample: usize,
    buffer: GBuffer,
    eyes_layer: GBuffer,
    background: Option<[u8; 3]>,
    color: Vec<[f32; 3]>,
    world: Vec<Mat4>,
    joints: Vec<Mat4>,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    projected: Vec<Vertex>,
    shell: Vec<Vertex>,
    frame: Frame,
}

impl Renderer {
    pub fn new(width: usize, height: usize) -> Self {
        Self::with_supersample(width, height, DEFAULT_SUPERSAMPLE)
    }

    /// `supersample` is the number of buffer pixels per output pixel along each axis.
    pub fn with_supersample(width: usize, height: usize, supersample: usize) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let supersample = supersample.clamp(1, 4);
        Self {
            width,
            height,
            supersample,
            buffer: GBuffer::new(width * supersample, height * supersample),
            eyes_layer: GBuffer::new(width * supersample, height * supersample),
            background: None,
            color: Vec::new(),
            world: Vec::new(),
            joints: Vec::new(),
            positions: Vec::new(),
            normals: Vec::new(),
            projected: Vec::new(),
            shell: Vec::new(),
            frame: Frame::default(),
        }
    }

    /// Colour the terminal shows behind the image. Indexed (sixel) frames blend
    /// their edge pixels toward it, which smooths the silhouette. Without it,
    /// edge pixels are either kept at full colour or dropped.
    pub fn set_background(&mut self, background: Option<[u8; 3]>) {
        self.background = background;
    }

    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Geometry buffers of the most recent frame, for debugging.
    pub fn buffers(&self) -> &GBuffer {
        &self.buffer
    }

    pub fn render(
        &mut self,
        character: &Character,
        pose: &Pose,
        face: &FaceState,
        camera: &Camera,
    ) -> &Frame {
        let model = &character.model;
        pose.world_matrices(model, &mut self.world);
        skeleton::joint_matrices(model, &self.world, &mut self.joints);

        let view = camera.view_matrix();
        let buffer_width = self.buffer.width as f32;
        let buffer_height = self.buffer.height as f32;
        let focal = (buffer_height * 0.5) / (camera.fov_y * 0.5).tan();
        let center_x = buffer_width * 0.5;
        let center_y = buffer_height * 0.5;

        let head_center = character.head.as_ref().and_then(|head| {
            self.joints
                .get(head.joint)
                .map(|matrix| matrix.transform_point(head.center))
        });
        let (eyes_offset, mouth_offset) = face_offsets(&character.config, face);
        let near_plane = model.height * NEAR_PLANE;

        self.buffer.clear();
        self.eyes_layer.clear();
        let draw_eyes_layer = character.eyes_through.is_some();
        for (mesh_index, mesh) in model.meshes.iter().enumerate() {
            let material = &model.materials[mesh.material];
            let style = &character.styles[mesh.material];
            let texture = material
                .texture
                .map_or(&character.fallback_texture, |index| &model.textures[index]);

            skeleton::skin_mesh(mesh, &self.joints, &mut self.positions, &mut self.normals);

            // Outline width in buffer pixels: a fraction of the frame height.
            let outline_pixels = if style.outline_width > 0.0 {
                (style.outline_width * buffer_height)
                    .max(MIN_OUTLINE_PIXELS * self.supersample as f32)
            } else {
                0.0
            };
            let smooth = &character.smooth_normals[mesh_index];
            self.projected.clear();
            self.shell.clear();
            for (vertex, position) in self.positions.iter().enumerate() {
                let mut normal = self.normals[vertex];
                if style.sphere_normals > 0.0
                    && let Some(center) = head_center
                {
                    let radial = (*position - center).normalized();
                    normal = normal.lerp(radial, style.sphere_normals).normalized();
                }
                let in_view = view.transform_point(*position);
                let distance = -in_view.z;
                let inv_w = if distance > near_plane {
                    1.0 / distance
                } else {
                    0.0
                };
                let projected = Vertex {
                    x: center_x + in_view.x * focal * inv_w,
                    y: center_y - in_view.y * focal * inv_w,
                    inv_w,
                    normal: view.transform_vector(normal),
                    uv: mesh.uvs[vertex],
                };
                self.projected.push(projected);

                if outline_pixels > 0.0 {
                    // Push the vertex outward on screen along its smoothed
                    // normal. The push fades out where the surface faces the
                    // camera, so shells only grow at silhouettes.
                    let smooth_normal = skin_normal(mesh, &self.joints, vertex, smooth[vertex]);
                    let outward = view.transform_vector(smooth_normal).normalized();
                    let planar = (outward.x * outward.x + outward.y * outward.y).sqrt();
                    let mut shell = projected;
                    if planar > 1e-5 {
                        let push = outline_pixels
                            * math::linearstep(0.0, OUTLINE_FACING_FADE, 1.0 - outward.z.abs())
                            / planar;
                        shell.x += outward.x * push;
                        shell.y -= outward.y * push;
                    }
                    self.shell.push(shell);
                }
            }

            let cull = if style.double_sided {
                Cull::None
            } else {
                Cull::Back
            };
            let patches = &character.patches[mesh_index];
            for (triangle, indices) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
                let corners = [
                    indices[0] as usize,
                    indices[1] as usize,
                    indices[2] as usize,
                ];
                let v0 = &self.projected[corners[0]];
                let v1 = &self.projected[corners[1]];
                let v2 = &self.projected[corners[2]];
                if v0.inv_w <= 0.0 || v1.inv_w <= 0.0 || v2.inv_w <= 0.0 {
                    continue;
                }
                let patch = patches[triangle];
                let (uv_offset, flags) = match patch {
                    PATCH_EYES => (eyes_offset, FLAG_UNLIT),
                    PATCH_MOUTH => (mouth_offset, FLAG_UNLIT),
                    _ => (Vec2::new(0.0, 0.0), 0),
                };
                let surface = Surface {
                    texture,
                    tint: material.base_color,
                    uv_offset,
                    material: mesh.material as u8,
                    flags,
                    cull,
                    depth_bias: 0.0,
                };
                self.buffer.draw_triangle(v0, v1, v2, &surface);
                if patch == PATCH_EYES && draw_eyes_layer {
                    self.eyes_layer.draw_triangle(v0, v1, v2, &surface);
                }

                // Eye and mouth drawings are decals on the face; they get no shell.
                if outline_pixels > 0.0 && patch == PATCH_NONE {
                    let shell = Surface {
                        flags: FLAG_OUTLINE,
                        cull: Cull::Front,
                        depth_bias: style.outline_z_offset,
                        ..surface
                    };
                    self.buffer.draw_triangle(
                        &self.shell[corners[0]],
                        &self.shell[corners[1]],
                        &self.shell[corners[2]],
                        &shell,
                    );
                }
            }
        }

        let light = character.config.model.light;
        let params = ShadeParams {
            height: model.height,
            styles: &character.shade_styles,
            light_direction: Vec3::from_array(light.direction).normalized(),
            light: LightLevels {
                intensity: light.intensity,
                ambient: light.ambient,
            },
            // A shadow's reach is given in model units; shading wants it as a
            // fraction of the frame height.
            cast_shadow: character.cast_shadow.map(|cast| CastShadowParams {
                offset: cast.offset / camera.view_height,
                ..cast
            }),
            self_shadow: character
                .config
                .model
                .self_shadow
                .map(|shadow| SelfShadowParams {
                    offset: shadow.offset / camera.view_height,
                    gap: shadow.gap,
                }),
            skin: character.skin,
            decal_skin: character.face_skin,
            eyes_through: character
                .eyes_through
                .as_ref()
                .map(|eyes| EyesThroughParams {
                    layer: &self.eyes_layer,
                    through: eyes.material,
                    opacity: eyes.opacity,
                    skin: eyes.skin,
                }),
        };
        toon::shade(&self.buffer, &params, &mut self.color);
        let (width, height) = toon::resolve(
            &self.buffer,
            &self.color,
            self.supersample,
            &mut self.frame.rgba,
        );
        self.frame.width = width;
        self.frame.height = height;

        let background = self.background;
        self.frame.indices.clear();
        self.frame
            .indices
            .extend(self.frame.rgba.as_chunks::<4>().0.iter().map(|pixel| {
                let alpha = pixel[3];
                match background {
                    Some(background) if alpha >= INDEXED_ALPHA_CUTOFF => {
                        let blend = |channel: usize| {
                            let over = u32::from(pixel[channel]) * u32::from(alpha);
                            let under = u32::from(background[channel]) * u32::from(255 - alpha);
                            ((over + under + 127) / 255) as u8
                        };
                        character.palette.index_of([blend(0), blend(1), blend(2)])
                    }
                    None if alpha >= 128 => {
                        character.palette.index_of([pixel[0], pixel[1], pixel[2]])
                    }
                    _ => TRANSPARENT,
                }
            }));
        &self.frame
    }
}

/// Pose a bind-space normal with the same joint blend as its vertex.
fn skin_normal(mesh: &glb::Mesh, joints: &[Mat4], vertex: usize, normal: Vec3) -> Vec3 {
    if mesh.joints.is_empty() {
        return normal;
    }
    let mut blended = Vec3::ZERO;
    for slot in 0..4 {
        let weight = mesh.weights[vertex][slot];
        if weight > 0.0 {
            let matrix = &joints[mesh.joints[vertex][slot] as usize];
            blended = blended + matrix.transform_vector(normal) * weight;
        }
    }
    blended.normalized()
}

/// Texture-coordinate shifts that select the requested eye and mouth drawings.
fn face_offsets(config: &CharacterConfig, face: &FaceState) -> (Vec2, Vec2) {
    let Some(config) = &config.model.face else {
        return (Vec2::new(0.0, 0.0), Vec2::new(0.0, 0.0));
    };
    let offset = |cell: [i32; 2]| {
        Vec2::new(
            cell[0] as f32 * config.cell[0],
            cell[1] as f32 * config.cell[1],
        )
    };
    (
        offset(config.eyes.cell(&face.eyes)),
        offset(config.mouth.cell(&face.mouth)),
    )
}

#[cfg(test)]
mod tests;
