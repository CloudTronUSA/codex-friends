//! Loader for the subset of binary glTF 2.0 that skinned character models use.
//!
//! Supported: one embedded binary buffer, triangle-list primitives with
//! positions, normals, one UV set and up to four joint influences, base-colour
//! textures embedded as PNG, and one skin. Anything else is reported as an
//! error rather than silently skipped, because a partially loaded character
//! renders as a confusing picture instead of a clear failure.

use std::collections::HashMap;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde::Deserialize;

use crate::math::Mat4;
use crate::math::Quat;
use crate::math::Vec2;
use crate::math::Vec3;
use crate::texture::Texture;

const GLB_MAGIC: &[u8; 4] = b"glTF";
const CHUNK_JSON: &[u8; 4] = b"JSON";
const CHUNK_BIN: &[u8; 4] = b"BIN\0";
const MODE_TRIANGLES: u32 = 4;

const COMPONENT_U8: u32 = 5121;
const COMPONENT_U16: u32 = 5123;
const COMPONENT_U32: u32 = 5125;
const COMPONENT_F32: u32 = 5126;

/// Local transform of a node relative to its parent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Transform {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_trs(self.translation, self.rotation, self.scale)
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub rest: Transform,
}

/// One drawable primitive with its skinning data, in bind pose.
#[derive(Clone, Debug)]
pub struct Mesh {
    pub name: String,
    pub material: usize,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    /// Indices into `Model::joints`.
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub texture: Option<usize>,
    pub base_color: [f32; 3],
    pub double_sided: bool,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub nodes: Vec<Node>,
    /// Node indices ordered so that every parent precedes its children.
    pub node_order: Vec<usize>,
    /// Node index of each skin joint.
    pub joints: Vec<usize>,
    pub inverse_bind: Vec<Mat4>,
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    /// How tall the model stands as built, in its own units. Nothing here
    /// assumes a unit: every length this crate brings of its own is a share
    /// of this height.
    pub height: f32,
}

impl Default for Model {
    /// A model with nothing in it, one unit tall.
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            node_order: Vec::new(),
            joints: Vec::new(),
            inverse_bind: Vec::new(),
            meshes: Vec::new(),
            materials: Vec::new(),
            textures: Vec::new(),
            height: 1.0,
        }
    }
}

impl Model {
    pub fn from_glb_bytes(bytes: &[u8]) -> Result<Self> {
        let (json, bin) = split_glb(bytes)?;
        let doc: Document = serde_json::from_slice(json).context("parse glTF JSON chunk")?;
        let reader = Reader { doc: &doc, bin };

        let nodes = build_nodes(&doc)?;
        let node_order = topological_order(&nodes)?;
        let (joints, inverse_bind) = build_skin(&doc, &reader, nodes.len())?;
        let textures = build_textures(&doc, bin)?;
        let materials = build_materials(&doc, textures.len())?;
        let meshes = build_meshes(&doc, &reader, joints.len(), materials.len())?;

        let height = standing_height(&meshes);
        Ok(Self {
            nodes,
            node_order,
            joints,
            inverse_bind,
            meshes,
            materials,
            textures,
            height,
        })
    }

    pub fn node_index(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|node| node.name == name)
    }

    pub fn material_index(&self, name: &str) -> Option<usize> {
        self.materials
            .iter()
            .position(|material| material.name == name)
    }

    pub fn triangle_count(&self) -> usize {
        self.meshes.iter().map(|mesh| mesh.indices.len() / 3).sum()
    }
}

fn split_glb(bytes: &[u8]) -> Result<(&[u8], &[u8])> {
    if bytes.len() < 12 || &bytes[0..4] != GLB_MAGIC {
        bail!("not a binary glTF file (missing glTF magic)");
    }
    let version = read_u32(bytes, 4)?;
    if version != 2 {
        bail!("unsupported glTF container version {version}; expected 2");
    }
    let declared = read_u32(bytes, 8)? as usize;
    if declared > bytes.len() {
        bail!(
            "glTF file is truncated: header declares {declared} bytes, got {}",
            bytes.len()
        );
    }

    let mut json = None;
    let mut bin = None;
    let mut offset = 12;
    while offset + 8 <= declared {
        let length = read_u32(bytes, offset)? as usize;
        let kind = &bytes[offset + 4..offset + 8];
        let start = offset + 8;
        let end = start
            .checked_add(length)
            .filter(|end| *end <= declared)
            .context("glTF chunk extends past the end of the file")?;
        if kind == CHUNK_JSON && json.is_none() {
            json = Some(&bytes[start..end]);
        } else if kind == CHUNK_BIN && bin.is_none() {
            bin = Some(&bytes[start..end]);
        }
        offset = end;
    }

    let json = json.context("glTF file has no JSON chunk")?;
    let bin = bin.context("glTF file has no embedded binary chunk")?;
    Ok((json, bin))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .context("unexpected end of glTF data")?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Document {
    #[serde(default)]
    accessors: Vec<AccessorDef>,
    #[serde(default)]
    buffer_views: Vec<BufferViewDef>,
    #[serde(default)]
    nodes: Vec<NodeDef>,
    #[serde(default)]
    meshes: Vec<MeshDef>,
    #[serde(default)]
    materials: Vec<MaterialDef>,
    #[serde(default)]
    textures: Vec<TextureDef>,
    #[serde(default)]
    images: Vec<ImageDef>,
    #[serde(default)]
    skins: Vec<SkinDef>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AccessorDef {
    buffer_view: Option<usize>,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    normalized: bool,
    sparse: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BufferViewDef {
    #[serde(default)]
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Deserialize)]
struct NodeDef {
    name: Option<String>,
    #[serde(default)]
    children: Vec<usize>,
    translation: Option<[f32; 3]>,
    rotation: Option<[f32; 4]>,
    scale: Option<[f32; 3]>,
    matrix: Option<[f32; 16]>,
}

#[derive(Deserialize)]
struct MeshDef {
    name: Option<String>,
    primitives: Vec<PrimitiveDef>,
}

#[derive(Deserialize)]
struct PrimitiveDef {
    attributes: HashMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
    mode: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MaterialDef {
    name: Option<String>,
    pbr_metallic_roughness: Option<PbrDef>,
    #[serde(default)]
    double_sided: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PbrDef {
    base_color_factor: Option<[f32; 4]>,
    base_color_texture: Option<TextureRefDef>,
}

#[derive(Deserialize)]
struct TextureRefDef {
    index: usize,
}

#[derive(Deserialize)]
struct TextureDef {
    source: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImageDef {
    buffer_view: Option<usize>,
    uri: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SkinDef {
    joints: Vec<usize>,
    inverse_bind_matrices: Option<usize>,
}

struct Reader<'a> {
    doc: &'a Document,
    bin: &'a [u8],
}

impl Reader<'_> {
    /// Read an accessor as rows of `components` floats, converting normalized integers.
    fn floats(&self, accessor: usize, components: usize) -> Result<Vec<f32>> {
        let layout = self.layout(accessor, components)?;
        let mut out = Vec::with_capacity(layout.count * components);
        for row in 0..layout.count {
            let base = layout.offset + row * layout.stride;
            for component in 0..components {
                let at = base + component * layout.component_size;
                let value = match layout.component_type {
                    COMPONENT_F32 => f32::from_le_bytes(self.array(at)?),
                    COMPONENT_U8 if layout.normalized => f32::from(self.byte(at)?) / 255.0,
                    COMPONENT_U16 if layout.normalized => {
                        f32::from(u16::from_le_bytes(self.array(at)?)) / 65535.0
                    }
                    other => bail!(
                        "accessor {accessor} has component type {other}, which is not readable as floats"
                    ),
                };
                out.push(value);
            }
        }
        Ok(out)
    }

    /// Read an accessor as rows of `components` unsigned integers.
    fn uints(&self, accessor: usize, components: usize) -> Result<Vec<u32>> {
        let layout = self.layout(accessor, components)?;
        let mut out = Vec::with_capacity(layout.count * components);
        for row in 0..layout.count {
            let base = layout.offset + row * layout.stride;
            for component in 0..components {
                let at = base + component * layout.component_size;
                let value = match layout.component_type {
                    COMPONENT_U8 => u32::from(self.byte(at)?),
                    COMPONENT_U16 => u32::from(u16::from_le_bytes(self.array(at)?)),
                    COMPONENT_U32 => u32::from_le_bytes(self.array(at)?),
                    other => bail!(
                        "accessor {accessor} has component type {other}, which is not readable as integers"
                    ),
                };
                out.push(value);
            }
        }
        Ok(out)
    }

    fn layout(&self, accessor: usize, components: usize) -> Result<Layout> {
        let def = self
            .doc
            .accessors
            .get(accessor)
            .with_context(|| format!("accessor {accessor} does not exist"))?;
        if def.sparse.is_some() {
            bail!("accessor {accessor} is sparse, which is not supported");
        }
        let expected_kind = match components {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            4 => "VEC4",
            16 => "MAT4",
            other => bail!("unsupported accessor width {other}"),
        };
        if def.kind != expected_kind {
            bail!(
                "accessor {accessor} has type {}, expected {expected_kind}",
                def.kind
            );
        }
        let component_size = match def.component_type {
            COMPONENT_U8 => 1,
            COMPONENT_U16 => 2,
            COMPONENT_U32 | COMPONENT_F32 => 4,
            other => bail!("accessor {accessor} has unsupported component type {other}"),
        };
        let view_index = def
            .buffer_view
            .with_context(|| format!("accessor {accessor} has no buffer view"))?;
        let view = self
            .doc
            .buffer_views
            .get(view_index)
            .with_context(|| format!("buffer view {view_index} does not exist"))?;
        if view.buffer != 0 {
            bail!("buffer view {view_index} refers to an external buffer, which is not supported");
        }
        let row_size = component_size * components;
        let stride = view.byte_stride.unwrap_or(row_size);
        if stride < row_size {
            bail!("buffer view {view_index} has stride {stride} smaller than its rows");
        }
        let offset = view.byte_offset + def.byte_offset;
        if def.count > 0 {
            let last = offset + (def.count - 1) * stride + row_size;
            if last > view.byte_offset + view.byte_length || last > self.bin.len() {
                bail!("accessor {accessor} reads past the end of its buffer view");
            }
        }
        Ok(Layout {
            offset,
            stride,
            count: def.count,
            component_type: def.component_type,
            component_size,
            normalized: def.normalized,
        })
    }

    fn byte(&self, at: usize) -> Result<u8> {
        self.bin
            .get(at)
            .copied()
            .context("accessor reads past the end of the binary chunk")
    }

    fn array<const N: usize>(&self, at: usize) -> Result<[u8; N]> {
        let slice = self
            .bin
            .get(at..at + N)
            .context("accessor reads past the end of the binary chunk")?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }
}

struct Layout {
    offset: usize,
    stride: usize,
    count: usize,
    component_type: u32,
    component_size: usize,
    normalized: bool,
}

fn build_nodes(doc: &Document) -> Result<Vec<Node>> {
    let mut nodes = Vec::with_capacity(doc.nodes.len());
    for (index, def) in doc.nodes.iter().enumerate() {
        if def.matrix.is_some() {
            bail!("node {index} uses a matrix transform, which is not supported");
        }
        nodes.push(Node {
            name: def.name.clone().unwrap_or_else(|| format!("node_{index}")),
            parent: None,
            children: def.children.clone(),
            rest: Transform {
                translation: def.translation.map_or(Vec3::ZERO, Vec3::from_array),
                rotation: def
                    .rotation
                    .map_or(Quat::IDENTITY, |r| Quat::from_array(r).normalized()),
                scale: def.scale.map_or(Vec3::ONE, Vec3::from_array),
            },
        });
    }

    for index in 0..nodes.len() {
        for child in nodes[index].children.clone() {
            let node = nodes
                .get_mut(child)
                .with_context(|| format!("node {index} lists missing child {child}"))?;
            if node.parent.is_some() {
                bail!("node {child} has more than one parent");
            }
            node.parent = Some(index);
        }
    }
    Ok(nodes)
}

fn topological_order(nodes: &[Node]) -> Result<Vec<usize>> {
    let mut order = Vec::with_capacity(nodes.len());
    let mut stack: Vec<usize> = (0..nodes.len())
        .rev()
        .filter(|index| nodes[*index].parent.is_none())
        .collect();
    while let Some(index) = stack.pop() {
        order.push(index);
        if order.len() > nodes.len() {
            bail!("node hierarchy contains a cycle");
        }
        stack.extend(nodes[index].children.iter().rev().copied());
    }
    if order.len() != nodes.len() {
        bail!("node hierarchy contains a cycle");
    }
    Ok(order)
}

fn build_skin(
    doc: &Document,
    reader: &Reader<'_>,
    node_count: usize,
) -> Result<(Vec<usize>, Vec<Mat4>)> {
    let Some(skin) = doc.skins.first() else {
        return Ok((Vec::new(), Vec::new()));
    };
    if doc.skins.len() > 1 {
        bail!("model has {} skins; only one is supported", doc.skins.len());
    }
    if let Some(bad) = skin.joints.iter().find(|joint| **joint >= node_count) {
        bail!("skin refers to missing node {bad}");
    }
    let inverse_bind = match skin.inverse_bind_matrices {
        Some(accessor) => {
            let values = reader.floats(accessor, 16)?;
            let matrices: Vec<Mat4> = values
                .as_chunks::<16>()
                .0
                .iter()
                .map(|chunk| {
                    let mut m = [0.0f32; 16];
                    m.copy_from_slice(chunk);
                    Mat4::from_cols_array(m)
                })
                .collect();
            if matrices.len() != skin.joints.len() {
                bail!(
                    "skin has {} joints but {} inverse bind matrices",
                    skin.joints.len(),
                    matrices.len()
                );
            }
            matrices
        }
        None => vec![Mat4::IDENTITY; skin.joints.len()],
    };
    Ok((skin.joints.clone(), inverse_bind))
}

fn build_textures(doc: &Document, bin: &[u8]) -> Result<Vec<Texture>> {
    let mut textures = Vec::with_capacity(doc.textures.len());
    for (index, def) in doc.textures.iter().enumerate() {
        let source = def
            .source
            .with_context(|| format!("texture {index} has no image source"))?;
        let image = doc
            .images
            .get(source)
            .with_context(|| format!("texture {index} refers to missing image {source}"))?;
        if image.uri.is_some() {
            bail!("image {source} is an external file, which is not supported");
        }
        let view_index = image
            .buffer_view
            .with_context(|| format!("image {source} has no embedded data"))?;
        let view = doc
            .buffer_views
            .get(view_index)
            .with_context(|| format!("buffer view {view_index} does not exist"))?;
        let data = bin
            .get(view.byte_offset..view.byte_offset + view.byte_length)
            .with_context(|| format!("image {source} extends past the binary chunk"))?;
        let decoded = image::load_from_memory(data)
            .with_context(|| format!("decode image {source}"))?
            .to_rgb8();
        textures.push(Texture::from_rgb8(
            decoded.width() as usize,
            decoded.height() as usize,
            decoded.as_raw(),
        )?);
    }
    Ok(textures)
}

fn build_materials(doc: &Document, texture_count: usize) -> Result<Vec<Material>> {
    let mut materials = Vec::with_capacity(doc.materials.len());
    for (index, def) in doc.materials.iter().enumerate() {
        let pbr = def.pbr_metallic_roughness.as_ref();
        let texture = pbr
            .and_then(|pbr| pbr.base_color_texture.as_ref())
            .map(|texture| texture.index);
        if let Some(texture) = texture
            && texture >= texture_count
        {
            bail!("material {index} refers to missing texture {texture}");
        }
        let factor = pbr
            .and_then(|pbr| pbr.base_color_factor)
            .unwrap_or([1.0, 1.0, 1.0, 1.0]);
        materials.push(Material {
            name: def
                .name
                .clone()
                .unwrap_or_else(|| format!("material_{index}")),
            texture,
            base_color: [factor[0], factor[1], factor[2]],
            double_sided: def.double_sided,
        });
    }
    Ok(materials)
}

/// The height of the model as built: how far its meshes reach along the
/// vertical axis. A model with nothing to draw counts as one unit tall, so
/// that lengths scaled by it stay finite.
fn standing_height(meshes: &[Mesh]) -> f32 {
    let (low, high) = meshes
        .iter()
        .flat_map(|mesh| &mesh.positions)
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), point| {
            (low.min(point.y), high.max(point.y))
        });
    if high > low { high - low } else { 1.0 }
}

fn build_meshes(
    doc: &Document,
    reader: &Reader<'_>,
    joint_count: usize,
    material_count: usize,
) -> Result<Vec<Mesh>> {
    let mut meshes = Vec::new();
    for (mesh_index, mesh) in doc.meshes.iter().enumerate() {
        let mesh_name = mesh
            .name
            .clone()
            .unwrap_or_else(|| format!("mesh_{mesh_index}"));
        for (primitive_index, primitive) in mesh.primitives.iter().enumerate() {
            let name = if mesh.primitives.len() == 1 {
                mesh_name.clone()
            } else {
                format!("{mesh_name}#{primitive_index}")
            };
            let built = build_primitive(reader, primitive, &name, joint_count, material_count)
                .with_context(|| format!("load mesh {name}"))?;
            meshes.push(built);
        }
    }
    Ok(meshes)
}

fn build_primitive(
    reader: &Reader<'_>,
    primitive: &PrimitiveDef,
    name: &str,
    joint_count: usize,
    material_count: usize,
) -> Result<Mesh> {
    if primitive.mode.unwrap_or(MODE_TRIANGLES) != MODE_TRIANGLES {
        bail!("only triangle lists are supported");
    }
    let material = primitive.material.context("primitive has no material")?;
    if material >= material_count {
        bail!("primitive refers to missing material {material}");
    }

    let attribute = |key: &str| {
        primitive
            .attributes
            .get(key)
            .copied()
            .with_context(|| format!("primitive has no {key} attribute"))
    };
    let positions: Vec<Vec3> = reader
        .floats(attribute("POSITION")?, 3)?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| Vec3::new(v[0], v[1], v[2]))
        .collect();
    let normals: Vec<Vec3> = reader
        .floats(attribute("NORMAL")?, 3)?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| Vec3::new(v[0], v[1], v[2]))
        .collect();
    let uvs: Vec<Vec2> = reader
        .floats(attribute("TEXCOORD_0")?, 2)?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| Vec2::new(v[0], v[1]))
        .collect();
    let vertex_count = positions.len();
    if normals.len() != vertex_count || uvs.len() != vertex_count {
        bail!("vertex attributes have different lengths");
    }

    let (joints, weights) = if joint_count == 0 {
        (Vec::new(), Vec::new())
    } else {
        let raw_joints = reader.uints(attribute("JOINTS_0")?, 4)?;
        let raw_weights = reader.floats(attribute("WEIGHTS_0")?, 4)?;
        if raw_joints.len() != vertex_count * 4 || raw_weights.len() != vertex_count * 4 {
            bail!("skinning attributes have different lengths than positions");
        }
        let mut joints = Vec::with_capacity(vertex_count);
        let mut weights = Vec::with_capacity(vertex_count);
        for (joint_row, weight_row) in raw_joints
            .as_chunks::<4>()
            .0
            .iter()
            .zip(raw_weights.as_chunks::<4>().0)
        {
            let mut joint = [0u16; 4];
            let mut weight = [0.0f32; 4];
            let mut total = 0.0;
            for slot in 0..4 {
                if weight_row[slot] <= 0.0 {
                    continue;
                }
                if joint_row[slot] as usize >= joint_count {
                    bail!("vertex refers to missing joint {}", joint_row[slot]);
                }
                joint[slot] = joint_row[slot] as u16;
                weight[slot] = weight_row[slot];
                total += weight_row[slot];
            }
            if total <= 0.0 {
                bail!("vertex has no joint influence");
            }
            for value in &mut weight {
                *value /= total;
            }
            joints.push(joint);
            weights.push(weight);
        }
        (joints, weights)
    };

    let indices = match primitive.indices {
        Some(accessor) => reader.uints(accessor, 1)?,
        None => (0..vertex_count as u32).collect(),
    };
    if indices.len() % 3 != 0 {
        bail!("index count {} is not a multiple of three", indices.len());
    }
    if let Some(bad) = indices
        .iter()
        .find(|index| **index as usize >= vertex_count)
    {
        bail!("index {bad} is out of range for {vertex_count} vertices");
    }

    Ok(Mesh {
        name: name.to_string(),
        material,
        positions,
        normals,
        uvs,
        joints,
        weights,
        indices,
    })
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::io::Cursor;

    use serde_json::json;

    /// Byte-level builder for small synthetic GLB files used in tests.
    #[derive(Default)]
    pub(crate) struct GlbBuilder {
        bin: Vec<u8>,
        views: Vec<serde_json::Value>,
        accessors: Vec<serde_json::Value>,
    }

    impl GlbBuilder {
        fn push_view(&mut self, bytes: &[u8]) -> usize {
            while !self.bin.len().is_multiple_of(4) {
                self.bin.push(0);
            }
            let offset = self.bin.len();
            self.bin.extend_from_slice(bytes);
            self.views
                .push(json!({"buffer": 0, "byteOffset": offset, "byteLength": bytes.len()}));
            self.views.len() - 1
        }

        pub(crate) fn floats(&mut self, kind: &str, components: usize, values: &[f32]) -> usize {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let view = self.push_view(&bytes);
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": values.len() / components,
                "type": kind,
            }));
            self.accessors.len() - 1
        }

        pub(crate) fn u16s(&mut self, kind: &str, components: usize, values: &[u16]) -> usize {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let view = self.push_view(&bytes);
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5123,
                "count": values.len() / components,
                "type": kind,
            }));
            self.accessors.len() - 1
        }

        pub(crate) fn u8s(&mut self, kind: &str, components: usize, values: &[u8]) -> usize {
            let view = self.push_view(values);
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5121,
                "count": values.len() / components,
                "type": kind,
            }));
            self.accessors.len() - 1
        }

        /// Embed a PNG made of `width * height` RGB pixels and return its buffer view.
        pub(crate) fn png(&mut self, width: u32, height: u32, rgb: &[u8]) -> usize {
            let image = image::RgbImage::from_raw(width, height, rgb.to_vec()).unwrap();
            let mut bytes = Vec::new();
            image::DynamicImage::ImageRgb8(image)
                .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
                .unwrap();
            self.push_view(&bytes)
        }

        /// Finish the file. `document` supplies every top-level key except
        /// `asset`, `buffers`, `bufferViews` and `accessors`.
        pub(crate) fn finish(self, mut document: serde_json::Value) -> Vec<u8> {
            let object = document.as_object_mut().unwrap();
            object.insert("asset".to_string(), json!({"version": "2.0"}));
            object.insert(
                "buffers".to_string(),
                json!([{"byteLength": self.bin.len()}]),
            );
            object.insert("bufferViews".to_string(), json!(self.views));
            object.insert("accessors".to_string(), json!(self.accessors));

            let mut json_bytes = serde_json::to_vec(&document).unwrap();
            while !json_bytes.len().is_multiple_of(4) {
                json_bytes.push(b' ');
            }
            let mut bin = self.bin;
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }

            let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(b"glTF");
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&(total as u32).to_le_bytes());
            out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(b"JSON");
            out.extend_from_slice(&json_bytes);
            out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
            out.extend_from_slice(b"BIN\0");
            out.extend_from_slice(&bin);
            out
        }
    }

    /// A unit quad in the XY plane facing +Z, textured with a 2x2 image, no skin.
    pub(crate) fn textured_quad_glb() -> Vec<u8> {
        let mut builder = GlbBuilder::default();
        let positions = builder.floats(
            "VEC3",
            3,
            &[
                -0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5, 0.0, -0.5, 0.5, 0.0,
            ],
        );
        let normals = builder.floats(
            "VEC3",
            3,
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        );
        let uvs = builder.floats("VEC2", 2, &[0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        let indices = builder.u16s("SCALAR", 1, &[0, 1, 2, 0, 2, 3]);
        let image = builder.png(2, 2, &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
        builder.finish(json!({
            "nodes": [{"name": "quad", "mesh": 0}],
            "meshes": [{"name": "Quad", "primitives": [{
                "attributes": {"POSITION": positions, "NORMAL": normals, "TEXCOORD_0": uvs},
                "indices": indices,
                "material": 0,
            }]}],
            "materials": [{"name": "Paint", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "textures": [{"source": 0}],
            "images": [{"bufferView": image, "mimeType": "image/png"}],
        }))
    }

    /// A vertical strip of two quads skinned to a two-joint chain along +Y.
    ///
    /// Joint 0 sits at the origin, joint 1 at `(0, 1, 0)`. Vertices at height 0
    /// follow joint 0, at height 2 follow joint 1, and at height 1 are split evenly.
    pub(crate) fn skinned_strip_glb() -> Vec<u8> {
        let mut builder = GlbBuilder::default();
        let positions = builder.floats(
            "VEC3",
            3,
            &[
                -0.5, 0.0, 0.0, 0.5, 0.0, 0.0, -0.5, 1.0, 0.0, 0.5, 1.0, 0.0, -0.5, 2.0, 0.0, 0.5,
                2.0, 0.0,
            ],
        );
        let normals = builder.floats("VEC3", 3, &[0.0, 0.0, 1.0].repeat(6));
        let uvs = builder.floats("VEC2", 2, &[0.5, 0.5].repeat(6));
        let joints = builder.u8s(
            "VEC4",
            4,
            &[
                0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
            ],
        );
        let weights = builder.floats(
            "VEC4",
            4,
            &[
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0,
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            ],
        );
        let indices = builder.u16s("SCALAR", 1, &[0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]);
        let inverse_bind = builder.floats(
            "MAT4",
            16,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0,
            ],
        );
        let image = builder.png(1, 1, &[200, 100, 50]);
        builder.finish(json!({
            "nodes": [
                {"name": "root", "children": [1]},
                {"name": "tip", "translation": [0.0, 1.0, 0.0]},
                {"name": "strip", "mesh": 0, "skin": 0},
            ],
            "meshes": [{"name": "Strip", "primitives": [{
                "attributes": {
                    "POSITION": positions,
                    "NORMAL": normals,
                    "TEXCOORD_0": uvs,
                    "JOINTS_0": joints,
                    "WEIGHTS_0": weights,
                },
                "indices": indices,
                "material": 0,
            }]}],
            "materials": [{"name": "Skin", "doubleSided": true, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "textures": [{"source": 0}],
            "images": [{"bufferView": image, "mimeType": "image/png"}],
            "skins": [{"joints": [0, 1], "inverseBindMatrices": inverse_bind}],
        }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::test_support::skinned_strip_glb;
    use super::test_support::textured_quad_glb;
    use super::*;

    #[test]
    fn loads_textured_quad() {
        let model = Model::from_glb_bytes(&textured_quad_glb()).unwrap();

        assert_eq!(model.meshes.len(), 1);
        let mesh = &model.meshes[0];
        assert_eq!(mesh.name, "Quad");
        assert_eq!(mesh.positions.len(), 4);
        assert_eq!(mesh.positions[2], Vec3::new(0.5, 0.5, 0.0));
        assert_eq!(mesh.uvs[0], Vec2::new(0.0, 1.0));
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
        assert!(mesh.joints.is_empty());
        assert_eq!(model.triangle_count(), 2);
        assert_eq!(model.materials[0].name, "Paint");
        assert_eq!(model.materials[0].texture, Some(0));
        assert_eq!(
            (model.textures[0].width(), model.textures[0].height()),
            (2, 2)
        );
        assert_eq!(model.textures[0].texel(0, 0, 0), [1.0, 0.0, 0.0]);
        assert_eq!(model.textures[0].texel(0, 1, 1), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn loads_skin_hierarchy_and_weights() {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();

        assert_eq!(model.joints, vec![0, 1]);
        assert_eq!(model.nodes[1].parent, Some(0));
        assert_eq!(model.nodes[1].rest.translation, Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(model.node_order, vec![0, 1, 2]);
        assert_eq!(
            model.inverse_bind[1].translation(),
            Vec3::new(0.0, -1.0, 0.0)
        );
        let mesh = &model.meshes[0];
        assert_eq!(mesh.joints[2], [0, 1, 0, 0]);
        assert_eq!(mesh.weights[2], [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(mesh.joints[4], [1, 0, 0, 0]);
        assert!(model.materials[0].double_sided);
        assert_eq!(model.node_index("tip"), Some(1));
        assert_eq!(model.material_index("Skin"), Some(0));
    }

    #[test]
    fn rejects_non_glb_input() {
        let err = Model::from_glb_bytes(b"not a model at all").unwrap_err();

        assert_eq!(
            err.to_string(),
            "not a binary glTF file (missing glTF magic)"
        );
    }

    #[test]
    fn rejects_truncated_file() {
        let mut bytes = textured_quad_glb();
        bytes.truncate(bytes.len() - 10);

        let err = Model::from_glb_bytes(&bytes).unwrap_err();

        assert!(err.to_string().starts_with("glTF file is truncated"));
    }

    #[test]
    fn rejects_out_of_range_index() {
        let mut builder = test_support::GlbBuilder::default();
        let positions = builder.floats("VEC3", 3, &[0.0; 9]);
        let normals = builder.floats("VEC3", 3, &[0.0; 9]);
        let uvs = builder.floats("VEC2", 2, &[0.0; 6]);
        let indices = builder.u16s("SCALAR", 1, &[0, 1, 7]);
        let bytes = builder.finish(serde_json::json!({
            "meshes": [{"name": "Bad", "primitives": [{
                "attributes": {"POSITION": positions, "NORMAL": normals, "TEXCOORD_0": uvs},
                "indices": indices,
                "material": 0,
            }]}],
            "materials": [{"name": "Plain"}],
        }));

        let err = Model::from_glb_bytes(&bytes).unwrap_err();

        assert_eq!(
            format!("{err:#}"),
            "load mesh Bad: index 7 is out of range for 3 vertices"
        );
    }
}
