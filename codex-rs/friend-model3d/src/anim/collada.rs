//! Reader for Collada (`.dae`) animation files as exported by Mixamo.
//!
//! Only what a skeletal animation needs is read: the joint hierarchy from the
//! scene, and per joint a list of key times with a 4x4 local transform at each.
//! The result is returned in the same in-memory form as a BVH recording.
//!
//! Mixamo skeletons have unrotated joints in their bind pose (a T-pose), just
//! as BVH skeletons do, so a joint's world rotation in a frame is also how far
//! it has turned from rest. Bone offsets are taken from the first key's
//! translations, which Mixamo keeps constant for every joint but the hips.

use std::collections::HashMap;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;

use super::bvh::Bvh;
use super::bvh::Channel;
use crate::math::Vec3;

/// Frame time given to recordings whose keys all share one instant.
const DEFAULT_FRAME_TIME: f32 = 1.0 / 30.0;

/// Read a Collada animation file.
pub fn parse(text: &str) -> Result<Bvh> {
    let document = read_document(text)?;
    if document.joints.is_empty() {
        bail!("Collada file has no joints in its scene");
    }

    // Keys per joint, as (times, row-major 4x4 matrices).
    let mut keys: HashMap<usize, (&[f32], &[f32])> = HashMap::new();
    for (target, sampler) in &document.channels {
        let Some(joint_id) = target.strip_suffix("/matrix") else {
            continue;
        };
        let Some(joint) = document
            .joints
            .iter()
            .position(|joint| joint.id == joint_id)
        else {
            continue;
        };
        let (input, output) = document
            .samplers
            .get(sampler)
            .with_context(|| format!("animation channel refers to missing sampler {sampler:?}"))?;
        let times = document
            .arrays
            .get(input)
            .with_context(|| format!("animation refers to missing source {input:?}"))?;
        let matrices = document
            .arrays
            .get(output)
            .with_context(|| format!("animation refers to missing source {output:?}"))?;
        if matrices.len() != times.len() * 16 {
            bail!(
                "joint {joint_id} has {} key times but {} matrix values",
                times.len(),
                matrices.len()
            );
        }
        keys.insert(joint, (times.as_slice(), matrices.as_slice()));
    }

    let (frame_count, frame_time) = {
        let Some((times, _)) = keys.values().max_by_key(|(times, _)| times.len()) else {
            bail!("Collada file has no joint animation");
        };
        if times.len() < 2 {
            bail!("Collada animation has fewer than two keys");
        }
        (
            times.len(),
            (times[times.len() - 1] - times[0]) / (times.len() - 1) as f32,
        )
    };
    // A held pose (such as a T-pose reference) has keys at one instant.
    let frame_time = if frame_time > 0.0 {
        frame_time
    } else {
        DEFAULT_FRAME_TIME
    };

    let mut joints = Vec::with_capacity(document.joints.len());
    for (index, joint) in document.joints.iter().enumerate() {
        let is_root = joint.parent.is_none();
        let first = match keys.get(&index) {
            Some((_, matrices)) => &matrices[0..16],
            None => joint.matrix.as_slice(),
        };
        let mut channels = Vec::new();
        if keys.contains_key(&index) {
            if is_root {
                channels.extend([Channel::PositionX, Channel::PositionY, Channel::PositionZ]);
            }
            channels.extend([Channel::RotationZ, Channel::RotationY, Channel::RotationX]);
        }
        joints.push((
            joint.name.clone(),
            joint.parent,
            // The root's position is animated, so it carries no fixed offset.
            if is_root && keys.contains_key(&index) {
                Vec3::ZERO
            } else {
                Vec3::new(first[3], first[7], first[11])
            },
            channels,
        ));
    }

    let mut values = Vec::new();
    for frame in 0..frame_count {
        for (index, joint) in document.joints.iter().enumerate() {
            let Some((times, matrices)) = keys.get(&index) else {
                continue;
            };
            // Joints with fewer keys than the longest hold their last one.
            let key = frame.min(times.len() - 1);
            let matrix = &matrices[key * 16..(key + 1) * 16];
            if joint.parent.is_none() {
                values.extend([matrix[3], matrix[7], matrix[11]]);
            }
            values.extend(euler_zyx_degrees(matrix));
        }
    }
    Bvh::from_parts(joints, frame_time, values)
}

/// Angles `[z, y, x]` in degrees such that `Rz * Ry * Rx` equals the rotation
/// part of a row-major 4x4 matrix.
fn euler_zyx_degrees(matrix: &[f32]) -> [f32; 3] {
    // Remove any scale so the rows are unit length.
    let row = |r: usize| Vec3::new(matrix[r * 4], matrix[r * 4 + 1], matrix[r * 4 + 2]);
    let scale = Vec3::new(
        Vec3::new(matrix[0], matrix[4], matrix[8]).length(),
        Vec3::new(matrix[1], matrix[5], matrix[9]).length(),
        Vec3::new(matrix[2], matrix[6], matrix[10]).length(),
    );
    let element = |r: usize, c: usize| {
        let divisor = [scale.x, scale.y, scale.z][c];
        if divisor > 1e-8 {
            [row(r).x, row(r).y, row(r).z][c] / divisor
        } else {
            0.0
        }
    };
    let sin_y = (-element(2, 0)).clamp(-1.0, 1.0);
    let y = sin_y.asin();
    let (z, x) = if sin_y.abs() < 0.999_99 {
        (
            element(1, 0).atan2(element(0, 0)),
            element(2, 1).atan2(element(2, 2)),
        )
    } else {
        // Pointing straight along the axis: only the sum of the other two
        // angles matters, so put it all in one.
        ((-element(0, 1)).atan2(element(1, 1)), 0.0)
    };
    [z.to_degrees(), y.to_degrees(), x.to_degrees()]
}

struct SceneJoint {
    id: String,
    name: String,
    parent: Option<usize>,
    /// Local transform written in the scene, row-major.
    matrix: Vec<f32>,
}

#[derive(Default)]
struct Document {
    joints: Vec<SceneJoint>,
    /// Number arrays inside the animation library, by the id of their source.
    arrays: HashMap<String, Vec<f32>>,
    /// Sampler id to the ids of its key-time and key-value sources.
    samplers: HashMap<String, (String, String)>,
    /// Animated target (such as `Hips/matrix`) and its sampler id.
    channels: Vec<(String, String)>,
}

/// Walk the file once, keeping the scene's joints and the animation library.
fn read_document(text: &str) -> Result<Document> {
    let mut document = Document::default();
    let mut in_animations = false;
    let mut in_scene = false;
    // For each open <node>, the joint it or its nearest joint ancestor is.
    let mut node_stack: Vec<Option<usize>> = Vec::new();
    let mut source_id: Option<String> = None;
    let mut sampler_id: Option<String> = None;
    let mut sampler_input: Option<String> = None;
    let mut sampler_output: Option<String> = None;
    // What the next text run should be stored as.
    let mut pending_array: Option<String> = None;
    let mut pending_matrix: Option<usize> = None;

    let strip = |reference: &str| reference.trim_start_matches('#').to_string();
    let mut saw_root = false;
    for token in Tokens::new(text) {
        match token? {
            Token::Open {
                name,
                attributes,
                self_closing,
            } => {
                let attribute = |key: &str| {
                    attributes
                        .iter()
                        .find(|(name, _)| *name == key)
                        .map(|(_, value)| *value)
                };
                match name {
                    "COLLADA" => saw_root = true,
                    "library_animations" => in_animations = !self_closing,
                    "library_visual_scenes" => in_scene = !self_closing,
                    "node" if in_scene => {
                        let parent = node_stack.last().copied().flatten();
                        let joint = if attribute("type") == Some("JOINT") {
                            let id = attribute("id").or(attribute("name")).unwrap_or_default();
                            document.joints.push(SceneJoint {
                                id: id.to_string(),
                                name: joint_name(attribute("name").unwrap_or(id)),
                                parent,
                                matrix: identity(),
                            });
                            Some(document.joints.len() - 1)
                        } else {
                            parent
                        };
                        if !self_closing {
                            node_stack.push(joint);
                        }
                    }
                    "matrix" if in_scene && !self_closing => {
                        // A matrix directly inside a joint node is its transform.
                        pending_matrix = node_stack.last().copied().flatten();
                    }
                    "source" if in_animations => source_id = attribute("id").map(str::to_string),
                    "float_array" if in_animations && !self_closing => {
                        pending_array.clone_from(&source_id);
                    }
                    "sampler" if in_animations => {
                        sampler_id = attribute("id").map(str::to_string);
                        sampler_input = None;
                        sampler_output = None;
                    }
                    "input" if in_animations && sampler_id.is_some() => {
                        match (attribute("semantic"), attribute("source")) {
                            (Some("INPUT"), Some(source)) => sampler_input = Some(strip(source)),
                            (Some("OUTPUT"), Some(source)) => sampler_output = Some(strip(source)),
                            _ => {}
                        }
                    }
                    "channel" if in_animations => {
                        if let (Some(source), Some(target)) =
                            (attribute("source"), attribute("target"))
                        {
                            document.channels.push((target.to_string(), strip(source)));
                        }
                    }
                    _ => {}
                }
            }
            Token::Close { name } => match name {
                "library_animations" => in_animations = false,
                "library_visual_scenes" => in_scene = false,
                "node" if in_scene => {
                    node_stack.pop();
                }
                "sampler" => {
                    if let (Some(id), Some(input), Some(output)) = (
                        sampler_id.take(),
                        sampler_input.take(),
                        sampler_output.take(),
                    ) {
                        document.samplers.insert(id, (input, output));
                    }
                }
                "float_array" => pending_array = None,
                "matrix" => pending_matrix = None,
                _ => {}
            },
            Token::Text(content) => {
                if let Some(id) = pending_array.take() {
                    document.arrays.insert(id, numbers(content)?);
                } else if let Some(joint) = pending_matrix.take() {
                    let matrix = numbers(content)?;
                    if matrix.len() == 16 {
                        document.joints[joint].matrix = matrix;
                    }
                }
            }
        }
    }
    if !saw_root {
        bail!("not a Collada file (missing COLLADA element)");
    }
    Ok(document)
}

/// Joint name without the namespace Mixamo puts in front of it.
fn joint_name(name: &str) -> String {
    let name = name.rsplit(':').next().unwrap_or(name);
    name.strip_prefix("mixamorig_").unwrap_or(name).to_string()
}

fn identity() -> Vec<f32> {
    vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn numbers(text: &str) -> Result<Vec<f32>> {
    text.split_whitespace()
        .map(|token| {
            token
                .parse::<f32>()
                .ok()
                .with_context(|| format!("expected a number in Collada data, got {token:?}"))
        })
        .collect()
}

enum Token<'a> {
    Open {
        name: &'a str,
        attributes: Vec<(&'a str, &'a str)>,
        self_closing: bool,
    },
    Close {
        name: &'a str,
    },
    Text(&'a str),
}

/// A minimal XML tokenizer: elements, attributes and text. Declarations,
/// comments and character references are skipped or passed through as-is,
/// which is enough for the numeric data read here.
struct Tokens<'a> {
    rest: &'a str,
}

impl<'a> Tokens<'a> {
    fn new(text: &'a str) -> Self {
        Self { rest: text }
    }
}

impl<'a> Iterator for Tokens<'a> {
    type Item = Result<Token<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.rest.is_empty() {
                return None;
            }
            if !self.rest.starts_with('<') {
                let end = self.rest.find('<').unwrap_or(self.rest.len());
                let (text, rest) = self.rest.split_at(end);
                self.rest = rest;
                if text.trim().is_empty() {
                    continue;
                }
                return Some(Ok(Token::Text(text)));
            }
            // Declarations and comments carry nothing needed here.
            for (open, close) in [("<?", "?>"), ("<!--", "-->"), ("<!", ">")] {
                if self.rest.starts_with(open) {
                    let Some(end) = self.rest.find(close) else {
                        self.rest = "";
                        return Some(Err(anyhow::anyhow!("unterminated {open} in XML")));
                    };
                    self.rest = &self.rest[end + close.len()..];
                    return self.next();
                }
            }
            // Find the end of the tag, ignoring '>' inside quoted values.
            let mut quote = None;
            let mut end = None;
            for (index, character) in self.rest.char_indices().skip(1) {
                match (quote, character) {
                    (None, '"' | '\'') => quote = Some(character),
                    (Some(open), close) if open == close => quote = None,
                    (None, '>') => {
                        end = Some(index);
                        break;
                    }
                    _ => {}
                }
            }
            let Some(end) = end else {
                self.rest = "";
                return Some(Err(anyhow::anyhow!("unterminated tag in XML")));
            };
            let tag = &self.rest[1..end];
            self.rest = &self.rest[end + 1..];

            if let Some(name) = tag.strip_prefix('/') {
                return Some(Ok(Token::Close { name: name.trim() }));
            }
            let (tag, self_closing) = match tag.strip_suffix('/') {
                Some(tag) => (tag, true),
                None => (tag, false),
            };
            let name_end = tag.find(char::is_whitespace).unwrap_or(tag.len());
            let name = &tag[..name_end];
            let mut attributes = Vec::new();
            let mut remaining = tag[name_end..].trim_start();
            while let Some(equals) = remaining.find('=') {
                let key = remaining[..equals].trim();
                let after = remaining[equals + 1..].trim_start();
                let Some(open) = after.chars().next().filter(|c| *c == '"' || *c == '\'') else {
                    break;
                };
                let Some(close) = after[1..].find(open) else {
                    break;
                };
                attributes.push((key, &after[1..1 + close]));
                remaining = after[close + 2..].trim_start();
            }
            return Some(Ok(Token::Open {
                name,
                attributes,
                self_closing,
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::math::Quat;

    /// Row-major 4x4 for a rotation of `degrees` about X, then a translation.
    fn matrix_x(degrees: f32, translation: [f32; 3]) -> String {
        let (sin, cos) = degrees.to_radians().sin_cos();
        format!(
            "1 0 0 {} 0 {cos} {} {} 0 {sin} {cos} {} 0 0 0 1",
            translation[0], -sin, translation[1], translation[2]
        )
    }

    /// A two-joint Mixamo-style file: `Hips` with a `Head` ten units above it.
    /// The hips move up over three keys while the head tips forward.
    fn sample() -> String {
        let animation = |joint: &str, matrices: &[String]| {
            format!(
                r##"<animation id="{joint}-anim"><source id="{joint}-in"><float_array id="{joint}-in-a" count="3">0 0.5 1</float_array></source>
                <source id="{joint}-out"><float_array id="{joint}-out-a" count="48">{}</float_array></source>
                <source id="{joint}-interp"><Name_array count="3">LINEAR LINEAR LINEAR</Name_array></source>
                <sampler id="{joint}-sampler"><input semantic="INPUT" source="#{joint}-in"/><input semantic="OUTPUT" source="#{joint}-out"/></sampler>
                <channel source="#{joint}-sampler" target="{joint}/matrix"/></animation>"##,
                matrices.join(" ")
            )
        };
        format!(
            r#"<?xml version="1.0" encoding="utf-8"?>
            <COLLADA version="1.4.1">
              <!-- a comment with a > in it -->
              <library_animations>
                {}
                {}
              </library_animations>
              <library_visual_scenes><visual_scene id="Scene">
                <node id="mixamorig_Hips" name="mixamorig:Hips" type="JOINT"><matrix sid="matrix">{}</matrix>
                  <node id="mixamorig_Head" name="mixamorig:Head" type="JOINT"><matrix sid="matrix">{}</matrix>
                    <node id="mixamorig_Head_End" name="mixamorig:Head_End" type="JOINT"><matrix>1 0 0 0 0 1 0 5 0 0 1 0 0 0 0 1</matrix></node>
                  </node>
                </node>
              </visual_scene></library_visual_scenes>
            </COLLADA>"#,
            animation(
                "mixamorig_Hips",
                &[
                    matrix_x(0.0, [0.0, 100.0, 0.0]),
                    matrix_x(0.0, [0.0, 104.0, 0.0]),
                    matrix_x(0.0, [0.0, 108.0, 0.0]),
                ]
            ),
            animation(
                "mixamorig_Head",
                &[
                    matrix_x(0.0, [0.0, 10.0, 0.0]),
                    matrix_x(30.0, [0.0, 10.0, 0.0]),
                    matrix_x(60.0, [0.0, 10.0, 0.0]),
                ]
            ),
            matrix_x(0.0, [0.0, 100.0, 0.0]),
            matrix_x(0.0, [0.0, 10.0, 0.0]),
        )
    }

    fn assert_vec3_near(actual: Vec3, expected: Vec3) {
        let delta = (actual - expected).length();
        assert!(delta < 1e-3, "{actual:?} != {expected:?}");
    }

    #[test]
    fn reads_joints_with_mixamo_prefixes_removed() {
        let recording = parse(&sample()).unwrap();

        let names: Vec<&str> = recording
            .joints
            .iter()
            .map(|joint| joint.name.as_str())
            .collect();
        assert_eq!(names, vec!["Hips", "Head", "Head_End"]);
        assert_eq!(recording.joints[1].parent, Some(0));
        assert_eq!(recording.joints[2].parent, Some(1));
        assert_eq!(recording.frame_count(), 3);
        assert!((recording.frame_time - 0.5).abs() < 1e-6);
        // Bone offsets come from the keys; the animated root has none.
        assert_vec3_near(recording.rest_positions()[1], Vec3::new(0.0, 10.0, 0.0));
        assert_vec3_near(recording.rest_positions()[2], Vec3::new(0.0, 15.0, 0.0));
    }

    #[test]
    fn frames_reproduce_the_keyed_transforms() {
        let recording = parse(&sample()).unwrap();
        let (mut rotations, mut positions) = (Vec::new(), Vec::new());

        recording.pose(2, &mut rotations, &mut positions);

        assert_vec3_near(positions[0], Vec3::new(0.0, 108.0, 0.0));
        assert_vec3_near(positions[1], Vec3::new(0.0, 118.0, 0.0));
        // The head has tipped sixty degrees about X: its up axis leans toward +Z.
        let expected = Quat::from_rotation_vector_degrees(Vec3::new(60.0, 0.0, 0.0))
            .rotate(Vec3::new(0.0, 1.0, 0.0));
        assert_vec3_near(rotations[1].rotate(Vec3::new(0.0, 1.0, 0.0)), expected);
    }

    #[test]
    fn euler_angles_rebuild_an_arbitrary_rotation() {
        let rotation = Quat::from_rotation_vector_degrees(Vec3::new(35.0, -50.0, 110.0));
        let (x, y, z) = (
            rotation.rotate(Vec3::new(1.0, 0.0, 0.0)),
            rotation.rotate(Vec3::new(0.0, 1.0, 0.0)),
            rotation.rotate(Vec3::new(0.0, 0.0, 1.0)),
        );
        // Columns of a rotation matrix are the images of the axes.
        let matrix = [
            x.x, y.x, z.x, 0.0, x.y, y.y, z.y, 0.0, x.z, y.z, z.z, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];

        let [rz, ry, rx] = euler_zyx_degrees(&matrix);

        let rebuilt = Quat::from_rotation_vector_degrees(Vec3::new(0.0, 0.0, rz))
            * Quat::from_rotation_vector_degrees(Vec3::new(0.0, ry, 0.0))
            * Quat::from_rotation_vector_degrees(Vec3::new(rx, 0.0, 0.0));
        let probe = Vec3::new(0.3, -0.7, 0.5);
        assert_vec3_near(rebuilt.rotate(probe), rotation.rotate(probe));
    }

    #[test]
    fn files_without_animation_are_rejected() {
        assert_eq!(
            parse("<html></html>").unwrap_err().to_string(),
            "not a Collada file (missing COLLADA element)"
        );
        let no_joints = "<COLLADA><library_visual_scenes></library_visual_scenes></COLLADA>";
        assert_eq!(
            parse(no_joints).unwrap_err().to_string(),
            "Collada file has no joints in its scene"
        );
        let still = r#"<COLLADA><library_visual_scenes><node id="Hips" type="JOINT"/></library_visual_scenes></COLLADA>"#;
        assert_eq!(
            parse(still).unwrap_err().to_string(),
            "Collada file has no joint animation"
        );
    }
}
