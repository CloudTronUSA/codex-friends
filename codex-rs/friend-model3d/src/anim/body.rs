//! The solid shape of a character's trunk, head and thighs, measured from its
//! mesh, for keeping hands and arms from passing through the body.
//!
//! Each solid part moves rigidly with one rig role. A part is stored as a
//! stack of horizontal slices of its resting shape, each an ellipse: bodies
//! are wider than they are deep, so round shapes would either leave the sides
//! open or bulge out in front.

use std::collections::BTreeMap;

use crate::glb::Model;
use crate::math::Mat4;
use crate::math::Quat;
use crate::math::Vec3;
use crate::skeleton::Pose;
use crate::skeleton::forward_kinematics;
use crate::skeleton::joint_matrices;
use crate::skeleton::skin_mesh;

/// Roles whose share of the mesh is solid. Arms are left out: they are what
/// is being kept out of the rest.
pub const SOLID_ROLES: &[&str] = &[
    "hips",
    "spine",
    "chest",
    "upper_chest",
    "neck",
    "head",
    "upper_leg_l",
    "upper_leg_r",
];

/// Height of one slice, as a share of the character's height.
const SLICE_HEIGHT: f32 = 0.01341;
/// Fewest vertices a slice needs to count as part of the body.
const MIN_SLICE_VERTICES: usize = 3;
/// Rounds of pushing a point out, since leaving one part can enter another.
const PUSH_ROUNDS: usize = 3;

#[derive(Clone, Copy, Debug)]
struct Slice {
    /// Height of the slice's middle above the part's joint.
    height: f32,
    center_x: f32,
    center_z: f32,
    radius_x: f32,
    radius_z: f32,
}

#[derive(Clone, Debug)]
struct Part {
    role: String,
    /// Slices from the lowest up, evenly spaced, each this high.
    slices: Vec<Slice>,
    slice_height: f32,
}

/// Where a part is: its joint's position, and how far the joint has turned
/// from the resting pose.
#[derive(Clone, Copy, Debug)]
pub struct PartPose {
    pub position: Vec3,
    pub rotation: Quat,
}

#[derive(Clone, Debug, Default)]
pub struct BodyShape {
    parts: Vec<Part>,
    /// Height of the character the shape was measured from.
    height: f32,
}

impl BodyShape {
    /// Measure the body from the mesh as it stands in `rest`.
    ///
    /// `roles` maps rig roles to joint names. Vertices carried mainly by one
    /// of `left_out` (joint names, such as hair) are ignored, as are those of
    /// any role not in [`SOLID_ROLES`].
    pub fn fit(
        model: &Model,
        rest: &Pose,
        roles: &BTreeMap<String, String>,
        left_out: &[String],
    ) -> Self {
        let role_of_node: BTreeMap<usize, &str> = roles
            .iter()
            .filter_map(|(role, joint)| Some((model.node_index(joint)?, role.as_str())))
            .collect();
        let left_out: Vec<usize> = left_out
            .iter()
            .filter_map(|name| model.node_index(name))
            .collect();
        // The role that carries each node: its own, or its nearest ancestor's.
        let carrier = |mut node: usize| -> Option<&str> {
            loop {
                if left_out.contains(&node) {
                    return None;
                }
                if let Some(role) = role_of_node.get(&node) {
                    return Some(role);
                }
                node = model.nodes[node].parent?;
            }
        };

        let (mut rotations, mut origins) = (Vec::new(), Vec::new());
        forward_kinematics(model, rest, &mut rotations, &mut origins);
        let mut world: Vec<Mat4> = Vec::new();
        rest.world_matrices(model, &mut world);
        let mut skin = Vec::new();
        joint_matrices(model, &world, &mut skin);

        // Vertices of each solid role, relative to the role's joint.
        let mut vertices: BTreeMap<&str, Vec<Vec3>> = BTreeMap::new();
        let (mut positions, mut normals) = (Vec::new(), Vec::new());
        for mesh in &model.meshes {
            if mesh.joints.is_empty() {
                continue;
            }
            skin_mesh(mesh, &skin, &mut positions, &mut normals);
            for (vertex, position) in positions.iter().enumerate() {
                let weights = mesh.weights[vertex];
                let strongest = (0..4)
                    .max_by(|a, b| weights[*a].total_cmp(&weights[*b]))
                    .unwrap_or(0);
                let Some(node) = model
                    .joints
                    .get(mesh.joints[vertex][strongest] as usize)
                    .copied()
                else {
                    continue;
                };
                let Some(role) = carrier(node).filter(|role| SOLID_ROLES.contains(role)) else {
                    continue;
                };
                let Some(joint) = roles.get(role).and_then(|name| model.node_index(name)) else {
                    continue;
                };
                vertices
                    .entry(role)
                    .or_default()
                    .push(*position - origins[joint]);
            }
        }

        let slice_height = model.height * SLICE_HEIGHT;
        let parts = vertices
            .into_iter()
            .filter_map(|(role, vertices)| {
                let slices = slice(&vertices, slice_height);
                (!slices.is_empty()).then(|| Part {
                    role: role.to_string(),
                    slices,
                    slice_height,
                })
            })
            .collect();
        Self {
            parts,
            height: model.height,
        }
    }

    /// Height of the character the shape was measured from, in model units.
    pub fn height(&self) -> f32 {
        self.height
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Roles that carry a solid part.
    pub fn roles(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().map(|part| part.role.as_str())
    }

    /// How far, and which way, a ball of `radius` at `point` has to move to
    /// be clear of the body. `pose_of` gives where each role's part is.
    pub fn push_out(
        &self,
        point: Vec3,
        radius: f32,
        pose_of: impl Fn(&str) -> Option<PartPose>,
    ) -> Vec3 {
        let mut moved = point;
        for _ in 0..PUSH_ROUNDS {
            let mut furthest = Vec3::ZERO;
            for part in &self.parts {
                let Some(pose) = pose_of(&part.role) else {
                    continue;
                };
                let local = pose.rotation.conjugate().rotate(moved - pose.position);
                let push = pose.rotation.rotate(part.push_out(local, radius));
                if push.length() > furthest.length() {
                    furthest = push;
                }
            }
            if furthest.length() < 1e-6 {
                break;
            }
            moved = moved + furthest;
        }
        moved - point
    }
}

impl Part {
    /// Push for a ball at `local`, in the part's resting frame.
    fn push_out(&self, local: Vec3, radius: f32) -> Vec3 {
        let (Some(lowest), Some(highest)) = (self.slices.first(), self.slices.last()) else {
            return Vec3::ZERO;
        };
        // Beyond either end the part closes off in a rounded cap.
        let half = self.slice_height * 0.5;
        let beyond = (lowest.height - half - local.y).max(local.y - highest.height - half);
        let cap = if beyond <= 0.0 {
            1.0
        } else if beyond < radius {
            (1.0 - (beyond / radius).powi(2)).sqrt()
        } else {
            return Vec3::ZERO;
        };
        let slice = self.slice_at(local.y);
        let reach_x = (slice.radius_x + radius) * cap;
        let reach_z = (slice.radius_z + radius) * cap;
        if reach_x <= 0.0 || reach_z <= 0.0 {
            return Vec3::ZERO;
        }
        let (dx, dz) = (local.x - slice.center_x, local.z - slice.center_z);
        let inside = (dx / reach_x).powi(2) + (dz / reach_z).powi(2);
        if inside >= 1.0 {
            return Vec3::ZERO;
        }
        if inside < 1e-8 {
            // Dead centre: out through the front.
            return Vec3::new(0.0, 0.0, reach_z);
        }
        // Out along the line from the slice's centre, to its edge.
        let grow = 1.0 / inside.sqrt() - 1.0;
        Vec3::new(dx * grow, 0.0, dz * grow)
    }

    /// The part's cross-section at a height, blended between slices.
    fn slice_at(&self, height: f32) -> Slice {
        let lowest = self.slices[0];
        let position = ((height - lowest.height) / self.slice_height)
            .clamp(0.0, (self.slices.len() - 1) as f32);
        let below = position.floor() as usize;
        let above = (below + 1).min(self.slices.len() - 1);
        let t = position - below as f32;
        let (a, b) = (self.slices[below], self.slices[above]);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Slice {
            height,
            center_x: mix(a.center_x, b.center_x),
            center_z: mix(a.center_z, b.center_z),
            radius_x: mix(a.radius_x, b.radius_x),
            radius_z: mix(a.radius_z, b.radius_z),
        }
    }
}

/// Cut a part's vertices into slices `slice_height` high, lowest first.
fn slice(vertices: &[Vec3], slice_height: f32) -> Vec<Slice> {
    let band = |vertex: &Vec3| (vertex.y / slice_height).floor() as i32;
    let (Some(first), Some(last)) = (
        vertices.iter().map(band).min(),
        vertices.iter().map(band).max(),
    ) else {
        return Vec::new();
    };
    // Extent of each band as (count, min x, max x, min z, max z).
    let mut extents = vec![
        (
            0usize,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY
        );
        (last - first + 1) as usize
    ];
    for vertex in vertices {
        let extent = &mut extents[(band(vertex) - first) as usize];
        extent.0 += 1;
        extent.1 = extent.1.min(vertex.x);
        extent.2 = extent.2.max(vertex.x);
        extent.3 = extent.3.min(vertex.z);
        extent.4 = extent.4.max(vertex.z);
    }
    let measured: Vec<Option<Slice>> = extents
        .iter()
        .enumerate()
        .map(|(index, extent)| {
            (extent.0 >= MIN_SLICE_VERTICES).then(|| Slice {
                height: (first + index as i32) as f32 * slice_height + slice_height * 0.5,
                center_x: (extent.1 + extent.2) * 0.5,
                center_z: (extent.3 + extent.4) * 0.5,
                radius_x: (extent.2 - extent.1) * 0.5,
                radius_z: (extent.4 - extent.3) * 0.5,
            })
        })
        .collect();
    // Keep the run from the first measured band to the last; a sparse band
    // in between takes the shape of the nearest measured one below it.
    let Some(from) = measured.iter().position(Option::is_some) else {
        return Vec::new();
    };
    let to = measured.iter().rposition(Option::is_some).unwrap_or(from);
    let mut slices: Vec<Slice> = Vec::with_capacity(to - from + 1);
    for (index, slice) in measured.iter().enumerate().take(to + 1).skip(from) {
        let height = (first + index as i32) as f32 * slice_height + slice_height * 0.5;
        let slice = match (slice, slices.last()) {
            (Some(slice), _) => *slice,
            (None, Some(previous)) => Slice {
                height,
                ..*previous
            },
            (None, None) => continue,
        };
        slices.push(slice);
    }
    slices
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box 0.4 wide, 0.2 deep and 0.5 tall standing on its joint.
    fn box_part() -> BodyShape {
        let mut vertices = Vec::new();
        for step in 0..=20 {
            let y = step as f32 * 0.025;
            for (x, z) in [(-0.2, -0.1), (0.2, -0.1), (-0.2, 0.1), (0.2, 0.1)] {
                vertices.push(Vec3::new(x, y, z));
            }
        }
        BodyShape {
            parts: vec![Part {
                role: "chest".to_string(),
                slices: slice(&vertices, 0.025),
                slice_height: 0.025,
            }],
            height: 1.865,
        }
    }

    fn at_origin(_: &str) -> Option<PartPose> {
        Some(PartPose {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        })
    }

    #[test]
    fn a_point_outside_is_left_alone() {
        let body = box_part();
        let push = body.push_out(Vec3::new(0.3, 0.2, 0.0), 0.02, at_origin);
        assert_eq!(push, Vec3::ZERO);
    }

    #[test]
    fn a_point_inside_is_pushed_out_the_side_it_is_nearer() {
        let body = box_part();

        // Just inside the front: out through the front, not the far side.
        let push = body.push_out(Vec3::new(0.0, 0.2, 0.08), 0.02, at_origin);
        assert!(push.z > 0.03 && push.z < 0.05, "front push {push:?}");
        assert!(push.x.abs() < 1e-5 && push.y.abs() < 1e-5);

        // Just inside the left side: out to the left.
        let push = body.push_out(Vec3::new(0.19, 0.2, 0.0), 0.02, at_origin);
        assert!(push.x > 0.02 && push.x < 0.04, "side push {push:?}");
    }

    #[test]
    fn a_part_moves_and_turns_with_its_joint() {
        let body = box_part();
        // The part stands a metre up, turned a quarter turn about the vertical,
        // so its wide axis now lies front to back.
        let pose = |_: &str| {
            Some(PartPose {
                position: Vec3::new(0.0, 1.0, 0.0),
                rotation: Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 90f32.to_radians()),
            })
        };

        // 0.15 in front of the joint is inside the turned part, though it
        // would be outside the unturned one.
        let push = body.push_out(Vec3::new(0.0, 1.2, 0.15), 0.0, pose);
        assert!(push.length() > 0.03, "turned push {push:?}");
        // Below the joint there is no body at all.
        let push = body.push_out(Vec3::new(0.0, 0.8, 0.0), 0.02, pose);
        assert_eq!(push, Vec3::ZERO);
    }
}
