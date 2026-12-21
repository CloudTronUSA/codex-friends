//! Poses and CPU skinning.
//!
//! A `Pose` stores one local transform per node. Rendering turns it into world
//! matrices, combines those with the skin's inverse bind matrices, and blends
//! each vertex by its joint weights.

use crate::glb::Mesh;
use crate::glb::Model;
use crate::glb::Transform;
use crate::math::Mat4;
use crate::math::Quat;
use crate::math::Vec3;

#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub locals: Vec<Transform>,
}

impl Pose {
    /// The pose stored in the model file.
    pub fn bind(model: &Model) -> Self {
        Self {
            locals: model.nodes.iter().map(|node| node.rest).collect(),
        }
    }

    /// World-space rotation of a node under this pose (scale is ignored).
    pub fn world_rotation(&self, model: &Model, node: usize) -> Quat {
        let mut chain = Vec::new();
        let mut current = Some(node);
        while let Some(index) = current {
            chain.push(index);
            current = model.nodes[index].parent;
        }
        chain
            .iter()
            .rev()
            .fold(Quat::IDENTITY, |acc, index| {
                acc * self.locals[*index].rotation
            })
            .normalized()
    }

    /// Rotate a node about an axis given in model space, pivoting at the node's origin.
    ///
    /// Bones in imported skeletons have arbitrary local axes, so poses are far
    /// easier to author as "swing this arm about the forward axis" than as
    /// local-space quaternions. Descendants follow the node as usual.
    pub fn rotate_in_model_space(&mut self, model: &Model, node: usize, axis: Vec3, radians: f32) {
        let parent_rotation = match model.nodes[node].parent {
            Some(parent) => self.world_rotation(model, parent),
            None => Quat::IDENTITY,
        };
        let delta = Quat::from_axis_angle(axis, radians);
        let local = self.locals[node].rotation;
        self.locals[node].rotation =
            (parent_rotation.conjugate() * delta * parent_rotation * local).normalized();
    }

    /// World matrix of every node.
    pub fn world_matrices(&self, model: &Model, out: &mut Vec<Mat4>) {
        out.clear();
        out.resize(model.nodes.len(), Mat4::IDENTITY);
        for &index in &model.node_order {
            let local = self.locals[index].to_matrix();
            out[index] = match model.nodes[index].parent {
                Some(parent) => out[parent] * local,
                None => local,
            };
        }
    }
}

/// World rotation and position of every node under `pose` (scale is ignored).
pub fn forward_kinematics(
    model: &Model,
    pose: &Pose,
    rotations: &mut Vec<Quat>,
    positions: &mut Vec<Vec3>,
) {
    rotations.clear();
    rotations.resize(model.nodes.len(), Quat::IDENTITY);
    positions.clear();
    positions.resize(model.nodes.len(), Vec3::ZERO);
    for &index in &model.node_order {
        let local = &pose.locals[index];
        match model.nodes[index].parent {
            Some(parent) => {
                rotations[index] = (rotations[parent] * local.rotation).normalized();
                positions[index] = positions[parent] + rotations[parent].rotate(local.translation);
            }
            None => {
                rotations[index] = local.rotation;
                positions[index] = local.translation;
            }
        }
    }
}

/// Matrices that take a bind-pose vertex to its posed position, one per skin joint.
pub fn joint_matrices(model: &Model, world: &[Mat4], out: &mut Vec<Mat4>) {
    out.clear();
    out.extend(
        model
            .joints
            .iter()
            .zip(&model.inverse_bind)
            .map(|(node, inverse_bind)| world[*node] * *inverse_bind),
    );
}

/// Blend a mesh's vertices and normals into posed model space.
///
/// Meshes without skinning data are copied through unchanged.
pub fn skin_mesh(
    mesh: &Mesh,
    joint_matrices: &[Mat4],
    positions: &mut Vec<Vec3>,
    normals: &mut Vec<Vec3>,
) {
    positions.clear();
    normals.clear();
    if mesh.joints.is_empty() {
        positions.extend_from_slice(&mesh.positions);
        normals.extend_from_slice(&mesh.normals);
        return;
    }
    for vertex in 0..mesh.positions.len() {
        let position = mesh.positions[vertex];
        let normal = mesh.normals[vertex];
        let mut blended_position = Vec3::ZERO;
        let mut blended_normal = Vec3::ZERO;
        for slot in 0..4 {
            let weight = mesh.weights[vertex][slot];
            if weight <= 0.0 {
                continue;
            }
            let matrix = &joint_matrices[mesh.joints[vertex][slot] as usize];
            blended_position = blended_position + matrix.transform_point(position) * weight;
            blended_normal = blended_normal + matrix.transform_vector(normal) * weight;
        }
        positions.push(blended_position);
        normals.push(blended_normal.normalized());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::test_support::skinned_strip_glb;

    fn assert_vec3_near(actual: Vec3, expected: Vec3) {
        let delta = (actual - expected).length();
        assert!(delta < 1e-5, "{actual:?} != {expected:?}");
    }

    fn skin(model: &Model, pose: &Pose) -> (Vec<Vec3>, Vec<Vec3>) {
        let mut world = Vec::new();
        let mut joints = Vec::new();
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        pose.world_matrices(model, &mut world);
        joint_matrices(model, &world, &mut joints);
        skin_mesh(&model.meshes[0], &joints, &mut positions, &mut normals);
        (positions, normals)
    }

    #[test]
    fn bind_pose_leaves_vertices_in_place() {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();

        let (positions, normals) = skin(&model, &Pose::bind(&model));

        for (actual, expected) in positions.iter().zip(&model.meshes[0].positions) {
            assert_vec3_near(*actual, *expected);
        }
        assert_vec3_near(normals[0], Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn rotating_a_joint_moves_weighted_vertices() {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
        let mut pose = Pose::bind(&model);
        // Bend the tip joint (pivot at height 1) a quarter turn about +X: +Y becomes +Z.
        pose.rotate_in_model_space(
            &model,
            /*node*/ 1,
            Vec3::new(1.0, 0.0, 0.0),
            std::f32::consts::FRAC_PI_2,
        );

        let (positions, normals) = skin(&model, &pose);

        // Root-only vertices stay put.
        assert_vec3_near(positions[0], Vec3::new(-0.5, 0.0, 0.0));
        // Tip-only vertices swing around the pivot at (0, 1, 0).
        assert_vec3_near(positions[4], Vec3::new(-0.5, 1.0, 1.0));
        assert_vec3_near(normals[4], Vec3::new(0.0, -1.0, 0.0));
        // Evenly weighted vertices sit on the pivot, so both joints agree.
        assert_vec3_near(positions[2], Vec3::new(-0.5, 1.0, 0.0));
    }

    #[test]
    fn model_space_rotation_ignores_parent_orientation() {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
        let mut pose = Pose::bind(&model);
        // Turn the root so the child's local axes no longer match model axes.
        pose.rotate_in_model_space(
            &model,
            /*node*/ 0,
            Vec3::new(0.0, 0.0, 1.0),
            std::f32::consts::FRAC_PI_2,
        );
        let before = pose.world_rotation(&model, 1);

        let delta_axis = Vec3::new(1.0, 0.0, 0.0);
        pose.rotate_in_model_space(&model, /*node*/ 1, delta_axis, 0.7);

        let expected = Quat::from_axis_angle(delta_axis, 0.7) * before;
        let actual = pose.world_rotation(&model, 1);
        let probe = Vec3::new(0.3, 0.5, -0.2);
        assert_vec3_near(actual.rotate(probe), expected.rotate(probe));
    }
}
