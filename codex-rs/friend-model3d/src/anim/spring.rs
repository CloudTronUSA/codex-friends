//! Secondary motion for hair and skirt bones.
//!
//! This follows the VRM spring-bone method. Each bone has a "tail": the point
//! where its child begins. Every step the tail keeps part of its previous
//! motion, is pulled toward where the animated pose would put it, is pulled
//! by gravity, and is then moved back to the bone's fixed length. The bone is
//! finally rotated to point at the tail. Bones are processed from the root of
//! each chain outward, so a child swings from its parent's new position.

use anyhow::Context;
use anyhow::Result;
use serde::Deserialize;

use crate::glb::Model;
use crate::math::Quat;
use crate::math::Vec3;
use crate::skeleton::Pose;
use crate::skeleton::forward_kinematics;

/// Length given to the last bone of a chain, which has no child to measure
/// to, as a share of the character's height.
const LEAF_LENGTH: f32 = 0.03754;
/// Longest step simulated at once; longer frames are split so motion stays stable.
const MAX_STEP: f32 = 1.0 / 30.0;

/// A chain of spring bones as written in a friend file.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpringChain {
    /// Joint names from the root of the chain outward.
    pub joints: Vec<String>,
    /// How strongly bones return to their animated direction.
    pub stiffness: f32,
    /// Share of motion lost each step, from 0 (swings forever) to 1 (no swing).
    pub drag: f32,
    /// Downward pull.
    pub gravity: f32,
}

#[derive(Clone, Debug)]
struct Bone {
    node: usize,
    /// Direction from the bone to its tail in the bone's own frame.
    axis: Vec3,
    length: f32,
    stiffness: f32,
    drag: f32,
    gravity: f32,
    tail: Vec3,
    previous_tail: Vec3,
    /// The bone's rotation in the animated pose, before any swing is applied.
    animated: Quat,
}

#[derive(Clone, Debug, Default)]
pub struct Springs {
    bones: Vec<Bone>,
    rotations: Vec<Quat>,
    positions: Vec<Vec3>,
    initialised: bool,
}

impl Springs {
    pub fn new(model: &Model, chains: &[SpringChain]) -> Result<Self> {
        let mut bones = Vec::new();
        for chain in chains {
            for (position, name) in chain.joints.iter().enumerate() {
                let node = model
                    .node_index(name)
                    .with_context(|| format!("spring chain names missing joint {name:?}"))?;
                // The tail is where the next joint of the chain starts. The
                // last joint extends in the direction it was reached from.
                let to_tail = match chain.joints.get(position + 1) {
                    Some(next) => {
                        let child = model.node_index(next).with_context(|| {
                            format!("spring chain names missing joint {next:?}")
                        })?;
                        model.nodes[child].rest.translation
                    }
                    None => model.nodes[node].rest.rotation.conjugate().rotate(
                        model.nodes[node].rest.translation.normalized()
                            * (LEAF_LENGTH * model.height),
                    ),
                };
                let length = to_tail.length();
                if length < 1e-5 {
                    continue;
                }
                bones.push(Bone {
                    node,
                    axis: to_tail.normalized(),
                    length,
                    stiffness: chain.stiffness,
                    drag: chain.drag.clamp(0.0, 1.0),
                    gravity: chain.gravity,
                    tail: Vec3::ZERO,
                    previous_tail: Vec3::ZERO,
                    animated: Quat::IDENTITY,
                });
            }
        }
        Ok(Self {
            bones,
            rotations: Vec::new(),
            positions: Vec::new(),
            initialised: false,
        })
    }

    /// Advance the simulation by `dt` seconds and write the swung bones into `pose`.
    pub fn update(&mut self, model: &Model, pose: &mut Pose, dt: f32) {
        if self.bones.is_empty() {
            return;
        }
        // Steps overwrite the pose, so remember what the animation asked for.
        for bone in &mut self.bones {
            bone.animated = pose.locals[bone.node].rotation;
        }

        if !self.initialised {
            self.settle(model, pose);
            self.initialised = true;
        }
        let steps = (dt / MAX_STEP).ceil().clamp(1.0, 8.0) as usize;
        let step = dt / steps as f32;
        for _ in 0..steps {
            self.step(model, pose, step);
        }
    }

    /// Place every tail where the animated pose puts it, with no motion.
    fn settle(&mut self, model: &Model, pose: &Pose) {
        forward_kinematics(model, pose, &mut self.rotations, &mut self.positions);
        for bone in &mut self.bones {
            let tail = self.positions[bone.node]
                + self.rotations[bone.node].rotate(bone.axis) * bone.length;
            bone.tail = tail;
            bone.previous_tail = tail;
        }
    }

    fn step(&mut self, model: &Model, pose: &mut Pose, dt: f32) {
        forward_kinematics(model, pose, &mut self.rotations, &mut self.positions);
        for bone in &mut self.bones {
            let node = bone.node;
            let (parent_rotation, parent_position) = match model.nodes[node].parent {
                Some(parent) => (self.rotations[parent], self.positions[parent]),
                None => (Quat::IDENTITY, Vec3::ZERO),
            };
            let head = parent_position + parent_rotation.rotate(pose.locals[node].translation);
            let animated_rotation = (parent_rotation * bone.animated).normalized();
            let animated_direction = animated_rotation.rotate(bone.axis);

            let inertia = (bone.tail - bone.previous_tail) * (1.0 - bone.drag);
            let spring = animated_direction * (bone.stiffness * dt);
            let gravity = Vec3::new(0.0, -bone.gravity * dt, 0.0);
            let moved = bone.tail + inertia + spring + gravity;
            // Keep the bone its own length.
            let direction = (moved - head).normalized();
            let next = head + direction * bone.length;

            bone.previous_tail = bone.tail;
            bone.tail = next;

            let swing = Quat::from_to(animated_direction, direction);
            let rotation = (swing * animated_rotation).normalized();
            pose.locals[node].rotation = (parent_rotation.conjugate() * rotation).normalized();
            // Children in the same chain swing from this bone's new placement.
            self.rotations[node] = rotation;
            self.positions[node] = head;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::test_support::skinned_strip_glb;

    /// The test strip's `tip` joint (child of `root`, one unit up) as a spring.
    fn tip_spring(stiffness: f32, drag: f32, gravity: f32) -> (Model, Springs) {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
        let chains = [SpringChain {
            joints: vec!["tip".to_string()],
            stiffness,
            drag,
            gravity,
        }];
        let springs = Springs::new(&model, &chains).unwrap();
        (model, springs)
    }

    fn tip_direction(model: &Model, pose: &Pose) -> Vec3 {
        pose.world_rotation(model, 1)
            .rotate(Vec3::new(0.0, 1.0, 0.0))
    }

    #[test]
    fn bone_at_rest_stays_at_rest() {
        let (model, mut springs) = tip_spring(2.0, 0.4, 0.0);
        let mut pose = Pose::bind(&model);

        for _ in 0..30 {
            springs.update(&model, &mut pose, 1.0 / 30.0);
        }

        let direction = tip_direction(&model, &pose);
        assert!(
            (direction - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-4,
            "{direction:?}"
        );
    }

    #[test]
    fn bone_lags_when_its_parent_moves_then_settles_back() {
        let (model, mut springs) = tip_spring(4.0, 0.5, 0.0);
        let mut pose = Pose::bind(&model);
        springs.update(&model, &mut pose, 1.0 / 30.0);

        // Jerk the parent sideways: the tail stays behind, so the bone leans back.
        let mut moved = Pose::bind(&model);
        moved.locals[0].translation = Vec3::new(0.3, 0.0, 0.0);
        let mut frame = moved.clone();
        springs.update(&model, &mut frame, 1.0 / 30.0);
        let lagging = tip_direction(&model, &frame);
        assert!(
            lagging.x < -0.1,
            "should lean away from the motion: {lagging:?}"
        );

        // Held still, it returns upright.
        for _ in 0..240 {
            frame = moved.clone();
            springs.update(&model, &mut frame, 1.0 / 30.0);
        }
        let settled = tip_direction(&model, &frame);
        assert!(
            (settled - Vec3::new(0.0, 1.0, 0.0)).length() < 0.02,
            "{settled:?}"
        );
    }

    #[test]
    fn gravity_bends_a_bone_and_stiffness_resists_it() {
        let lean_with = |stiffness: f32| {
            let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
            let chains = [SpringChain {
                joints: vec!["tip".to_string()],
                stiffness,
                drag: 0.5,
                gravity: 1.0,
            }];
            let mut springs = Springs::new(&model, &chains).unwrap();
            // Lay the strip on its side so gravity pulls across the bone.
            let mut rest = Pose::bind(&model);
            rest.rotate_in_model_space(
                &model,
                /*node*/ 0,
                Vec3::new(0.0, 0.0, 1.0),
                -std::f32::consts::FRAC_PI_2,
            );
            let mut frame = rest.clone();
            for _ in 0..240 {
                frame = rest.clone();
                springs.update(&model, &mut frame, 1.0 / 30.0);
            }
            tip_direction(&model, &frame)
        };

        let soft = lean_with(1.0);
        let stiff = lean_with(8.0);

        // Both sag below horizontal; the stiffer one sags less.
        assert!(soft.y < -0.05, "soft: {soft:?}");
        assert!(
            stiff.y < 0.0 && stiff.y > soft.y,
            "stiff: {stiff:?} soft: {soft:?}"
        );
    }

    #[test]
    fn unknown_joint_is_reported() {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
        let chains = [SpringChain {
            joints: vec!["ponytail".to_string()],
            stiffness: 1.0,
            drag: 0.5,
            gravity: 0.0,
        }];

        let err = Springs::new(&model, &chains).unwrap_err();

        assert_eq!(
            err.to_string(),
            "spring chain names missing joint \"ponytail\""
        );
    }
}
