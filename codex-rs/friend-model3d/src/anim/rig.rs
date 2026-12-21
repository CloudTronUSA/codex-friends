//! Maps named body parts ("roles") onto a model's joints and turns per-role
//! rotations into a skeleton pose.
//!
//! Imported skeletons give every bone its own arbitrary local axes, which makes
//! raw joint rotations unreadable and tied to one model. A [`RigPose`] instead
//! rotates each role about the model's own axes as they were in the rest pose,
//! carried along with the parent bone: +X tips a part forward, +Y turns it
//! toward the character's left, +Z rolls it toward the character's right.

use std::collections::BTreeMap;

use anyhow::Context;
use anyhow::Result;

use crate::glb::Model;
use crate::math::Quat;
use crate::math::Vec3;
use crate::skeleton::Pose;
use crate::skeleton::forward_kinematics;

/// Most spin an ankle keeps about the shin, in degrees. Recordings often put
/// far more there than a real ankle allows.
const ANKLE_TWIST_LIMIT: f32 = 18.0;
/// Share of a limb's twist that its helper bone takes up or cancels.
const UPPER_ARM_HELPER: f32 = 0.7;
const LOWER_ARM_HELPER: f32 = 0.75;
const UPPER_LEG_HELPER: f32 = 0.6;

/// Rotations for every role, as rotation vectors in degrees, plus a
/// displacement of the whole body in model units.
#[derive(Clone, Debug, PartialEq)]
pub struct RigPose {
    pub rotations: Vec<Vec3>,
    pub root_offset: Vec3,
}

impl RigPose {
    pub fn neutral(role_count: usize) -> Self {
        Self {
            rotations: vec![Vec3::ZERO; role_count],
            root_offset: Vec3::ZERO,
        }
    }

    pub fn reset(&mut self) {
        self.rotations.fill(Vec3::ZERO);
        self.root_offset = Vec3::ZERO;
    }
}

#[derive(Clone, Debug)]
pub struct Rig {
    names: Vec<String>,
    /// Node index of each role's joint.
    nodes: Vec<usize>,
    /// World rotation of each role's joint in the rest pose.
    rest_world: Vec<Quat>,
    rest: Pose,
    /// Node that carries the body's displacement.
    root_node: Option<usize>,
    legs: Vec<Leg>,
    helpers: Vec<TwistHelper>,
}

/// A leg, by role index, with the rest directions of its two long bones.
#[derive(Clone, Copy, Debug)]
struct Leg {
    upper: usize,
    lower: usize,
    foot: usize,
    upper_axis: Vec3,
    lower_axis: Vec3,
}

/// A helper bone that spreads a limb's twist along its length, so the mesh
/// turns gradually instead of wringing at one joint.
#[derive(Clone, Copy, Debug)]
struct TwistHelper {
    helper: usize,
    /// Role whose twist the helper responds to.
    source: usize,
    /// Rest direction of the bone the twist is about.
    axis: Vec3,
    weight: f32,
    /// Whether the helper cancels its parent's own twist (near a shoulder or
    /// hip) or copies its sibling's (a forearm following the hand).
    cancels_parent: bool,
}

impl Rig {
    /// Build a rig from a role-to-joint-name table. `rest` is the pose that
    /// zero rotations reproduce.
    pub fn new(model: &Model, rest: &Pose, roles: &BTreeMap<String, String>) -> Result<Self> {
        let mut names = Vec::with_capacity(roles.len());
        let mut nodes = Vec::with_capacity(roles.len());
        let mut rest_world = Vec::with_capacity(roles.len());
        for (role, joint) in roles {
            let node = model
                .node_index(joint)
                .with_context(|| format!("rig role {role:?} names missing joint {joint:?}"))?;
            names.push(role.clone());
            nodes.push(node);
            rest_world.push(rest.world_rotation(model, node));
        }
        let root_node = names
            .iter()
            .position(|name| name == "hips")
            .map(|index| nodes[index]);

        let (mut rotations, mut positions) = (Vec::new(), Vec::new());
        forward_kinematics(model, rest, &mut rotations, &mut positions);
        let role = |name: &str| names.iter().position(|role| role == name);
        // Rest direction from one role's joint to another's.
        let direction =
            |from: usize, to: usize| (positions[nodes[to]] - positions[nodes[from]]).normalized();
        let mut legs = Vec::new();
        let mut helpers = Vec::new();
        for side in ["l", "r"] {
            let sided = |part: &str| role(&format!("{part}_{side}"));
            if let (Some(upper), Some(lower), Some(foot)) =
                (sided("upper_leg"), sided("lower_leg"), sided("foot"))
            {
                legs.push(Leg {
                    upper,
                    lower,
                    foot,
                    upper_axis: direction(upper, lower),
                    lower_axis: direction(lower, foot),
                });
                if let Some(helper) = sided("upper_leg_twist") {
                    helpers.push(TwistHelper {
                        helper,
                        source: upper,
                        axis: direction(upper, lower),
                        weight: UPPER_LEG_HELPER,
                        cancels_parent: true,
                    });
                }
            }
            if let (Some(upper), Some(lower), Some(hand)) =
                (sided("upper_arm"), sided("lower_arm"), sided("hand"))
            {
                if let Some(helper) = sided("upper_arm_twist") {
                    helpers.push(TwistHelper {
                        helper,
                        source: upper,
                        axis: direction(upper, lower),
                        weight: UPPER_ARM_HELPER,
                        cancels_parent: true,
                    });
                }
                if let Some(helper) = sided("lower_arm_twist") {
                    helpers.push(TwistHelper {
                        helper,
                        source: hand,
                        axis: direction(lower, hand),
                        weight: LOWER_ARM_HELPER,
                        cancels_parent: false,
                    });
                }
            }
        }
        Ok(Self {
            names,
            nodes,
            rest_world,
            rest: rest.clone(),
            root_node,
            legs,
            helpers,
        })
    }

    pub fn role_count(&self) -> usize {
        self.names.len()
    }

    pub fn role(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|role| role == name)
    }

    pub fn role_names(&self) -> &[String] {
        &self.names
    }

    #[cfg(test)]
    fn rest(&self) -> &Pose {
        &self.rest
    }

    /// Node index of a role's joint and that joint's world rotation at rest.
    pub fn joint(&self, role: &str) -> Option<(usize, Quat)> {
        self.role(role)
            .map(|index| (self.nodes[index], self.rest_world[index]))
    }

    /// Write the skeleton pose for `rig_pose` into `out`.
    ///
    /// Besides turning each role's joint, this keeps limbs anatomically sane:
    /// spin that the pose puts in a knee or (beyond a small limit) an ankle is
    /// moved up to the hip, where a leg really turns, without changing where
    /// the foot ends up or which way it points; and twist helper bones are
    /// set so that arms and thighs turn gradually along their length.
    pub fn apply(&self, rig_pose: &RigPose, out: &mut Pose) {
        out.locals.clone_from(&self.rest.locals);
        let mut rotations: Vec<Quat> = rig_pose
            .rotations
            .iter()
            .map(|vector| Quat::from_rotation_vector_degrees(*vector))
            .collect();

        for leg in &self.legs {
            // Ankle: keep a little spin about the shin, pass the rest to the shin.
            let (twist, _) = rotations[leg.foot].twist_swing(leg.lower_axis);
            let angle = twist.to_rotation_vector_degrees().dot(leg.lower_axis);
            let excess = angle - angle.clamp(-ANKLE_TWIST_LIMIT, ANKLE_TWIST_LIMIT);
            if excess != 0.0 {
                let passed_up = Quat::from_rotation_vector_degrees(leg.lower_axis * excess);
                rotations[leg.lower] = (rotations[leg.lower] * passed_up).normalized();
                rotations[leg.foot] = (passed_up.conjugate() * rotations[leg.foot]).normalized();
            }
            // Knee: a hinge. Whatever spin it has about the thigh goes to the hip.
            let (twist, swing) = rotations[leg.lower].twist_swing(leg.upper_axis);
            rotations[leg.upper] = (rotations[leg.upper] * twist).normalized();
            rotations[leg.lower] = swing;
        }
        for helper in &self.helpers {
            rotations[helper.helper] = if helper.cancels_parent {
                let (_, twist) = rotations[helper.source].swing_twist(helper.axis);
                twist.conjugate().scaled(helper.weight)
            } else {
                let (twist, _) = rotations[helper.source].twist_swing(helper.axis);
                twist.scaled(helper.weight)
            };
        }

        for (index, node) in self.nodes.iter().enumerate() {
            let rotation = rotations[index];
            let rest_world = self.rest_world[index];
            // Express the model-axis rotation in the joint's own frame, so it
            // rides along when parent joints turn.
            let local = rest_world.conjugate() * rotation * rest_world;
            out.locals[*node].rotation = (self.rest.locals[*node].rotation * local).normalized();
        }
        if let Some(root) = self.root_node {
            out.locals[root].translation =
                self.rest.locals[root].translation + rig_pose.root_offset;
        }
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

    /// The test strip: `root` at the origin with child `tip` one unit up.
    fn strip_rig(rest_turn_degrees: f32) -> (Model, Rig) {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
        let mut rest = Pose::bind(&model);
        // Turning the root in the rest pose gives `tip` local axes that no
        // longer match the model's, as in real skeletons.
        rest.rotate_in_model_space(
            &model,
            /*node*/ 0,
            Vec3::new(0.0, 0.0, 1.0),
            rest_turn_degrees.to_radians(),
        );
        let roles = BTreeMap::from([
            ("hips".to_string(), "root".to_string()),
            ("head".to_string(), "tip".to_string()),
        ]);
        let rig = Rig::new(&model, &rest, &roles).unwrap();
        (model, rig)
    }

    #[test]
    fn neutral_pose_reproduces_the_rest_pose() {
        let (_, rig) = strip_rig(30.0);
        let mut pose = Pose { locals: Vec::new() };

        rig.apply(&RigPose::neutral(rig.role_count()), &mut pose);

        assert_eq!(pose.locals.len(), rig.rest().locals.len());
        for (actual, expected) in pose.locals.iter().zip(&rig.rest().locals) {
            let probe = Vec3::new(0.3, -0.4, 0.5);
            assert_vec3_near(
                actual.rotation.rotate(probe),
                expected.rotation.rotate(probe),
            );
            assert_vec3_near(actual.translation, expected.translation);
        }
    }

    #[test]
    fn role_rotation_is_about_model_axes_whatever_the_joint_axes_are() {
        for rest_turn in [0.0, 30.0, 120.0] {
            let (model, rig) = strip_rig(rest_turn);
            let head = rig.role("head").unwrap();
            let mut rig_pose = RigPose::neutral(rig.role_count());
            // +X tips the part forward: its up axis leans toward +Z.
            rig_pose.rotations[head] = Vec3::new(90.0, 0.0, 0.0);
            let mut pose = Pose { locals: Vec::new() };

            rig.apply(&rig_pose, &mut pose);

            let rest_up = rig
                .rest()
                .world_rotation(&model, 1)
                .rotate(Vec3::new(0.0, 1.0, 0.0));
            let posed_up = pose
                .world_rotation(&model, 1)
                .rotate(Vec3::new(0.0, 1.0, 0.0));
            let expected =
                Quat::from_rotation_vector_degrees(Vec3::new(90.0, 0.0, 0.0)).rotate(rest_up);
            assert_vec3_near(posed_up, expected);
        }
    }

    #[test]
    fn child_rotation_rides_along_with_its_parent() {
        let (model, rig) = strip_rig(0.0);
        let mut rig_pose = RigPose::neutral(rig.role_count());
        rig_pose.rotations[rig.role("hips").unwrap()] = Vec3::new(0.0, 90.0, 0.0);
        rig_pose.rotations[rig.role("head").unwrap()] = Vec3::new(90.0, 0.0, 0.0);
        let mut pose = Pose { locals: Vec::new() };

        rig.apply(&rig_pose, &mut pose);

        // The head tips "forward", and forward has turned with the hips from +Z to +X.
        let head_up = pose
            .world_rotation(&model, 1)
            .rotate(Vec3::new(0.0, 1.0, 0.0));
        assert_vec3_near(head_up, Vec3::new(1.0, 0.0, 0.0));
    }

    /// A hand-built skeleton: joints in a straight line, each `step` from its parent.
    fn chain_model(names: &[&str], step: Vec3) -> Model {
        use crate::glb::Node;
        use crate::glb::Transform;

        let nodes = names
            .iter()
            .enumerate()
            .map(|(index, name)| Node {
                name: (*name).to_string(),
                parent: index.checked_sub(1),
                children: if index + 1 < names.len() {
                    vec![index + 1]
                } else {
                    Vec::new()
                },
                rest: Transform {
                    translation: if index == 0 { Vec3::ZERO } else { step },
                    ..Transform::IDENTITY
                },
            })
            .collect::<Vec<_>>();
        Model {
            node_order: (0..nodes.len()).collect(),
            nodes,
            ..Model::default()
        }
    }

    fn leg_rig() -> (Model, Rig) {
        let model = chain_model(&["thigh", "shin", "foot"], Vec3::new(0.0, -1.0, 0.0));
        let roles = BTreeMap::from([
            ("upper_leg_l".to_string(), "thigh".to_string()),
            ("lower_leg_l".to_string(), "shin".to_string()),
            ("foot_l".to_string(), "foot".to_string()),
        ]);
        let rig = Rig::new(&model, &Pose::bind(&model), &roles).unwrap();
        (model, rig)
    }

    /// Degrees a joint has turned about the vertical axis, read from its pose.
    fn yaw_of(model: &Model, pose: &Pose, node: usize) -> f32 {
        let forward = pose
            .world_rotation(model, node)
            .rotate(Vec3::new(0.0, 0.0, 1.0));
        forward.x.atan2(forward.z).to_degrees()
    }

    #[test]
    fn knee_spin_is_moved_up_to_the_hip() {
        let (model, rig) = leg_rig();
        let mut rig_pose = RigPose::neutral(rig.role_count());
        // The pose asks the shin to spin 40 degrees about its length.
        rig_pose.rotations[rig.role("lower_leg_l").unwrap()] = Vec3::new(0.0, 40.0, 0.0);
        let mut pose = Pose { locals: Vec::new() };

        rig.apply(&rig_pose, &mut pose);

        // The thigh now carries the spin, the knee itself has none, and the
        // foot still points where the pose wanted.
        assert!((yaw_of(&model, &pose, 0) - 40.0).abs() < 0.01);
        let knee = pose.locals[1].rotation.to_rotation_vector_degrees();
        assert!(knee.length() < 0.01, "knee: {knee:?}");
        assert!((yaw_of(&model, &pose, 2) - 40.0).abs() < 0.01);
    }

    #[test]
    fn knee_bend_is_left_alone() {
        let (model, rig) = leg_rig();
        let mut rig_pose = RigPose::neutral(rig.role_count());
        rig_pose.rotations[rig.role("lower_leg_l").unwrap()] = Vec3::new(60.0, 0.0, 0.0);
        let mut pose = Pose { locals: Vec::new() };

        rig.apply(&rig_pose, &mut pose);

        let thigh = pose.locals[0].rotation.to_rotation_vector_degrees();
        assert!(thigh.length() < 0.01, "thigh: {thigh:?}");
        let knee = pose.locals[1].rotation.to_rotation_vector_degrees();
        assert_vec3_near(knee, Vec3::new(60.0, 0.0, 0.0));
        assert!(yaw_of(&model, &pose, 2).abs() < 0.01);
    }

    #[test]
    fn ankle_keeps_a_little_spin_and_passes_the_rest_up() {
        let (model, rig) = leg_rig();
        let mut rig_pose = RigPose::neutral(rig.role_count());
        rig_pose.rotations[rig.role("foot_l").unwrap()] = Vec3::new(0.0, 50.0, 0.0);
        let mut pose = Pose { locals: Vec::new() };

        rig.apply(&rig_pose, &mut pose);

        // The foot points where it was asked to, but only 18 degrees of that
        // is at the ankle; the other 32 came from the hip.
        assert!((yaw_of(&model, &pose, 2) - 50.0).abs() < 0.01);
        let ankle = pose.locals[2].rotation.to_rotation_vector_degrees();
        assert_vec3_near(ankle, Vec3::new(0.0, ANKLE_TWIST_LIMIT, 0.0));
        assert!((yaw_of(&model, &pose, 0) - 32.0).abs() < 0.01);
    }

    #[test]
    fn forearm_helper_takes_part_of_the_hands_twist() {
        // lower arm -> hand along +X, with the helper also a child of the lower arm.
        let mut model = chain_model(&["forearm", "hand"], Vec3::new(1.0, 0.0, 0.0));
        model.nodes.push(crate::glb::Node {
            name: "forearm_turn".to_string(),
            parent: Some(0),
            children: Vec::new(),
            rest: crate::glb::Transform {
                translation: Vec3::new(0.5, 0.0, 0.0),
                ..crate::glb::Transform::IDENTITY
            },
        });
        model.nodes[0].children.push(2);
        model.node_order = vec![0, 1, 2];
        // An upper arm is needed for the rig to recognise the limb.
        let roles = BTreeMap::from([
            ("upper_arm_l".to_string(), "forearm".to_string()),
            ("lower_arm_l".to_string(), "forearm".to_string()),
            ("hand_l".to_string(), "hand".to_string()),
            ("lower_arm_twist_l".to_string(), "forearm_turn".to_string()),
        ]);
        let rig = Rig::new(&model, &Pose::bind(&model), &roles).unwrap();
        let mut rig_pose = RigPose::neutral(rig.role_count());
        // The hand turns 60 degrees about the arm's length and bends 20 at the wrist.
        rig_pose.rotations[rig.role("hand_l").unwrap()] =
            (Quat::from_rotation_vector_degrees(Vec3::new(60.0, 0.0, 0.0))
                * Quat::from_rotation_vector_degrees(Vec3::new(0.0, 0.0, 20.0)))
            .to_rotation_vector_degrees();
        let mut pose = Pose { locals: Vec::new() };

        rig.apply(&rig_pose, &mut pose);

        let helper = pose.locals[2].rotation.to_rotation_vector_degrees();
        assert_vec3_near(helper, Vec3::new(60.0 * LOWER_ARM_HELPER, 0.0, 0.0));
    }

    #[test]
    fn root_offset_moves_the_hips() {
        let (_, rig) = strip_rig(0.0);
        let mut rig_pose = RigPose::neutral(rig.role_count());
        rig_pose.root_offset = Vec3::new(0.0, 0.25, 0.0);
        let mut pose = Pose { locals: Vec::new() };

        rig.apply(&rig_pose, &mut pose);

        assert_vec3_near(pose.locals[0].translation, Vec3::new(0.0, 0.25, 0.0));
    }

    #[test]
    fn unknown_joint_is_reported_with_its_role() {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
        let roles = BTreeMap::from([("head".to_string(), "skull".to_string())]);

        let err = Rig::new(&model, &Pose::bind(&model), &roles).unwrap_err();

        assert_eq!(
            err.to_string(),
            "rig role \"head\" names missing joint \"skull\""
        );
    }
}
