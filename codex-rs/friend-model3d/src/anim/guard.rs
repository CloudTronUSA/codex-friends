//! Keeping the hands out of the body while one action gives way to another.
//!
//! Each action is fitted so that its hands stay clear of the body, but the
//! way from one action's pose to another's is made at run time, joint by
//! joint, and can carry a hand straight through the trunk: unfolding the arms
//! into a wave, say. Two things prevent that while a change is under way:
//!
//! - **The hands go round.** A hand's way from where it was to where the new
//!   action has it is measured round the trunk (angle about the body's
//!   upright axis, distance out from it, and height) rather than joint by
//!   joint, so it sweeps round in front of the body instead of cutting
//!   through, and the arm is bent to put it there.
//! - **Not across the face.** The viewer stands in front, so a hand hides
//!   the face whenever it is within the head's width and above the chin,
//!   however far out in front it is. A hand with some way still to go is
//!   held below the chin while it is within that width, and rises only as
//!   it clears to the side.
//! - **Nothing ends up inside.** Any hand still inside the body is moved out
//!   to its surface. Both ends of a change are clear, so this fades in and
//!   out by itself.

use std::collections::BTreeMap;

use super::body::BodyShape;
use super::body::PartPose;
use crate::glb::Model;
use crate::math::Quat;
use crate::math::Vec3;
use crate::math::smoothstep;
use crate::skeleton::Pose;
use crate::skeleton::forward_kinematics;

// Lengths here are shares of the character's height, for a figure of
// ordinary human proportions.

/// How far below the head joint the chin is, and how far below the chin the
/// wrist of a hand crossing in front of the body is kept. The fingers reach
/// a hand's length above the wrist, so the wrist crosses at about the
/// collarbone.
const CHIN_BELOW_HEAD_JOINT: f32 = 0.01073;
const FACE_CLEARANCE: f32 = 0.07508;
/// Half the width a hand must be clear of to be beside the head rather than
/// in front of it, and the further distance over which it is let rise.
const HEAD_HALF_WIDTH: f32 = 0.08044;
const CLEARING: f32 = 0.08044;
/// How much of its way a hand must still have to go to count as travelling.
const STILL_TRAVELLING: f32 = 0.05363;

/// How far off the line from shoulder to wrist an elbow has to be before
/// its side is taken at all, and before it is taken fully.
const STRAIGHT_ARM: f32 = 0.002681;
const BENT_ARM: f32 = 0.02145;

/// How close to dead straight about its hinge, in radians, a knee is taken
/// to have no bend of its own to keep.
const DEAD_STRAIGHT: f32 = 0.01;

/// Sizes of the balls standing in for the wrist and palm.
const WRIST_RADIUS: f32 = 0.01502;
const PALM_RADIUS: f32 = 0.01609;

#[derive(Clone, Copy, Debug)]
struct Arm {
    upper: usize,
    lower: usize,
    hand: usize,
    knuckles: usize,
    /// Which way the middle joint gives when the limb is too straight to
    /// say: for an arm, back and a little out and down; for a leg, forward.
    natural: Vec3,
}

#[derive(Clone, Debug, Default)]
pub struct HandGuard {
    body: BodyShape,
    /// Solid parts as (role, joint).
    parts: Vec<(String, usize)>,
    arms: Vec<Arm>,
    legs: Vec<Arm>,
    /// Joint the body's upright axis runs through.
    trunk: Option<usize>,
    head: Option<usize>,
    /// Each joint's world rotation at rest.
    rest_rotations: Vec<Quat>,
}

impl HandGuard {
    /// `left_out` names joints whose share of the mesh is no obstacle (hair).
    pub fn new(
        model: &Model,
        rest: &Pose,
        roles: &BTreeMap<String, String>,
        left_out: &[String],
    ) -> Self {
        let body = BodyShape::fit(model, rest, roles, left_out);
        let node = |role: &str| roles.get(role).and_then(|name| model.node_index(name));
        let parts = body
            .roles()
            .filter_map(|role| Some((role.to_string(), node(role)?)))
            .collect();
        let arms = ["l", "r"]
            .iter()
            .filter_map(|side| {
                Some(Arm {
                    upper: node(&format!("upper_arm_{side}"))?,
                    lower: node(&format!("lower_arm_{side}"))?,
                    hand: node(&format!("hand_{side}"))?,
                    knuckles: node(&format!("middle_0_{side}"))?,
                    natural: Vec3::new(if *side == "l" { 0.5 } else { -0.5 }, -0.2, -1.0),
                })
            })
            .collect();
        // Legs are limbs of the same kind: thigh, shin and foot.
        let legs = ["l", "r"]
            .iter()
            .filter_map(|side| {
                let foot = node(&format!("foot_{side}"))?;
                Some(Arm {
                    upper: node(&format!("upper_leg_{side}"))?,
                    lower: node(&format!("lower_leg_{side}"))?,
                    hand: foot,
                    knuckles: foot,
                    natural: Vec3::new(if *side == "l" { 0.1 } else { -0.1 }, 0.0, 1.0),
                })
            })
            .collect();
        let trunk = ["upper_chest", "chest", "spine", "hips"]
            .into_iter()
            .find_map(node);
        let head = node("head");
        let (mut rest_rotations, mut positions) = (Vec::new(), Vec::new());
        forward_kinematics(model, rest, &mut rest_rotations, &mut positions);
        Self {
            body,
            parts,
            arms,
            legs,
            trunk,
            head,
            rest_rotations,
        }
    }

    /// Where both wrists are in `pose`, for judging how far the hands have
    /// to travel.
    pub fn wrists(
        &self,
        model: &Model,
        pose: &Pose,
        rotations: &mut Vec<Quat>,
        positions: &mut Vec<Vec3>,
    ) -> Vec<Vec3> {
        forward_kinematics(model, pose, rotations, positions);
        self.arms.iter().map(|arm| positions[arm.hand]).collect()
    }

    /// How each hand in `here` differs from the same hand in `there`, as
    /// measured round the trunk: (angle in radians, distance out, height).
    pub fn way_round(
        &self,
        model: &Model,
        here: &Pose,
        there: &Pose,
        rotations: &mut Vec<Quat>,
        positions: &mut Vec<Vec3>,
    ) -> Vec<Vec3> {
        let Some(trunk) = self.trunk else {
            return Vec::new();
        };
        forward_kinematics(model, there, rotations, positions);
        let to: Vec<Vec3> = self
            .arms
            .iter()
            .map(|arm| round_trunk(positions[arm.hand] - positions[trunk]))
            .collect();
        forward_kinematics(model, here, rotations, positions);
        self.arms
            .iter()
            .zip(&to)
            .map(|(arm, to)| {
                let from = round_trunk(positions[arm.hand] - positions[trunk]);
                let mut way = from - *to;
                // The short way round.
                way.x = (way.x + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                    - std::f32::consts::PI;
                way
            })
            .collect()
    }

    /// Put each hand of `pose` where the new action alone (`action_pose`)
    /// has it, plus what is left of its way round the trunk.
    pub fn go_round(
        &self,
        model: &Model,
        pose: &mut Pose,
        action_pose: &Pose,
        left_to_go: &[Vec3],
        rotations: &mut Vec<Quat>,
        positions: &mut Vec<Vec3>,
    ) {
        let Some(trunk) = self.trunk else {
            return;
        };
        if left_to_go.len() != self.arms.len() {
            return;
        }
        forward_kinematics(model, action_pose, rotations, positions);
        let wanted: Vec<Vec3> = self
            .arms
            .iter()
            .zip(left_to_go)
            .map(|(arm, left)| round_trunk(positions[arm.hand] - positions[trunk]) + *left)
            .collect();
        forward_kinematics(model, pose, rotations, positions);
        let chin = self.head.map(|head| {
            positions[head].y - positions[trunk].y - CHIN_BELOW_HEAD_JOINT * model.height
        });
        for ((arm, wanted), left) in self.arms.iter().zip(&wanted).zip(left_to_go) {
            let mut wanted = *wanted;
            if let Some(chin) = chin {
                wanted.z = below_the_face(wanted, *left, chin, model.height);
            }
            let target = positions[trunk] + from_round_trunk(wanted);
            reach(model, pose, rotations, positions, arm, target);
        }
    }

    /// Hold the feet of `pose` where the action alone (`action_pose`) has
    /// them, bending the legs to suit.
    ///
    /// While one action gives way to another the legs are a blend of the
    /// two, joint by joint, and nothing in a blend of joints keeps a foot
    /// on its spot: the hips move and the feet slide. The action being
    /// entered says where the feet stand, so they are put there.
    pub fn plant_feet(
        &self,
        model: &Model,
        pose: &mut Pose,
        action_pose: &Pose,
        rotations: &mut Vec<Quat>,
        positions: &mut Vec<Vec3>,
    ) {
        if self.legs.is_empty() {
            return;
        }
        forward_kinematics(model, action_pose, rotations, positions);
        let wanted: Vec<(Vec3, Quat)> = self
            .legs
            .iter()
            .map(|leg| (positions[leg.hand], rotations[leg.hand]))
            .collect();
        forward_kinematics(model, pose, rotations, positions);
        for (leg, (ankle, lying)) in self.legs.iter().zip(&wanted) {
            hold_foot(
                model,
                pose,
                rotations,
                positions,
                &self.rest_rotations,
                leg,
                *ankle,
            );
            // The foot lies as the action has it, whatever the shin now does.
            if let Some(parent) = model.nodes[leg.hand].parent {
                let shin = pose.world_rotation(model, parent);
                pose.locals[leg.hand].rotation = (shin.conjugate() * *lying).normalized();
            }
        }
    }

    /// The deepest either wrist, palm or elbow of `pose` is inside the body.
    pub fn depth(
        &self,
        model: &Model,
        pose: &Pose,
        rotations: &mut Vec<Quat>,
        positions: &mut Vec<Vec3>,
    ) -> f32 {
        if self.body.is_empty() {
            return 0.0;
        }
        forward_kinematics(model, pose, rotations, positions);
        let pose_of = |role: &str| {
            let (_, node) = self.parts.iter().find(|(name, _)| name == role)?;
            Some(PartPose {
                position: positions[*node],
                rotation: (rotations[*node] * self.rest_rotations[*node].conjugate()).normalized(),
            })
        };
        let mut deepest = 0.0f32;
        for arm in &self.arms {
            let wrist = positions[arm.hand];
            let palm = wrist + (positions[arm.knuckles] - wrist) * 0.6;
            for point in [wrist, palm, positions[arm.lower]] {
                deepest = deepest.max(self.body.push_out(point, 0.0, pose_of).length());
            }
        }
        deepest
    }

    /// Move any hand that is inside the body out of it, bending its arm.
    /// `strength` scales how far it is moved; the caller lets it fall to
    /// nothing as a change completes, so that the guard hands the body over
    /// to the action exactly as the action has it.
    pub fn apply(
        &self,
        model: &Model,
        pose: &mut Pose,
        rotations: &mut Vec<Quat>,
        positions: &mut Vec<Vec3>,
        strength: f32,
    ) {
        if self.body.is_empty() || self.arms.is_empty() || strength <= 0.0 {
            return;
        }
        forward_kinematics(model, pose, rotations, positions);
        let pose_of = |role: &str| {
            let (_, node) = self.parts.iter().find(|(name, _)| name == role)?;
            Some(PartPose {
                position: positions[*node],
                rotation: (rotations[*node] * self.rest_rotations[*node].conjugate()).normalized(),
            })
        };
        for arm in &self.arms {
            let wrist = positions[arm.hand];
            let palm = wrist + (positions[arm.knuckles] - wrist) * 0.6;
            let at_wrist = self
                .body
                .push_out(wrist, WRIST_RADIUS * model.height, pose_of);
            let at_palm = self
                .body
                .push_out(palm, PALM_RADIUS * model.height, pose_of);
            let push = if at_palm.length() > at_wrist.length() {
                at_palm
            } else {
                at_wrist
            };
            // An elbow inside the body swings round the arm until it is out.
            let elbow = positions[arm.lower];
            let at_elbow = self.body.push_out(elbow, 0.0, pose_of);
            if push.length() < 1e-5 && at_elbow.length() < 1e-5 {
                continue;
            }
            let toward = (at_elbow.length() > 1e-5)
                .then(|| elbow + at_elbow * (1.5 * strength) - positions[arm.upper]);
            let target = wrist + push * strength;
            reach_toward(model, pose, rotations, positions, arm, target, toward);
        }
    }
}

/// The height at which a hand on its way round the trunk should be, given
/// where it would be (`at`, in trunk measure), how much of its way is left,
/// the height of the chin and the height of the whole character: a hand in
/// front of the body with some way still to go is kept below the chin, so it
/// never crosses the face.
fn below_the_face(at: Vec3, left: Vec3, chin: f32, height: f32) -> f32 {
    // Within the head's width as the viewer sees it, fading as it clears.
    let sideways = (at.y * at.x.sin()).abs();
    let beside = HEAD_HALF_WIDTH * height;
    let in_front = 1.0 - smoothstep(beside, beside + CLEARING * height, sideways);
    // Still travelling: more than a little left, measured along the way.
    let remaining = Vec3::new(left.x * at.y, left.y, left.z).length();
    let travelling = smoothstep(0.0, STILL_TRAVELLING * height, remaining);
    let ceiling = chin - FACE_CLEARANCE * height;
    let over = (at.z - ceiling).max(0.0);
    at.z - over * in_front * travelling
}

/// Put a leg's ankle on `target` by bending the knee about its own hinge and
/// swinging the whole leg at the hip.
///
/// The correction asked for is small, a few centimetres, and the leg is
/// nearly straight, which is exactly where working the knee's direction out
/// from where the joints lie fails: a straight leg lies in no plane, and the
/// solver that suits an arm swivels thigh and shin about their own length.
/// A knee is a hinge across the leg; that axis is known from the shin itself
/// however straight the leg is. The knee is bent about it by what the
/// distance from hip to ankle needs, then the leg is swung, the shortest
/// way, to point at the target. With the ankle already on target nothing
/// changes.
fn hold_foot(
    model: &Model,
    pose: &mut Pose,
    rotations: &[Quat],
    positions: &[Vec3],
    rest_rotations: &[Quat],
    leg: &Arm,
    target: Vec3,
) {
    let (hip, knee, ankle) = (
        positions[leg.upper],
        positions[leg.lower],
        positions[leg.hand],
    );
    let (thigh, shin) = (knee - hip, ankle - knee);
    let to_target = target - hip;
    if thigh.length() < 1e-4 || shin.length() < 1e-4 || to_target.length() < 1e-5 {
        return;
    }
    let longest = (thigh.length() + shin.length()) * 0.999;
    let shortest = (thigh.length() - shin.length()).abs() * 1.001 + 1e-4;
    let distance = to_target.length().clamp(shortest, longest);
    let from_rest = |node: usize| (rotations[node] * rest_rotations[node].conjugate()).normalized();
    let hinge = from_rest(leg.lower)
        .rotate(Vec3::new(1.0, 0.0, 0.0))
        .normalized();
    // Turning the shin by an angle about the hinge leaves the hip-to-ankle
    // distance squared at `fixed + 2 * swing * cos(angle - straightest)`.
    let along_hinge = hinge * hinge.dot(shin);
    let across = shin - along_hinge;
    let (cosine, sine) = (thigh.dot(across), thigh.dot(hinge.cross(across)));
    let swing = (cosine * cosine + sine * sine).sqrt();
    if swing < 1e-8 {
        return;
    }
    let fixed = thigh.dot(thigh) + shin.dot(shin) + 2.0 * thigh.dot(along_hinge);
    let straightest = sine.atan2(cosine);
    let off_straight = ((distance * distance - fixed) / (2.0 * swing))
        .clamp(-1.0, 1.0)
        .acos();
    // The knee stays bent the way it is; a leg dead straight bends the way
    // a knee does, the ankle going back.
    let front = from_rest(leg.upper).rotate(Vec3::new(0.0, 0.0, 1.0));
    let side = if straightest.abs() > DEAD_STRAIGHT {
        -straightest.signum()
    } else if hinge.cross(shin).dot(front) < 0.0 {
        1.0
    } else {
        -1.0
    };
    let bend = Quat::from_axis_angle(hinge, straightest + side * off_straight);
    let bent_ankle = knee + bend.rotate(shin);
    let turn_upper = Quat::from_to((bent_ankle - hip).normalized(), to_target.normalized());
    let turn_lower = (turn_upper * bend).normalized();

    let parent_of = |node: usize| model.nodes[node].parent.map(|parent| rotations[parent]);
    let upper_parent = parent_of(leg.upper).unwrap_or(Quat::IDENTITY);
    let lower_parent = (turn_upper * parent_of(leg.lower).unwrap_or(Quat::IDENTITY)).normalized();
    pose.locals[leg.upper].rotation =
        (upper_parent.conjugate() * turn_upper * rotations[leg.upper]).normalized();
    pose.locals[leg.lower].rotation =
        (lower_parent.conjugate() * turn_lower * rotations[leg.lower]).normalized();
}

/// The turn that takes a bone pointing along `from` with its hinge axis
/// `from_hinge` to pointing along `to` with hinge axis `to_hinge`. Each
/// hinge axis is at right angles to its bone.
fn turn_with_hinge(from: Vec3, from_hinge: Vec3, to: Vec3, to_hinge: Vec3) -> Quat {
    let point = Quat::from_to(from, to);
    let carried = point.rotate(from_hinge);
    let angle = carried.cross(to_hinge).dot(to).atan2(carried.dot(to_hinge));
    (Quat::from_axis_angle(to, angle) * point).normalized()
}

/// A point relative to the trunk as (angle about the upright axis from
/// straight ahead, distance out from the axis, height).
fn round_trunk(offset: Vec3) -> Vec3 {
    Vec3::new(
        offset.x.atan2(offset.z),
        (offset.x * offset.x + offset.z * offset.z).sqrt(),
        offset.y,
    )
}

fn from_round_trunk(round: Vec3) -> Vec3 {
    let out = round.y.max(0.0);
    Vec3::new(out * round.x.sin(), round.z, out * round.x.cos())
}

/// Bend an arm so its wrist is at `target`, keeping the elbow on the side it
/// is on and the hand's angle on the forearm.
fn reach(
    model: &Model,
    pose: &mut Pose,
    rotations: &[Quat],
    positions: &[Vec3],
    arm: &Arm,
    target: Vec3,
) {
    reach_toward(model, pose, rotations, positions, arm, target, None);
}

/// As [`reach`], with the elbow bent toward `toward` (a direction from the
/// shoulder) rather than kept where it is.
fn reach_toward(
    model: &Model,
    pose: &mut Pose,
    rotations: &[Quat],
    positions: &[Vec3],
    arm: &Arm,
    target: Vec3,
    toward: Option<Vec3>,
) {
    let (shoulder, elbow, wrist) = (
        positions[arm.upper],
        positions[arm.lower],
        positions[arm.hand],
    );
    let (upper_length, lower_length) = ((elbow - shoulder).length(), (wrist - elbow).length());
    let to_target = target - shoulder;
    let longest = (upper_length + lower_length) * 0.999;
    let shortest = (upper_length - lower_length).abs() * 1.001 + 1e-4;
    let distance = to_target.length().clamp(shortest, longest);
    if upper_length < 1e-4 || lower_length < 1e-4 || to_target.length() < 1e-5 {
        return;
    }
    let axis = to_target.normalized();
    let along = (upper_length * upper_length - lower_length * lower_length + distance * distance)
        / (2.0 * distance);
    let off = (upper_length * upper_length - along * along)
        .max(0.0)
        .sqrt();
    let bend = toward.unwrap_or(elbow - shoulder);
    let aside = bend - axis * bend.dot(axis);
    // A straight arm does not say which way its elbow gives: what little
    // sideways there is to go by is noise, and following it would throw the
    // elbow to an arbitrary side for a frame. The straighter the arm, the
    // more the elbow goes the way an elbow naturally does: back, and a
    // little out and down.
    let natural = arm.natural - axis * arm.natural.dot(axis);
    let trusted = smoothstep(
        STRAIGHT_ARM * model.height,
        BENT_ARM * model.height,
        aside.length(),
    );
    let mut direction = Vec3::ZERO;
    if aside.length() > 1e-6 {
        direction = direction + aside.normalized() * trusted;
    }
    if natural.length() > 1e-6 {
        direction = direction + natural.normalized() * (1.0 - trusted);
    }
    if direction.length() < 1e-5 {
        return;
    }
    let aside = direction;
    let new_elbow = shoulder + axis * along + aside.normalized() * off;
    let new_wrist = shoulder + axis * distance;

    let (old_upper, old_lower) = (
        (elbow - shoulder).normalized(),
        (wrist - elbow).normalized(),
    );
    let (new_upper, new_lower) = (
        (new_elbow - shoulder).normalized(),
        (new_wrist - new_elbow).normalized(),
    );
    // An elbow is a hinge. Each bone is turned so that it points the new way
    // *and* the hinge's axis goes where the new bend puts it; turning each
    // bone the shortest way instead leaves the two disagreeing about the
    // axis, which shows as an arm twisted at the elbow.
    let (old_hinge, new_hinge) = (old_upper.cross(old_lower), new_upper.cross(new_lower));
    let (turn_upper, turn_lower) = if old_hinge.length() > 0.05 && new_hinge.length() > 0.05 {
        let (old_hinge, new_hinge) = (old_hinge.normalized(), new_hinge.normalized());
        (
            turn_with_hinge(old_upper, old_hinge, new_upper, new_hinge),
            turn_with_hinge(old_lower, old_hinge, new_lower, new_hinge),
        )
    } else {
        // Straight, or as good as: there is no hinge axis to keep.
        let turn_upper = Quat::from_to(old_upper, new_upper);
        let carried = turn_upper.rotate(old_lower).normalized();
        (
            turn_upper,
            (Quat::from_to(carried, new_lower) * turn_upper).normalized(),
        )
    };

    let parent_of = |node: usize| model.nodes[node].parent.map(|parent| rotations[parent]);
    let upper_parent = parent_of(arm.upper).unwrap_or(Quat::IDENTITY);
    // Whatever lies between the upper arm and the forearm turns with the upper arm.
    let lower_parent = (turn_upper * parent_of(arm.lower).unwrap_or(Quat::IDENTITY)).normalized();
    pose.locals[arm.upper].rotation =
        (upper_parent.conjugate() * turn_upper * rotations[arm.upper]).normalized();
    pose.locals[arm.lower].rotation =
        (lower_parent.conjugate() * turn_lower * rotations[arm.lower]).normalized();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bone_turned_with_its_hinge_takes_both_where_they_should_go() {
        // An upper arm hanging down with the elbow's axis pointing left is
        // swung forward, the axis now to point up.
        let (from, from_hinge) = (Vec3::new(0.0, -1.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        let (to, to_hinge) = (Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.0));

        let turn = turn_with_hinge(from, from_hinge, to, to_hinge);

        assert!((turn.rotate(from) - to).length() < 1e-5);
        assert!((turn.rotate(from_hinge) - to_hinge).length() < 1e-5);
        // The shortest turn alone would have left the axis pointing left.
        let shortest = Quat::from_to(from, to);
        assert!((shortest.rotate(from_hinge) - to_hinge).length() > 1.0);
    }

    #[test]
    fn a_point_survives_the_trip_into_trunk_measure_and_back() {
        let point = Vec3::new(0.2, 0.3, -0.1);
        let back = from_round_trunk(round_trunk(point));
        assert!((back - point).length() < 1e-5, "{back:?}");
    }

    #[test]
    fn a_hand_crossing_in_front_is_kept_below_the_chin_until_it_arrives() {
        // A figure 1.865 tall, its chin 0.2 above the middle of its trunk.
        let (chin, height) = (0.2, 1.865);
        let far_to_go = Vec3::new(1.0, 0.0, 0.1);
        // Straight ahead at head height, with a long way still to go.
        let crossing = below_the_face(Vec3::new(0.0, 0.3, 0.35), far_to_go, chin, height);
        assert!(
            (crossing - (chin - FACE_CLEARANCE * height)).abs() < 1e-5,
            "{crossing}"
        );
        // Well out to the side at the same height: left alone.
        let beside = below_the_face(Vec3::new(1.3, 0.4, 0.35), far_to_go, chin, height);
        assert!((beside - 0.35).abs() < 1e-5, "{beside}");
        // Arrived: wherever the action has the hand, it stays.
        let arrived = below_the_face(Vec3::new(0.0, 0.3, 0.35), Vec3::ZERO, chin, height);
        assert!((arrived - 0.35).abs() < 1e-5, "{arrived}");
    }

    #[test]
    fn half_way_round_from_one_side_to_the_other_is_out_in_front() {
        // Hands either side of the body, 0.2 out, at the same height.
        let left = round_trunk(Vec3::new(0.2, 0.0, 0.0));
        let right = round_trunk(Vec3::new(-0.2, 0.0, 0.0));
        // Straight between them is the middle of the body; half way round
        // is as far out as they are, in front.
        let half_way = from_round_trunk(left + (right - left) * 0.5);
        assert!(
            half_way.x.abs() < 1e-5 && (half_way.z - 0.2).abs() < 1e-5,
            "{half_way:?}"
        );
    }
}
