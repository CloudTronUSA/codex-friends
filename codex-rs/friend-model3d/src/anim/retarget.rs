//! Converts a motion-capture recording into an action for a character's rig.
//!
//! The recording's skeleton and the character's differ in proportions, joint
//! count and rest pose (recordings rest in a T-pose; a character may rest with
//! its arms down). Retargeting therefore works in world space:
//!
//! 1. For each frame, take how far every recorded joint has turned from its
//!    rest pose.
//! 2. Apply that turn to the matching bone of the character, after a fixed
//!    correction that lines the two rest poses up by bone direction.
//! 3. Express the result as each role's rotation relative to its parent role,
//!    which is what the rig stores.
//!
//! The performer's average facing direction is turned to the front, sideways
//! drift is removed so the character stays in place, and height changes
//! (crouches, hops) are scaled by leg length.

use std::collections::BTreeMap;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;

use super::body::BodyShape;
use super::body::PartPose;
use super::bvh::Bvh;
use super::clip::ClipFile;
use crate::glb::Model;
use crate::math::Quat;
use crate::math::Vec3;
use crate::math::smoothstep;
use crate::skeleton::Pose;
use crate::skeleton::forward_kinematics;

/// Length of the averaging window that separates slow turns of the body
/// (removed) from quick twists (kept).
const TURN_WINDOW_SECONDS: f32 = 1.5;

/// Sizes of the balls that stand in for parts of the arm when keeping it
/// out of the body, as shares of the character's height.
const WRIST_RADIUS: f32 = 0.01502;
const PALM_RADIUS: f32 = 0.01609;
const KNUCKLE_RADIUS: f32 = 0.0118;
// The upper arm and forearm lie against the body all the time, so only
// their middle lines are kept out of it. Keeping their full thickness clear
// would hold the elbows out from the sides, further still over thick clothes.
const ELBOW_RADIUS: f32 = 0.0;
const FOREARM_RADIUS: f32 = 0.005363;
/// Length taken for a palm when the rig has no finger joints to measure it by.
const PALM_LENGTH: f32 = 0.0429;
/// Furthest the hips may travel from their average place when the options
/// set no limit.
const SWAY_LIMIT: f32 = 0.1609;

/// Degrees a planted foot's toes are turned out.
const PLANTED_TOE_OUT: f32 = 7.0;

/// How deep a performer's trunk is front to back, as a share of its width.
const TRUNK_DEPTH: f32 = 0.6;
/// Distances from the performer's trunk, in shoulder half-widths, within
/// which a hand is placed by the trunk and beyond which it is left to the
/// copied arm angles.
const NEAR_BODY: (f32, f32) = (0.5, 1.2);

/// How one rig role is driven by a recording.
#[derive(Clone, Copy, Debug)]
pub struct RoleSource {
    pub role: &'static str,
    /// Joint in the recording that drives this role.
    pub joint: &'static str,
    /// Role this bone points at; used to line up the two rest poses.
    pub aim: Option<&'static str>,
    /// With no `aim`, whether to reuse the parent role's rest-pose correction
    /// (for end bones such as hands and the head) or to use none.
    pub inherit: bool,
}

const fn source(
    role: &'static str,
    joint: &'static str,
    aim: Option<&'static str>,
    inherit: bool,
) -> RoleSource {
    RoleSource {
        role,
        joint,
        aim,
        inherit,
    }
}

/// Joint names used by BVH conversions of the CMU motion-capture database.
pub const CMU_SOURCES: &[RoleSource] = &[
    source("hips", "Hips", None, false),
    // The trunk takes no rest-pose correction. Both skeletons rest standing
    // upright, but each places its spine and collar joints along its own
    // curve; lining those up bone by bone would bend the character's back
    // into the performer's shape.
    source("spine", "LowerBack", None, false),
    source("chest", "Spine", None, false),
    source("upper_chest", "Spine1", None, false),
    source("neck", "Neck1", None, false),
    source("head", "Head", None, false),
    source("shoulder_l", "LeftShoulder", None, false),
    source("upper_arm_l", "LeftArm", Some("lower_arm_l"), false),
    source("lower_arm_l", "LeftForeArm", Some("hand_l"), false),
    source("hand_l", "LeftHand", None, true),
    source("shoulder_r", "RightShoulder", None, false),
    source("upper_arm_r", "RightArm", Some("lower_arm_r"), false),
    source("lower_arm_r", "RightForeArm", Some("hand_r"), false),
    source("hand_r", "RightHand", None, true),
    source("upper_leg_l", "LeftUpLeg", Some("lower_leg_l"), false),
    source("lower_leg_l", "LeftLeg", Some("foot_l"), false),
    // Feet take no rest-pose correction: both skeletons rest with the sole
    // flat on the ground, but place the ankle and toe joints differently, so
    // lining up their ankle-to-toe directions would tilt the foot.
    source("foot_l", "LeftFoot", None, false),
    source("toes_l", "LeftToeBase", None, true),
    source("upper_leg_r", "RightUpLeg", Some("lower_leg_r"), false),
    source("lower_leg_r", "RightLeg", Some("foot_r"), false),
    source("foot_r", "RightFoot", None, false),
    source("toes_r", "RightToeBase", None, true),
];

/// Joint names of Mixamo skeletons, with the `mixamorig` prefix removed.
pub const MIXAMO_SOURCES: &[RoleSource] = &[
    source("hips", "Hips", None, false),
    source("spine", "Spine", None, false),
    source("chest", "Spine1", None, false),
    source("upper_chest", "Spine2", None, false),
    source("neck", "Neck", None, false),
    source("head", "Head", None, false),
    source("shoulder_l", "LeftShoulder", None, false),
    source("upper_arm_l", "LeftArm", Some("lower_arm_l"), false),
    source("lower_arm_l", "LeftForeArm", Some("hand_l"), false),
    source("hand_l", "LeftHand", None, true),
    source("shoulder_r", "RightShoulder", None, false),
    source("upper_arm_r", "RightArm", Some("lower_arm_r"), false),
    source("lower_arm_r", "RightForeArm", Some("hand_r"), false),
    source("hand_r", "RightHand", None, true),
    source("upper_leg_l", "LeftUpLeg", Some("lower_leg_l"), false),
    source("lower_leg_l", "LeftLeg", Some("foot_l"), false),
    source("foot_l", "LeftFoot", None, false),
    source("toes_l", "LeftToeBase", None, true),
    source("upper_leg_r", "RightUpLeg", Some("lower_leg_r"), false),
    source("lower_leg_r", "RightLeg", Some("foot_r"), false),
    source("foot_r", "RightFoot", None, false),
    source("toes_r", "RightToeBase", None, true),
    // Fingers follow the hand's correction: both skeletons rest with them
    // straight along the arm.
    source("thumb_0_l", "LeftHandThumb1", None, true),
    source("thumb_1_l", "LeftHandThumb2", None, true),
    source("thumb_2_l", "LeftHandThumb3", None, true),
    source("index_0_l", "LeftHandIndex1", None, true),
    source("index_1_l", "LeftHandIndex2", None, true),
    source("index_2_l", "LeftHandIndex3", None, true),
    source("middle_0_l", "LeftHandMiddle1", None, true),
    source("middle_1_l", "LeftHandMiddle2", None, true),
    source("middle_2_l", "LeftHandMiddle3", None, true),
    source("ring_0_l", "LeftHandRing1", None, true),
    source("ring_1_l", "LeftHandRing2", None, true),
    source("ring_2_l", "LeftHandRing3", None, true),
    source("pinky_0_l", "LeftHandPinky1", None, true),
    source("pinky_1_l", "LeftHandPinky2", None, true),
    source("pinky_2_l", "LeftHandPinky3", None, true),
    source("thumb_0_r", "RightHandThumb1", None, true),
    source("thumb_1_r", "RightHandThumb2", None, true),
    source("thumb_2_r", "RightHandThumb3", None, true),
    source("index_0_r", "RightHandIndex1", None, true),
    source("index_1_r", "RightHandIndex2", None, true),
    source("index_2_r", "RightHandIndex3", None, true),
    source("middle_0_r", "RightHandMiddle1", None, true),
    source("middle_1_r", "RightHandMiddle2", None, true),
    source("middle_2_r", "RightHandMiddle3", None, true),
    source("ring_0_r", "RightHandRing1", None, true),
    source("ring_1_r", "RightHandRing2", None, true),
    source("ring_2_r", "RightHandRing3", None, true),
    source("pinky_0_r", "RightHandPinky1", None, true),
    source("pinky_1_r", "RightHandPinky2", None, true),
    source("pinky_2_r", "RightHandPinky3", None, true),
];

/// A value keyed over an action's time, in seconds from its start.
pub type Keys = Vec<(f32, [f32; 3])>;

/// Corrections made by hand to one action, on top of what retargeting gives.
///
/// Each is keyed over the action's time and eased from key to key; before
/// the first key and after the last, the nearest key's value holds, so a
/// correction that comes and goes starts and ends with a zero key, and a
/// single key corrects the whole action.
#[derive(Clone, Debug, Default)]
pub struct Edits {
    /// Extra turn of a role relative to its parent role: a rotation vector
    /// in degrees, added to the role's track. Whatever the role carries
    /// turns with it; feet stay where they are, and hands are placed afresh.
    pub turn: BTreeMap<String, Keys>,
    /// Shift of the left and right wrist, in model units in the chest's
    /// frame: x toward the character's left, y up, z out in front.
    pub hand_l: Keys,
    pub hand_r: Keys,
    /// Pull on the left and right elbow, in the same frame, in model units:
    /// the elbow swings round the line from shoulder to wrist toward where
    /// the pull points, the hand staying put. A downward pull brings a
    /// raised elbow in to the side.
    pub elbow_l: Keys,
    pub elbow_r: Keys,
    /// Shift of the hips, in model units. The feet stay where they are.
    pub hips: Keys,
}

/// A keyed value at a time.
fn keyed(keys: &[(f32, [f32; 3])], time: f32) -> Vec3 {
    let vector = |key: &(f32, [f32; 3])| Vec3::new(key.1[0], key.1[1], key.1[2]);
    let (Some(first), Some(last)) = (keys.first(), keys.last()) else {
        return Vec3::ZERO;
    };
    if time <= first.0 {
        return vector(first);
    }
    if time >= last.0 {
        return vector(last);
    }
    let after = keys
        .iter()
        .position(|key| key.0 > time)
        .unwrap_or(keys.len() - 1)
        .max(1);
    let (from, to) = (&keys[after - 1], &keys[after]);
    let eased = smoothstep(from.0, to.0, time);
    vector(from) + (vector(to) - vector(from)) * eased
}

#[derive(Clone, Debug)]
pub struct RetargetOptions {
    /// First second of the recording to use.
    pub start: f32,
    /// Last second to use; `None` runs to the end.
    pub end: Option<f32>,
    /// Keys per second in the resulting action.
    pub fps: f32,
    /// Speed the recording is played at: below 1 stretches it, which turns a
    /// pose the performer held briefly into one held for longer.
    pub rate: f32,
    pub looping: bool,
    /// Seconds at the end of a looping action over which it is eased back
    /// into its first frame.
    pub loop_blend: f32,
    pub then: Option<String>,
    /// Furthest the hips may travel sideways or forward from their average
    /// place, in model units; by default, about a sixth of the character's
    /// height. A performer who travels further has all travel scaled down to
    /// fit.
    pub sway_limit: Option<f32>,
    /// How many times a light smoothing filter is run over the result.
    pub smoothing_passes: usize,
    /// Scale on how far the feet move sideways from where the performer's
    /// average stance puts them. At 1 a performer standing at rest gives the
    /// character its own rest stance; below 1 narrows wide stances.
    pub stance_width: f32,
    /// Scale on how far the knee of the standing leg is bent. Performers
    /// built for action games stand in a half crouch that reads as squatting
    /// on a slight character; below 1 stands the character up straighter by
    /// raising the hips, leaving the feet where they are.
    pub knee_bend: f32,
    /// Scale on how far the hips travel sideways and front to back over the
    /// feet. A performer's shift of weight moves a small character's whole
    /// body across its frame; below 1 keeps the shift but shrinks the travel.
    pub hip_sway: f32,
    /// Stand the character with its feet planted side by side this far
    /// apart (ankle to ankle, in model units), flat on the ground and
    /// pointing forward with the toes a little out, whatever the
    /// performer's own feet and hips do. Actions that share a planted stance can follow one another
    /// without the feet sliding, and a performer's shuffles and cocked hips
    /// do not carry over.
    pub plant_feet: Option<f32>,
    /// How far hands in front of the body are placed by where the performer's
    /// hands are relative to the trunk, scaled to the character's build,
    /// rather than by copying arm angles, from 0 to 1. Copied angles carry a
    /// broad performer's hands straight through a slight character: folded
    /// arms overshoot, and a hand on the stomach ends up inside it.
    pub hand_placement: f32,
    /// The character's solid shape. With one, wrists, hands, forearms and
    /// elbows are kept outside it.
    pub body: Option<BodyShape>,
    /// Corrections made by hand.
    pub edits: Edits,
    /// How firmly the body is kept turned toward the viewer, from 0 (only the
    /// performer's average facing is turned to the front) to 1 (slow turns of
    /// the body are removed entirely; quick twists remain).
    pub face_front: f32,
}

impl Default for RetargetOptions {
    fn default() -> Self {
        Self {
            start: 0.0,
            end: None,
            fps: 30.0,
            rate: 1.0,
            looping: true,
            loop_blend: 0.6,
            then: None,
            sway_limit: None,
            smoothing_passes: 1,
            stance_width: 1.0,
            knee_bend: 1.0,
            hip_sway: 1.0,
            plant_feet: None,
            hand_placement: 0.0,
            body: None,
            edits: Edits::default(),
            face_front: 0.85,
        }
    }
}

struct Binding {
    role: String,
    /// The character's joint.
    node: usize,
    /// Joint index in the recording.
    source: usize,
    /// Index of the nearest ancestor role in `bindings`.
    parent: Option<usize>,
    /// Turns the character's rest bone direction onto the recording's.
    correction: Quat,
}

/// Retarget part of a recording onto a character.
///
/// `rest` is the pose the rig's zero rotations reproduce, and `roles` maps
/// rig role names to the character's joint names. Roles missing from either
/// side are left unanimated.
pub fn retarget(
    bvh: &Bvh,
    sources: &[RoleSource],
    model: &Model,
    rest: &Pose,
    roles: &BTreeMap<String, String>,
    options: &RetargetOptions,
) -> Result<ClipFile> {
    if options.fps.is_nan() || options.fps <= 0.0 {
        bail!("retarget fps must be positive");
    }
    if options.rate.is_nan() || options.rate <= 0.0 {
        bail!("retarget rate must be positive");
    }
    let end = options
        .end
        .unwrap_or_else(|| bvh.duration())
        .min(bvh.duration());
    // Seconds of recording that pass per key of the action.
    let advance = options.rate / options.fps;
    if end - options.start < 2.0 * advance {
        bail!(
            "retarget range {}..{end} s is empty (recording is {:.2} s long)",
            options.start,
            bvh.duration()
        );
    }
    let bindings = bind(bvh, sources, model, rest, roles)?;
    let hips = bindings
        .iter()
        .position(|binding| binding.role == "hips")
        .context("recording or rig has no hips to retarget")?;

    let step = 1.0 / options.fps;
    let count = ((end - options.start) / advance + 1e-3).floor() as usize;
    // One extra sample at the end gives looping actions a target to close on.
    let sample_count = count + 1;
    let frame_at = |sample: usize| -> usize {
        (((options.start + sample as f32 * advance) / bvh.frame_time).round() as usize)
            .min(bvh.frame_count().saturating_sub(1))
    };

    // Pass 1: read the recording, and find which way the performer faces on average.
    let legs = leg_chains(bvh, sources, model, rest, roles, &bindings);
    let arms = arm_chains(bvh, model, rest, roles, &bindings, &legs);
    // Recorded shoulder and wrist positions per sample, one pair per arm.
    let mut arm_points: Vec<Vec<(Vec3, Vec3)>> = Vec::with_capacity(sample_count);
    let mut source_rotations = Vec::with_capacity(sample_count);
    let mut hip_positions = Vec::with_capacity(sample_count);
    // Recorded ankle positions per sample, one entry per leg.
    let mut ankle_positions: Vec<Vec<Vec3>> = Vec::with_capacity(sample_count);
    let (mut rotations, mut positions) = (Vec::new(), Vec::new());
    let source_rest_rotations = bvh.rest_pose().0;
    let mut facing_sum = Vec3::ZERO;
    let mut yaws = Vec::with_capacity(sample_count);
    for sample in 0..sample_count {
        bvh.pose(frame_at(sample), &mut rotations, &mut positions);
        // From here on a joint's rotation means how far it has turned from rest.
        for (rotation, rest) in rotations.iter_mut().zip(&source_rest_rotations) {
            *rotation = (*rotation * rest.conjugate()).normalized();
        }
        let hip_source = bindings[hips].source;
        let forward = rotations[hip_source].rotate(Vec3::new(0.0, 0.0, 1.0));
        facing_sum = facing_sum + Vec3::new(forward.x, 0.0, forward.z).normalized();
        yaws.push(forward.x.atan2(forward.z));
        // The body is placed by the midpoint of its hip joints where there
        // are legs to go by, since that is what sets how far the feet reach;
        // skeletons differ in where the hips' own joint sits above them.
        hip_positions.push(if legs.is_empty() {
            positions[hip_source]
        } else {
            legs.iter()
                .fold(Vec3::ZERO, |sum, leg| sum + positions[leg.source_hip])
                * (1.0 / legs.len() as f32)
        });
        ankle_positions.push(legs.iter().map(|leg| positions[leg.source_ankle]).collect());
        arm_points.push(arms.as_ref().map_or_else(Vec::new, |arms| {
            arms.chains
                .iter()
                .map(|arm| (positions[arm.source_shoulder], positions[arm.source_wrist]))
                .collect()
        }));
        source_rotations.push(
            bindings
                .iter()
                .map(|binding| rotations[binding.source])
                .collect::<Vec<_>>(),
        );
    }
    let heading = facing_sum.x.atan2(facing_sum.z);
    // Per-sample turn to the front: the average facing, plus most of however
    // far the body has slowly turned away from it at that moment.
    let turned_away = slow_turn(&yaws, heading, (TURN_WINDOW_SECONDS * options.fps) as usize);
    let face_front = options.face_front.clamp(0.0, 1.0);
    let to_front: Vec<Quat> = turned_away
        .iter()
        .map(|away| Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), -(heading + away * face_front)))
        .collect();

    // Where the character's hips and ankles go. Both come from the recording
    // through one and the same transform (turn to front, scale by leg length,
    // centre, drop onto the ground), so a foot the performer kept planted
    // stays planted on the character instead of sliding.
    let scale = legs
        .first()
        .map(|leg| leg.scale)
        .or_else(|| height_scale(bvh, sources, model, rest, roles))
        .unwrap_or(1.0);
    let (mut rest_rotations, mut rest_positions) = (Vec::new(), Vec::new());
    forward_kinematics(model, rest, &mut rest_rotations, &mut rest_positions);
    let mut root: Vec<Vec3> = hip_positions
        .iter()
        .zip(&to_front)
        .map(|(position, to_front)| to_front.rotate(*position) * scale)
        .collect();
    let mut ankles: Vec<Vec<Vec3>> = ankle_positions
        .iter()
        .zip(&to_front)
        .map(|(sample, to_front)| {
            sample
                .iter()
                .map(|position| to_front.rotate(*position) * scale)
                .collect()
        })
        .collect();
    let count_f = root.len().max(1) as f32;
    let center_x = root.iter().map(|position| position.x).sum::<f32>() / count_f;
    let center_z = root.iter().map(|position| position.z).sum::<f32>() / count_f;
    // With legs to go by, the lowest the ankles ever get is standing on the
    // ground; without, the usual hip height is standing.
    let rest_hips = rest_positions[bindings[hips].node];
    // Where the character's own hip-joint midpoint sits relative to its hips.
    let rest_anchor = if legs.is_empty() {
        Vec3::ZERO
    } else {
        legs.iter()
            .fold(Vec3::ZERO, |sum, leg| sum + rest_positions[leg.hip_node])
            * (1.0 / legs.len() as f32)
            - rest_hips
    };
    let lift = match legs.first() {
        Some(leg) => {
            let lowest = ankles
                .iter()
                .flatten()
                .map(|position| position.y)
                .fold(f32::INFINITY, f32::min);
            rest_positions[leg.ankle_node].y - lowest
        }
        None => {
            rest_hips.y + rest_anchor.y - median(root.iter().map(|position| position.y).collect())
        }
    };
    // Performers who wander are reined in by shrinking all sideways travel
    // alike, which keeps feet and hips consistent.
    let widest = root
        .iter()
        .map(|position| {
            (position.x - center_x)
                .abs()
                .max((position.z - center_z).abs())
        })
        .fold(0.0, f32::max);
    let limit = options
        .sway_limit
        .unwrap_or(SWAY_LIMIT * model.height)
        .max(0.0);
    let shrink = if widest > limit && widest > 0.0 {
        limit / widest
    } else {
        1.0
    };
    let stance = options.stance_width.max(0.0);
    let place = |position: &mut Vec3| {
        // Narrowing applies to hips and feet alike, so feet stay under the hips.
        position.x = (position.x - center_x) * shrink * stance;
        position.z = (position.z - center_z) * shrink;
        position.y += lift;
    };
    root.iter_mut().for_each(place);
    ankles.iter_mut().flatten().for_each(place);
    // The two skeletons rest with their ankles in slightly different places
    // under the hips. Each foot keeps the character's own placement, as a
    // fixed offset so that planted feet stay planted: a performer standing at
    // rest then gives the character standing at rest.
    let source_rest = bvh.rest_positions();
    if !legs.is_empty() {
        let share = 1.0 / legs.len() as f32;
        let middle = legs
            .iter()
            .fold(Vec3::ZERO, |sum, leg| sum + rest_positions[leg.hip_node])
            * share;
        let source_middle = legs
            .iter()
            .fold(Vec3::ZERO, |sum, leg| sum + source_rest[leg.source_hip])
            * share;
        for (leg_index, leg) in legs.iter().enumerate() {
            let own = rest_positions[leg.ankle_node] - middle;
            let recorded = (source_rest[leg.source_ankle] - source_middle) * scale;
            // Sideways, `place` has already scaled the recorded stance, so
            // the scaled rest stance is what to take out: only how much
            // wider than rest the performer stands is narrowed.
            let offset = Vec3::new(own.x - recorded.x * stance, 0.0, own.z - recorded.z);
            for sample in &mut ankles {
                sample[leg_index] = sample[leg_index] + offset;
            }
        }
        // Every action stands the character on the same spot: the middle of
        // where its feet are on average goes to the middle of where they
        // rest. Otherwise each action would stand somewhere of its own, and
        // changing action would slide the whole body across the floor.
        let samples = ankles.len().max(1) as f32;
        let stood = ankles
            .iter()
            .flatten()
            .fold(Vec3::ZERO, |sum, ankle| sum + *ankle)
            * (share / samples);
        let rest_middle = legs
            .iter()
            .fold(Vec3::ZERO, |sum, leg| sum + rest_positions[leg.ankle_node])
            * share;
        let to_spot = Vec3::new(rest_middle.x - stood.x, 0.0, rest_middle.z - stood.z);
        for position in root.iter_mut().chain(ankles.iter_mut().flatten()) {
            *position = *position + to_spot;
        }
        if let Some(apart) = options.plant_feet {
            for (leg_index, leg) in legs.iter().enumerate() {
                let rest_ankle = rest_positions[leg.ankle_node];
                let side = (rest_ankle.x - rest_middle.x).signum();
                let planted = Vec3::new(
                    rest_middle.x + side * apart * 0.5,
                    rest_ankle.y,
                    rest_middle.z,
                );
                for sample in &mut ankles {
                    sample[leg_index] = planted;
                }
            }
        }
        // The hips' travel over the feet, about where they are on average.
        let sway = options.hip_sway.max(0.0);
        if sway != 1.0 {
            let mean = root.iter().fold(Vec3::ZERO, |sum, hips| sum + *hips) * (1.0 / samples);
            for hips in &mut root {
                hips.x = mean.x + (hips.x - mean.x) * sway;
                hips.z = mean.z + (hips.z - mean.z) * sway;
            }
        }
    }

    // Pass 2: per-role rotation vectors, relative to the parent role.
    let mut tracks: Vec<Vec<Vec3>> = vec![Vec::with_capacity(sample_count); bindings.len()];
    let mut previous: Vec<Quat> = vec![Quat::IDENTITY; bindings.len()];
    let mut world: Vec<Quat> = vec![Quat::IDENTITY; bindings.len()];
    for (sample_index, (sample, to_front)) in source_rotations.iter().zip(&to_front).enumerate() {
        for (index, binding) in bindings.iter().enumerate() {
            world[index] = (*to_front * sample[index] * binding.correction).normalized();
        }
        // Hand-made corrections. Turns of the trunk, head, legs and hands go
        // in before the limbs are placed, so feet and hands are placed on
        // the corrected body; turns of the arm bones go in after, on top of
        // where the hands were placed.
        let time = sample_index as f32 * step;
        let edits = &options.edits;
        for (role, keys) in &edits.turn {
            if !is_arm_bone(role) {
                turn_role(&bindings, &mut world, role, keyed(keys, time));
            }
        }
        root[sample_index] = root[sample_index] + keyed(&edits.hips, time);
        // Legs: put each ankle where the recording's ankle is, bending the
        // knee the way the copied rotations point it.
        // `root` so far holds where the hip-joint midpoint goes; step back
        // from it to the hips themselves, which is what the clip moves.
        root[sample_index] = root[sample_index] - world[hips].rotate(rest_anchor);
        // Which way each planted foot points, for the leg above it to face.
        let mut feet_point: Vec<Option<Quat>> = vec![None; legs.len()];
        if options.plant_feet.is_some() {
            // A planted foot lies flat and points forward, toes turned out
            // a little as a foot at rest is. It does not turn with the
            // hips: a foot that stays on its spot does not pivot there, and
            // one that did would swivel on the floor whenever an action
            // that turns the hips gave way to one that does not.
            let up = Vec3::new(0.0, 1.0, 0.0);
            for (leg_index, leg) in legs.iter().enumerate() {
                let side = (rest_positions[leg.ankle_node].x - rest_hips.x).signum();
                let pointing = Quat::from_axis_angle(up, (side * PLANTED_TOE_OUT).to_radians());
                feet_point[leg_index] = Some(pointing);
                // The toes lie flat with the foot: a performer up on the
                // ball of a foot bends them, which a planted foot does not.
                for index in 0..bindings.len() {
                    if index == leg.foot || bindings[index].parent == Some(leg.foot) {
                        world[index] = pointing;
                    }
                }
            }
        }
        if options.knee_bend != 1.0 {
            // The leg that would need the hips raised least is the one
            // carrying the weight; it sets the height, so neither leg is
            // pulled past straight.
            let raise = legs
                .iter()
                .enumerate()
                .map(|(leg_index, leg)| {
                    let hip_joint = root[sample_index]
                        + world[hips].rotate(rest_positions[leg.hip_node] - rest_hips);
                    leg.raise_for_knee_bend(
                        ankles[sample_index][leg_index] - hip_joint,
                        options.knee_bend.max(0.0),
                    )
                })
                .fold(f32::INFINITY, f32::min);
            if raise.is_finite() {
                root[sample_index].y += raise;
            }
        }
        for (leg_index, leg) in legs.iter().enumerate() {
            let hip_joint =
                root[sample_index] + world[hips].rotate(rest_positions[leg.hip_node] - rest_hips);
            solve_leg(
                leg,
                hip_joint,
                ankles[sample_index][leg_index],
                feet_point[leg_index],
                &mut world,
            );
        }
        if let Some(arms) = &arms {
            place_arms(
                arms,
                &bindings,
                &rest_positions,
                root[sample_index],
                sample[arms.chest],
                &arm_points[sample_index],
                options,
                time,
                &mut world,
            );
        }
        for (role, keys) in &edits.turn {
            if is_arm_bone(role) {
                turn_role(&bindings, &mut world, role, keyed(keys, time));
            }
        }
        for (index, binding) in bindings.iter().enumerate() {
            let mut local = match binding.parent {
                Some(parent) => (world[parent].conjugate() * world[index]).normalized(),
                None => world[index],
            };
            // Stay on the same side of the quaternion double cover as the
            // previous frame, so rotation vectors do not jump.
            let dot = local.x * previous[index].x
                + local.y * previous[index].y
                + local.z * previous[index].z
                + local.w * previous[index].w;
            if dot < 0.0 {
                local = Quat {
                    x: -local.x,
                    y: -local.y,
                    z: -local.z,
                    w: -local.w,
                };
            }
            previous[index] = local;
            tracks[index].push(rotation_vector_degrees(local));
        }
    }
    // The clip stores the hips' displacement from where they rest.
    for position in &mut root {
        *position = *position - rest_hips;
    }

    for _ in 0..options.smoothing_passes {
        for track in tracks.iter_mut().chain(std::iter::once(&mut root)) {
            smooth(track);
        }
    }
    if options.looping {
        let blend = ((options.loop_blend / step).round() as usize).clamp(1, count);
        for track in tracks.iter_mut().chain(std::iter::once(&mut root)) {
            close_loop(track, count, blend);
        }
    }

    let keys = |values: &[Vec3], precision: f32| -> Vec<(f32, [f32; 3])> {
        // Looping actions wrap from their last key to their first, so the
        // extra end sample is dropped; one-shots keep it as their final pose.
        let kept = if options.looping { count } else { sample_count };
        values
            .iter()
            .take(kept)
            .enumerate()
            .map(|(index, value)| {
                (
                    index as f32 * step,
                    [
                        round(value.x, precision),
                        round(value.y, precision),
                        round(value.z, precision),
                    ],
                )
            })
            .collect()
    };
    Ok(ClipFile {
        duration: count as f32 * step,
        looping: options.looping,
        then: options.then.clone(),
        tracks: bindings
            .iter()
            .zip(&tracks)
            .map(|(binding, track)| (binding.role.clone(), keys(track, ROTATION_PRECISION)))
            .collect(),
        root: keys(&root, POSITION_PRECISION * model.height),
        eyes: Vec::new(),
        mouth: Vec::new(),
        linger: Vec::new(),
    })
}

/// Match rig roles to recorded joints and work out the rest-pose corrections.
fn bind(
    bvh: &Bvh,
    sources: &[RoleSource],
    model: &Model,
    rest: &Pose,
    roles: &BTreeMap<String, String>,
) -> Result<Vec<Binding>> {
    let (mut rest_rotations, mut rest_positions) = (Vec::new(), Vec::new());
    forward_kinematics(model, rest, &mut rest_rotations, &mut rest_positions);
    let source_rest = bvh.rest_positions();

    // Roles present on both sides, as (source entry, character node).
    let mut present: Vec<(&RoleSource, usize, usize)> = Vec::new();
    for entry in sources {
        let (Some(joint_name), Some(source)) = (roles.get(entry.role), bvh.joint(entry.joint))
        else {
            continue;
        };
        let node = model.node_index(joint_name).with_context(|| {
            format!(
                "rig role {:?} names missing joint {joint_name:?}",
                entry.role
            )
        })?;
        present.push((entry, node, source));
    }
    // Parents before children, so a role's parent is bound before it.
    let order_of = |node: usize| model.node_order.iter().position(|n| *n == node);
    present.sort_by_key(|(_, node, _)| order_of(*node));

    let mut bindings: Vec<Binding> = Vec::with_capacity(present.len());
    let mut nodes: Vec<usize> = Vec::with_capacity(present.len());
    for (entry, node, source) in &present {
        // Nearest ancestor joint that is itself a bound role.
        let mut parent = None;
        let mut ancestor = model.nodes[*node].parent;
        while let Some(current) = ancestor {
            if let Some(index) = nodes.iter().position(|bound| *bound == current) {
                parent = Some(index);
                break;
            }
            ancestor = model.nodes[current].parent;
        }

        let aim = entry.aim.and_then(|aim_role| {
            present
                .iter()
                .find(|(other, _, _)| other.role == aim_role)
                .map(|(_, aim_node, aim_source)| (*aim_node, *aim_source))
        });
        let correction = match aim {
            Some((aim_node, aim_source)) => {
                let character = (rest_positions[aim_node] - rest_positions[*node]).normalized();
                let recorded = (source_rest[aim_source] - source_rest[*source]).normalized();
                if character.length() < 0.5 || recorded.length() < 0.5 {
                    Quat::IDENTITY
                } else {
                    Quat::from_to(character, recorded)
                }
            }
            None if entry.inherit => {
                parent.map_or(Quat::IDENTITY, |index| bindings[index].correction)
            }
            None => Quat::IDENTITY,
        };
        bindings.push(Binding {
            role: entry.role.to_string(),
            node: *node,
            source: *source,
            parent,
            correction,
        });
        nodes.push(*node);
    }
    Ok(bindings)
}

/// One leg of the character and of the recording, for placing the foot.
struct LegChain {
    /// Indices into the bindings for the thigh, shin and foot.
    upper: usize,
    lower: usize,
    foot: usize,
    /// Character nodes at the hip joint and the ankle.
    hip_node: usize,
    ankle_node: usize,
    /// Recorded joints at the hip and the ankle.
    source_hip: usize,
    source_ankle: usize,
    /// Rest direction and length of the character's thigh and shin.
    upper_direction: Vec3,
    lower_direction: Vec3,
    upper_length: f32,
    lower_length: f32,
    /// Character leg length divided by the recording's.
    scale: f32,
}

impl LegChain {
    fn limb(&self) -> Limb {
        Limb {
            upper: self.upper,
            lower: self.lower,
            upper_direction: self.upper_direction,
            lower_direction: self.lower_direction,
            upper_length: self.upper_length,
            lower_length: self.lower_length,
            // Knees give forward.
            fallback_bend: Vec3::new(0.0, 0.0, 1.0),
        }
    }

    /// How far the hip joint has to rise for the knee's bend to become
    /// `scale` times what reaching `to_ankle` from the hip joint takes now.
    fn raise_for_knee_bend(&self, to_ankle: Vec3, scale: f32) -> f32 {
        let (thigh, shin) = (self.upper_length, self.lower_length);
        let reach = thigh + shin;
        let distance = to_ankle.length().clamp((thigh - shin).abs(), reach);
        // Law of cosines, with the bend measured from straight.
        let bend = ((distance * distance - thigh * thigh - shin * shin) / (2.0 * thigh * shin))
            .clamp(-1.0, 1.0)
            .acos();
        let wanted = (thigh * thigh + shin * shin + 2.0 * thigh * shin * (bend * scale).cos())
            .max(0.0)
            .sqrt();
        let level = to_ankle.x * to_ankle.x + to_ankle.z * to_ankle.z;
        let height = (wanted * wanted - level).max(0.0).sqrt();
        // `to_ankle` points down from the hip joint, so its height is negative.
        height + to_ankle.y
    }
}

/// Find the legs that both the character and the recording have.
fn leg_chains(
    bvh: &Bvh,
    sources: &[RoleSource],
    model: &Model,
    rest: &Pose,
    roles: &BTreeMap<String, String>,
    bindings: &[Binding],
) -> Vec<LegChain> {
    let (mut rotations, mut positions) = (Vec::new(), Vec::new());
    forward_kinematics(model, rest, &mut rotations, &mut positions);
    let source_rest = bvh.rest_positions();
    let mut legs = Vec::new();
    for side in ["l", "r"] {
        let find = |part: &str| -> Option<(usize, usize, usize)> {
            let role = format!("{part}_{side}");
            let binding = bindings.iter().position(|binding| binding.role == role)?;
            let node = model.node_index(roles.get(&role)?)?;
            let source = bvh.joint(sources.iter().find(|entry| entry.role == role)?.joint)?;
            Some((binding, node, source))
        };
        let (Some(upper), Some(lower), Some(foot)) =
            (find("upper_leg"), find("lower_leg"), find("foot"))
        else {
            continue;
        };
        let thigh = positions[lower.1] - positions[upper.1];
        let shin = positions[foot.1] - positions[lower.1];
        let recorded = (source_rest[lower.2] - source_rest[upper.2]).length()
            + (source_rest[foot.2] - source_rest[lower.2]).length();
        if thigh.length() < 1e-4 || shin.length() < 1e-4 || recorded < 1e-4 {
            continue;
        }
        legs.push(LegChain {
            upper: upper.0,
            lower: lower.0,
            foot: foot.0,
            hip_node: upper.1,
            ankle_node: foot.1,
            source_hip: upper.2,
            source_ankle: foot.2,
            upper_direction: thigh.normalized(),
            lower_direction: shin.normalized(),
            upper_length: thigh.length(),
            lower_length: shin.length(),
            scale: (thigh.length() + shin.length()) / recorded,
        });
    }
    legs
}

/// A two-bone limb of the character: thigh and shin, or upper arm and forearm.
#[derive(Clone, Copy, Debug)]
struct Limb {
    /// Indices into the bindings for the two bones.
    upper: usize,
    lower: usize,
    /// Rest direction and length of each bone.
    upper_direction: Vec3,
    lower_direction: Vec3,
    upper_length: f32,
    lower_length: f32,
    /// Which way the middle joint gives when nothing else says.
    fallback_bend: Vec3,
}

/// Turn a leg's thigh and shin so the ankle lands on `target`.
///
/// Over a planted foot (`foot_points` is the way it points) the knee gives
/// the way the toes point and the thigh and shin face that way too. The
/// performer's own thighs are turned to suit wherever their feet happened to
/// point; kept over a foot planted straight, that turn shows as a leg
/// swivelled against its foot, differently in every recording, so that the
/// legs rotate over still feet whenever one action gives way to another.
fn solve_leg(
    leg: &LegChain,
    hip_joint: Vec3,
    target: Vec3,
    foot_points: Option<Quat>,
    world: &mut [Quat],
) {
    let front = foot_points.map(|pointing| pointing.rotate(Vec3::new(0.0, 0.0, 1.0)));
    solve_limb(&leg.limb(), hip_joint, target, front, world);
    if let Some(front) = front {
        face_bone(&mut world[leg.upper], leg.upper_direction, front);
        face_bone(&mut world[leg.lower], leg.lower_direction, front);
    }
}

/// Turn a bone about its own length so that its front faces `front`.
/// `turn` is the bone's turn from rest and `direction` the way it runs at
/// rest; the joints at its two ends stay where they are.
fn face_bone(turn: &mut Quat, direction: Vec3, front: Vec3) {
    let along = turn.rotate(direction).normalized();
    let across = |vector: Vec3| vector - along * vector.dot(along);
    let (now, wanted) = (across(turn.rotate(Vec3::new(0.0, 0.0, 1.0))), across(front));
    if now.length() < 1e-4 || wanted.length() < 1e-4 {
        return;
    }
    let (now, wanted) = (now.normalized(), wanted.normalized());
    let angle = now.cross(wanted).dot(along).atan2(now.dot(wanted));
    *turn = (Quat::from_axis_angle(along, angle) * *turn).normalized();
}

/// Turn a limb's two bones so its end lands on `target`.
///
/// `world` holds each binding's turn from rest; the two bones' are adjusted
/// in place. The middle joint bends toward `toward` (a direction from the
/// limb's root) when given, and otherwise in the plane the copied rotation of
/// the upper bone already points it in, so the performer's knee or elbow
/// direction is kept.
fn solve_limb(limb: &Limb, root: Vec3, target: Vec3, toward: Option<Vec3>, world: &mut [Quat]) {
    let reach = limb.upper_length + limb.lower_length;
    let mut to_target = target - root;
    let mut distance = to_target.length();
    if distance < 1e-5 {
        return;
    }
    // A target out of reach is brought to just inside it, limb almost straight.
    let longest = reach * 0.999;
    if distance > longest {
        to_target = to_target * (longest / distance);
        distance = longest;
    }
    // Nor can the limb fold further than its bones' difference in length.
    let shortest = (limb.upper_length - limb.lower_length).abs() * 1.001 + 1e-4;
    if distance < shortest {
        to_target = to_target * (shortest / distance);
        distance = shortest;
    }
    let axis = to_target * (1.0 / distance);
    // Distance along the root-to-end line at which the middle joint sits,
    // and how far off that line it is.
    let along = (limb.upper_length * limb.upper_length - limb.lower_length * limb.lower_length
        + distance * distance)
        / (2.0 * distance);
    let off = (limb.upper_length * limb.upper_length - along * along)
        .max(0.0)
        .sqrt();
    let copied_upper = world[limb.upper].rotate(limb.upper_direction);
    let wanted = toward.unwrap_or(copied_upper);
    let sideways = wanted - axis * wanted.dot(axis);
    let bend = if sideways.length() > 1e-4 {
        sideways.normalized()
    } else {
        let fallback = limb.fallback_bend;
        (fallback - axis * fallback.dot(axis)).normalized()
    };
    let middle = root + axis * along + bend * off;
    let upper = (middle - root).normalized();
    let lower = (root + to_target - middle).normalized();
    world[limb.upper] = (Quat::from_to(copied_upper, upper) * world[limb.upper]).normalized();
    let copied_lower = world[limb.lower].rotate(limb.lower_direction);
    world[limb.lower] = (Quat::from_to(copied_lower, lower) * world[limb.lower]).normalized();
}

/// Both arms of the character and of the recording, and how the two bodies
/// compare, for placing the hands.
struct ArmChains {
    chains: Vec<ArmChain>,
    /// Binding of the bone the shoulders hang from; hand positions are
    /// measured in its frame.
    chest: usize,
    /// Half the distance between the recording's shoulder joints, and how far
    /// its head joint stands above them.
    source_half_width: f32,
    source_head_height: f32,
    /// How far the recording's shoulders stand above its hip joints.
    source_trunk_height: f32,
    /// The character's size over the recording's: across the shoulders, from
    /// shoulders down to hips, and from shoulders up to the head.
    across: f32,
    down: f32,
    up: f32,
}

struct ArmChain {
    limb: Limb,
    /// Binding of the hand.
    hand: usize,
    /// From the wrist to the knuckles, at rest.
    palm: Vec3,
    /// Recorded joints at the shoulder and the wrist.
    source_shoulder: usize,
    source_wrist: usize,
    /// Whether this is the character's left arm.
    left: bool,
}

/// Find the arms, if the character and the recording both have two and a
/// trunk to measure them against.
fn arm_chains(
    bvh: &Bvh,
    model: &Model,
    rest: &Pose,
    roles: &BTreeMap<String, String>,
    bindings: &[Binding],
    legs: &[LegChain],
) -> Option<ArmChains> {
    let (mut rotations, mut positions) = (Vec::new(), Vec::new());
    forward_kinematics(model, rest, &mut rotations, &mut positions);
    let source_rest = bvh.rest_positions();
    let binding = |role: &str| bindings.iter().position(|binding| binding.role == role);
    let chest = ["upper_chest", "chest", "spine"]
        .into_iter()
        .find_map(binding)?;
    let hips = binding("hips")?;
    let head = binding("head")?;

    let mut chains = Vec::new();
    for side in ["l", "r"] {
        let upper = binding(&format!("upper_arm_{side}"))?;
        let lower = binding(&format!("lower_arm_{side}"))?;
        let hand = binding(&format!("hand_{side}"))?;
        let (shoulder, elbow, wrist) = (
            positions[bindings[upper].node],
            positions[bindings[lower].node],
            positions[bindings[hand].node],
        );
        let (upper_bone, lower_bone) = (elbow - shoulder, wrist - elbow);
        let source_length = (source_rest[bindings[lower].source]
            - source_rest[bindings[upper].source])
            .length()
            + (source_rest[bindings[hand].source] - source_rest[bindings[lower].source]).length();
        if upper_bone.length() < 1e-4 || lower_bone.length() < 1e-4 || source_length < 1e-4 {
            return None;
        }
        let knuckles = roles
            .get(&format!("middle_0_{side}"))
            .and_then(|name| model.node_index(name))
            .map(|node| positions[node] - wrist)
            .filter(|palm| palm.length() > 1e-4)
            .unwrap_or_else(|| lower_bone.normalized() * (PALM_LENGTH * model.height));
        chains.push(ArmChain {
            limb: Limb {
                upper,
                lower,
                upper_direction: upper_bone.normalized(),
                lower_direction: lower_bone.normalized(),
                upper_length: upper_bone.length(),
                lower_length: lower_bone.length(),
                // Elbows give backward.
                fallback_bend: Vec3::new(0.0, 0.0, -1.0),
            },
            hand,
            palm: knuckles,
            source_shoulder: bindings[upper].source,
            source_wrist: bindings[hand].source,
            left: side == "l",
        });
    }

    // Shoulder line, hip line and head, in both bodies at rest.
    let own_shoulders = [0, 1].map(|arm| positions[bindings[chains[arm].limb.upper].node]);
    let recorded_shoulders = [0, 1].map(|arm| source_rest[chains[arm].source_shoulder]);
    let middle = |pair: [Vec3; 2]| (pair[0] + pair[1]) * 0.5;
    let (own_hips, recorded_hips) = if legs.is_empty() {
        (
            positions[bindings[hips].node],
            source_rest[bindings[hips].source],
        )
    } else {
        let share = 1.0 / legs.len() as f32;
        (
            legs.iter()
                .fold(Vec3::ZERO, |sum, leg| sum + positions[leg.hip_node])
                * share,
            legs.iter()
                .fold(Vec3::ZERO, |sum, leg| sum + source_rest[leg.source_hip])
                * share,
        )
    };
    let own_half = (own_shoulders[0] - own_shoulders[1]).length() * 0.5;
    let recorded_half = (recorded_shoulders[0] - recorded_shoulders[1]).length() * 0.5;
    let own_down = middle(own_shoulders).y - own_hips.y;
    let recorded_down = middle(recorded_shoulders).y - recorded_hips.y;
    let own_up = positions[bindings[head].node].y - middle(own_shoulders).y;
    let recorded_up = source_rest[bindings[head].source].y - middle(recorded_shoulders).y;
    if [
        own_half,
        recorded_half,
        own_down,
        recorded_down,
        own_up,
        recorded_up,
    ]
    .iter()
    .any(|size| *size < 1e-4)
    {
        return None;
    }
    Some(ArmChains {
        chains,
        chest,
        source_half_width: recorded_half,
        source_head_height: recorded_up,
        source_trunk_height: recorded_down,
        across: own_half / recorded_half,
        down: own_down / recorded_down,
        up: own_up / recorded_up,
    })
}

/// Whether a role is one of the two bones a hand's placement turns.
fn is_arm_bone(role: &str) -> bool {
    role.starts_with("upper_arm_") || role.starts_with("lower_arm_")
}

/// Turn a role further, relative to its parent role, by a rotation vector in
/// degrees added to its own, carrying along everything that hangs from it.
fn turn_role(bindings: &[Binding], world: &mut [Quat], role: &str, degrees: Vec3) {
    if degrees.length() < 1e-6 {
        return;
    }
    let Some(index) = bindings.iter().position(|binding| binding.role == role) else {
        return;
    };
    let parent = bindings[index]
        .parent
        .map_or(Quat::IDENTITY, |parent| world[parent]);
    let local = (parent.conjugate() * world[index]).normalized();
    let turned = Quat::from_rotation_vector_degrees(rotation_vector_degrees(local) + degrees);
    let change = ((parent * turned).normalized() * world[index].conjugate()).normalized();
    carry(bindings, world, index, change);
}

/// Apply a turn to a binding and to everything that hangs from it.
fn carry(bindings: &[Binding], world: &mut [Quat], index: usize, change: Quat) {
    // Bindings are ordered parents first, so one pass finds all descendants.
    let mut carried = vec![false; bindings.len()];
    carried[index] = true;
    for other in index..bindings.len() {
        if bindings[other].parent.is_some_and(|parent| carried[parent]) {
            carried[other] = true;
        }
        if carried[other] {
            world[other] = (change * world[other]).normalized();
        }
    }
}

/// Where each binding's joint is, given every binding's turn from rest and
/// where the root stands.
fn joint_positions(
    bindings: &[Binding],
    rest_positions: &[Vec3],
    root: Vec3,
    world: &[Quat],
) -> Vec<Vec3> {
    let mut positions: Vec<Vec3> = Vec::with_capacity(bindings.len());
    for binding in bindings {
        // Bindings are ordered parents first.
        let position = match binding.parent {
            Some(parent) => {
                positions[parent]
                    + world[parent].rotate(
                        rest_positions[binding.node] - rest_positions[bindings[parent].node],
                    )
            }
            None => root,
        };
        positions.push(position);
    }
    positions
}

/// Put both hands where they belong on this character, and keep the arms out
/// of its body.
///
/// `recorded_chest` is how far the recording's chest has turned from rest,
/// and `recorded` its shoulder and wrist positions, one pair per arm.
#[allow(clippy::too_many_arguments)]
fn place_arms(
    arms: &ArmChains,
    bindings: &[Binding],
    rest_positions: &[Vec3],
    root: Vec3,
    recorded_chest: Quat,
    recorded: &[(Vec3, Vec3)],
    options: &RetargetOptions,
    time: f32,
    world: &mut [Quat],
) {
    let strength = options.hand_placement.clamp(0.0, 1.0);
    let body = options.body.as_ref().filter(|body| !body.is_empty());
    let edits = &options.edits;
    let edited = !edits.hand_l.is_empty()
        || !edits.hand_r.is_empty()
        || !edits.elbow_l.is_empty()
        || !edits.elbow_r.is_empty();
    if (strength <= 0.0 && body.is_none() && !edited) || recorded.len() != arms.chains.len() {
        return;
    }
    // The trunk, head and legs are settled by now; only the arms move below.
    let positions = joint_positions(bindings, rest_positions, root, world);
    let part_poses: Vec<(&str, PartPose)> = bindings
        .iter()
        .enumerate()
        .map(|(index, binding)| {
            (
                binding.role.as_str(),
                PartPose {
                    position: positions[index],
                    rotation: world[index],
                },
            )
        })
        .collect();
    let pose_of = |role: &str| {
        part_poses
            .iter()
            .find(|(name, _)| *name == role)
            .map(|(_, pose)| *pose)
    };
    let between = |pairs: &mut dyn Iterator<Item = Vec3>| {
        let (sum, count) = pairs.fold((Vec3::ZERO, 0.0f32), |(sum, count), point| {
            (sum + point, count + 1.0)
        });
        sum * (1.0 / count.max(1.0))
    };
    let recorded_middle = between(&mut recorded.iter().map(|(shoulder, _)| *shoulder));
    let middle = between(&mut arms.chains.iter().map(|arm| positions[arm.limb.upper]));

    for (arm, (_, recorded_wrist)) in arms.chains.iter().zip(recorded) {
        // The performer's wrist angle: how the hand sits on the forearm. It
        // is kept wherever the wrist ends up, so that moving a hand never
        // bends its wrist further than the performer bent theirs.
        let wrist_angle = (world[arm.limb.lower].conjugate() * world[arm.hand]).normalized();
        place_arm(
            arms,
            arm,
            &positions,
            &pose_of,
            middle,
            recorded_chest,
            recorded_middle,
            *recorded_wrist,
            strength,
            body,
            edits,
            time,
            world,
        );
        let hand = (world[arm.limb.lower] * wrist_angle).normalized();
        let change = (hand * world[arm.hand].conjugate()).normalized();
        carry(bindings, world, arm.hand, change);
    }
}

/// Place one hand; see [`place_arms`].
#[allow(clippy::too_many_arguments)]
fn place_arm(
    arms: &ArmChains,
    arm: &ArmChain,
    positions: &[Vec3],
    pose_of: &dyn Fn(&str) -> Option<PartPose>,
    middle: Vec3,
    recorded_chest: Quat,
    recorded_middle: Vec3,
    recorded_wrist: Vec3,
    strength: f32,
    body: Option<&BodyShape>,
    edits: &Edits,
    time: f32,
    world: &mut [Quat],
) {
    let shoulder = positions[arm.limb.upper];
    let copied_wrist = shoulder
        + world[arm.limb.upper].rotate(arm.limb.upper_direction) * arm.limb.upper_length
        + world[arm.limb.lower].rotate(arm.limb.lower_direction) * arm.limb.lower_length;

    // The recorded wrist as the performer's chest sees it: x toward the
    // left shoulder, y up, z out in front.
    let seen = recorded_chest
        .conjugate()
        .rotate(recorded_wrist - recorded_middle);
    // Placement by the trunk matters where the hand is close to the
    // body: folded arms, a hand on the hip or at the chin. Out in open
    // space (a wave, a gesture) copied angles are right and are kept.
    // The performer's trunk is taken as a column as wide as the
    // shoulders and rather less deep, from the hips to the top of the head.
    let half_width = arms.source_half_width;
    let half_depth = half_width * TRUNK_DEPTH;
    let around = ((seen.x / half_width).powi(2) + (seen.z / half_depth).powi(2)).sqrt();
    let clear = (around - 1.0).max(0.0) * half_depth;
    let above = (seen.y - arms.source_head_height * 1.4).max(0.0);
    let below = (-seen.y - arms.source_trunk_height * 1.15).max(0.0);
    let distance = (clear * clear + above * above + below * below).sqrt();
    let (near, far) = NEAR_BODY;
    let weight = strength * (1.0 - smoothstep(near, far, distance / half_width));
    // Beside the trunk the two bodies differ by their shoulder widths; up
    // beside the head they differ as their heads do, which is by how
    // high the head stands. A raised hand scaled by the shoulders of a
    // slight character would be drawn in against the face. (These ratios
    // carry the two skeletons' units too, so none of them is near 1.)
    let beside_head = smoothstep(0.0, arms.source_head_height, seen.y);
    let across = arms.across + (arms.up - arms.across) * beside_head;
    let placed = middle
        + world[arms.chest].rotate(Vec3::new(
            seen.x * across,
            seen.y * if seen.y >= 0.0 { arms.up } else { arms.down },
            seen.z * across,
        ));
    let mut wrist = copied_wrist + (placed - copied_wrist) * weight;
    // A shift made by hand, in the chest's frame.
    let shift = keyed(
        if arm.left {
            &edits.hand_l
        } else {
            &edits.hand_r
        },
        time,
    );
    wrist = wrist + world[arms.chest].rotate(shift);
    // A pull on the elbow made by hand: where the copied arm puts the
    // elbow, moved by the pull, is where it now bends toward.
    let pull = keyed(
        if arm.left {
            &edits.elbow_l
        } else {
            &edits.elbow_r
        },
        time,
    );
    let toward = (pull.length() > 1e-6).then(|| {
        world[arm.limb.upper].rotate(arm.limb.upper_direction) * arm.limb.upper_length
            + world[arms.chest].rotate(pull)
    });

    let Some(body) = body else {
        solve_limb(&arm.limb, shoulder, wrist, toward, world);
        return;
    };
    // Hand: move the wrist until wrist, palm and knuckles are all clear.
    let palm = world[arm.hand].rotate(arm.palm);
    for _ in 0..2 {
        let push = [
            (0.0, WRIST_RADIUS),
            (0.6, PALM_RADIUS),
            (1.0, KNUCKLE_RADIUS),
        ]
        .into_iter()
        .map(|(along, radius)| body.push_out(wrist + palm * along, radius * body.height(), pose_of))
        .fold(Vec3::ZERO, |furthest, push| {
            if push.length() > furthest.length() {
                push
            } else {
                furthest
            }
        });
        wrist = wrist + push;
    }
    solve_limb(&arm.limb, shoulder, wrist, toward, world);
    // Elbow: swing it round the shoulder-to-wrist line until it is clear.
    let elbow_of = |world: &[Quat]| {
        shoulder + world[arm.limb.upper].rotate(arm.limb.upper_direction) * arm.limb.upper_length
    };
    let elbow = elbow_of(world);
    let push = body.push_out(elbow, ELBOW_RADIUS * body.height(), pose_of);
    if push.length() > 1e-5 {
        solve_limb(
            &arm.limb,
            shoulder,
            wrist,
            Some(elbow + push - shoulder),
            world,
        );
    }
    // Forearm: a forearm lying through the body is lifted off it at the wrist.
    let elbow = elbow_of(world);
    let reached =
        elbow + world[arm.limb.lower].rotate(arm.limb.lower_direction) * arm.limb.lower_length;
    let push = body.push_out(
        (elbow + reached) * 0.5,
        FOREARM_RADIUS * body.height(),
        pose_of,
    );
    if push.length() > 1e-5 {
        let toward = elbow_of(world) - shoulder;
        solve_limb(&arm.limb, shoulder, wrist + push * 2.0, Some(toward), world);
    }
}

/// Ratio of the character's height to the recording's, by the top of the
/// spine above the hips, for skeletons without legs to compare.
fn height_scale(
    bvh: &Bvh,
    sources: &[RoleSource],
    model: &Model,
    rest: &Pose,
    roles: &BTreeMap<String, String>,
) -> Option<f32> {
    let (mut rotations, mut positions) = (Vec::new(), Vec::new());
    forward_kinematics(model, rest, &mut rotations, &mut positions);
    let node = |role: &str| roles.get(role).and_then(|name| model.node_index(name));
    let character = (positions[node("head")?] - positions[node("hips")?]).length();
    let entry = |role: &str| sources.iter().find(|entry| entry.role == role);
    let source_rest = bvh.rest_positions();
    let recorded = (source_rest[bvh.joint(entry("head")?.joint)?]
        - source_rest[bvh.joint(entry("hips")?.joint)?])
    .length();
    (character > 0.0 && recorded > 0.0).then(|| character / recorded)
}

/// How far the body has turned from `heading` at each sample, in radians,
/// averaged over a window of samples so that only slow turns remain.
fn slow_turn(yaws: &[f32], heading: f32, window: usize) -> Vec<f32> {
    use std::f32::consts::PI;
    use std::f32::consts::TAU;

    // Differences from the heading, made continuous across the +-180 seam.
    let mut away = Vec::with_capacity(yaws.len());
    let mut previous = 0.0f32;
    for yaw in yaws {
        let mut difference = (yaw - heading + PI).rem_euclid(TAU) - PI;
        while difference - previous > PI {
            difference -= TAU;
        }
        while difference - previous < -PI {
            difference += TAU;
        }
        previous = difference;
        away.push(difference);
    }
    let half = window.max(1) / 2;
    (0..away.len())
        .map(|index| {
            let from = index.saturating_sub(half);
            let to = (index + half + 1).min(away.len());
            away[from..to].iter().sum::<f32>() / (to - from) as f32
        })
        .collect()
}

fn rotation_vector_degrees(rotation: Quat) -> Vec3 {
    let axis = Vec3::new(rotation.x, rotation.y, rotation.z);
    let sin_half = axis.length();
    if sin_half < 1e-7 {
        return Vec3::ZERO;
    }
    let angle = 2.0 * sin_half.atan2(rotation.w);
    axis * (angle.to_degrees() / sin_half)
}

/// Round to a multiple of `precision`.
fn round(value: f32, precision: f32) -> f32 {
    (value / precision).round() * precision
}

/// Stored precision of rotations, in degrees.
const ROTATION_PRECISION: f32 = 0.01;
/// Stored precision of the body's position, as a share of the character's
/// height. This has to be far finer than a pixel: positions that snap to a
/// coarse grid make the whole body jump, which looks like the camera shaking.
pub const POSITION_PRECISION: f32 = 0.00005363;

fn median(mut values: Vec<f32>) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f32::total_cmp);
    values[values.len() / 2]
}

/// One pass of a light three-sample smoothing filter.
fn smooth(values: &mut [Vec3]) {
    if values.len() < 3 {
        return;
    }
    let original = values.to_vec();
    for index in 1..values.len() - 1 {
        values[index] =
            original[index - 1] * 0.25 + original[index] * 0.5 + original[index + 1] * 0.25;
    }
}

/// Ease the last `blend` samples so that sample `count` lands on sample 0.
fn close_loop(values: &mut [Vec3], count: usize, blend: usize) {
    if values.len() <= count || count == 0 {
        return;
    }
    let gap = values[0] - values[count];
    let first = count - blend;
    for (step, value) in values[first..=count].iter_mut().enumerate() {
        let progress = smoothstep(0.0, 1.0, step as f32 / blend as f32);
        *value = *value + gap * progress;
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::anim::bvh::test_support::two_joint_bvh;
    use crate::glb::test_support::skinned_strip_glb;

    /// The test strip as a character: `root` is the hips, `tip` the head.
    fn character() -> (Model, Pose, BTreeMap<String, String>) {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
        let rest = Pose::bind(&model);
        let roles = BTreeMap::from([
            ("hips".to_string(), "root".to_string()),
            ("head".to_string(), "tip".to_string()),
        ]);
        (model, rest, roles)
    }

    fn one_shot(fps: f32) -> RetargetOptions {
        RetargetOptions {
            fps,
            looping: false,
            smoothing_passes: 0,
            ..RetargetOptions::default()
        }
    }

    fn track<'a>(clip: &'a ClipFile, role: &str) -> &'a [(f32, [f32; 3])] {
        clip.tracks.get(role).unwrap()
    }

    fn near(actual: [f32; 3], expected: [f32; 3]) -> bool {
        (0..3).all(|axis| (actual[axis] - expected[axis]).abs() < 0.05)
    }

    #[test]
    fn joint_rotation_carries_over_to_the_matching_role() {
        // The recorded head tips forward 0, 20, 40 degrees over three frames.
        let frames = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 40.0],
        ];
        let bvh = Bvh::parse(&two_joint_bvh(&frames)).unwrap();
        let (model, rest, roles) = character();

        let clip = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &one_shot(10.0)).unwrap();

        assert!(!clip.looping);
        assert!((clip.duration - 0.2).abs() < 1e-6);
        let head = track(&clip, "head");
        assert_eq!(head.len(), 3);
        assert!(near(head[0].1, [0.0, 0.0, 0.0]), "{:?}", head[0]);
        assert!(near(head[1].1, [20.0, 0.0, 0.0]), "{:?}", head[1]);
        assert!(near(head[2].1, [40.0, 0.0, 0.0]), "{:?}", head[2]);
        assert!((head[2].0 - 0.2).abs() < 1e-6);
        assert!(track(&clip, "hips").iter().all(|key| near(key.1, [0.0; 3])));
    }

    #[test]
    fn child_rotation_is_stored_relative_to_its_parent() {
        // Hips and head both lean 30 degrees: the head has not moved on the hips.
        let frames = [[0.0, 0.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0]; 3];
        let bvh = Bvh::parse(&two_joint_bvh(&frames)).unwrap();
        let (model, rest, roles) = character();

        let clip = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &one_shot(10.0)).unwrap();

        assert!(near(track(&clip, "hips")[1].1, [30.0, 0.0, 0.0]));
        assert!(near(track(&clip, "head")[1].1, [0.0, 0.0, 0.0]));
    }

    #[test]
    fn performer_facing_sideways_is_turned_to_the_front() {
        // Hips turned 90 degrees about Y for the whole take, head nodding 20.
        let frames = [[0.0, 0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 0.0, 20.0]; 3];
        let bvh = Bvh::parse(&two_joint_bvh(&frames)).unwrap();
        let (model, rest, roles) = character();

        let clip = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &one_shot(10.0)).unwrap();

        assert!(near(track(&clip, "hips")[1].1, [0.0, 0.0, 0.0]));
        assert!(near(track(&clip, "head")[1].1, [20.0, 0.0, 0.0]));
    }

    #[test]
    fn slow_turn_away_is_removed_but_the_twist_itself_is_kept_small() {
        // Over four seconds the performer turns steadily from facing front to
        // facing a quarter turn away.
        let mut frames = [[0.0f32; 9]; 41];
        for (index, frame) in frames.iter_mut().enumerate() {
            frame[4] = index as f32 * 2.25;
        }
        let bvh = Bvh::parse(&two_joint_bvh(&frames)).unwrap();
        let (model, rest, roles) = character();
        let kept = RetargetOptions {
            face_front: 0.0,
            ..one_shot(10.0)
        };
        let removed = RetargetOptions {
            face_front: 1.0,
            ..one_shot(10.0)
        };

        let turning = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &kept).unwrap();
        let facing = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &removed).unwrap();

        // Unchanged, she ends up 45 degrees to either side of the average.
        let yaw = |clip: &ClipFile, key: usize| track(clip, "hips")[key].1[1];
        assert!((yaw(&turning, 0) + 45.0).abs() < 0.5 && (yaw(&turning, 40) - 45.0).abs() < 0.5);
        // With the slow turn removed she stays within a few degrees of front.
        for key in 0..41 {
            assert!(
                yaw(&facing, key).abs() < 9.0,
                "key {key}: {}",
                yaw(&facing, key)
            );
        }
    }

    #[test]
    fn travel_is_centred_and_scaled_to_fit_and_height_changes_are_kept() {
        // The performer walks steadily along X and hops in the middle frame.
        let mut frames = [[0.0f32; 9]; 5];
        for (index, frame) in frames.iter_mut().enumerate() {
            frame[0] = index as f32 * 2.0;
            frame[1] = if index == 2 { 10.5 } else { 10.0 };
        }
        let bvh = Bvh::parse(&two_joint_bvh(&frames)).unwrap();
        let (model, rest, roles) = character();
        let options = RetargetOptions {
            sway_limit: Some(0.3),
            ..one_shot(10.0)
        };

        let clip = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &options).unwrap();

        // Eight units of travel become 0.6, centred on where she stands.
        let xs: Vec<f32> = clip.root.iter().map(|key| key.1[0]).collect();
        for (actual, expected) in xs.iter().zip([-0.3, -0.15, 0.0, 0.15, 0.3]) {
            assert!((actual - expected).abs() < 0.01, "x travel: {xs:?}");
        }
        for (index, key) in clip.root.iter().enumerate() {
            let expected_height = if index == 2 { 0.5 } else { 0.0 };
            assert!(
                (key.1[1] - expected_height).abs() < 0.01,
                "height at {index}: {:?}",
                key.1
            );
        }
    }

    #[test]
    fn a_recording_at_rest_leaves_the_trunk_in_the_characters_own_shape() {
        use crate::glb::Node;
        use crate::glb::Transform;

        // Recording: a spine that runs straight up, held in its rest pose.
        let mut text = String::from(
            "HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n JOINT LowerBack\n {\n  OFFSET 0 1 0\n  CHANNELS 3 Zrotation Yrotation Xrotation\n  JOINT Spine\n  {\n   OFFSET 0 1 0\n   CHANNELS 3 Zrotation Yrotation Xrotation\n   End Site\n   {\n    OFFSET 0 1 0\n   }\n  }\n }\n}\nMOTION\nFrames: 4\nFrame Time: 0.1\n",
        );
        for _ in 0..4 {
            text.push_str("0 3 0 0 0 0 0 0 0 0 0 0\n");
        }
        let bvh = Bvh::parse(&text).unwrap();

        // Character: a spine that curves, its joints well off the vertical.
        let node = |name: &str, parent: Option<usize>, translation: Vec3| Node {
            name: name.to_string(),
            parent,
            children: Vec::new(),
            rest: Transform {
                translation,
                ..Transform::IDENTITY
            },
        };
        let mut nodes = vec![
            node("pelvis", None, Vec3::new(0.0, 1.0, 0.0)),
            node("waist", Some(0), Vec3::new(0.0, 0.2, -0.1)),
            node("ribs", Some(1), Vec3::new(0.0, 0.2, 0.15)),
        ];
        for index in 1..nodes.len() {
            nodes[index - 1].children.push(index);
        }
        let model = Model {
            node_order: (0..nodes.len()).collect(),
            nodes,
            ..Model::default()
        };
        let rest = Pose::bind(&model);
        let roles = BTreeMap::from([
            ("hips".to_string(), "pelvis".to_string()),
            ("spine".to_string(), "waist".to_string()),
            ("chest".to_string(), "ribs".to_string()),
        ]);

        let clip = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &one_shot(10.0)).unwrap();

        // The character keeps its own curve rather than being straightened.
        for role in ["hips", "spine", "chest"] {
            for key in track(&clip, role) {
                assert!(near(key.1, [0.0, 0.0, 0.0]), "{role} turned to {:?}", key.1);
            }
        }
    }

    #[test]
    fn straightening_the_knees_raises_the_hips_and_leaves_the_feet() {
        let leg = LegChain {
            upper: 0,
            lower: 1,
            foot: 1,
            hip_node: 0,
            ankle_node: 0,
            source_hip: 0,
            source_ankle: 0,
            upper_direction: Vec3::new(0.0, -1.0, 0.0),
            lower_direction: Vec3::new(0.0, -1.0, 0.0),
            upper_length: 0.4,
            lower_length: 0.4,
            scale: 1.0,
        };
        // Ankle 0.7 below the hip joint: the knee is bent about 58 degrees.
        let to_ankle = Vec3::new(0.0, -0.7, 0.0);

        // Unchanged bend needs no raise; a straight leg needs the full 0.1.
        assert!(leg.raise_for_knee_bend(to_ankle, 1.0).abs() < 1e-4);
        assert!((leg.raise_for_knee_bend(to_ankle, 0.0) - 0.1).abs() < 1e-4);
        let half = leg.raise_for_knee_bend(to_ankle, 0.5);
        assert!(half > 0.05 && half < 0.1, "half the bend raised {half}");
    }

    #[test]
    fn keyed_corrections_ease_between_keys_and_hold_outside_them() {
        let keys = vec![(1.0, [0.0, 0.0, 0.0]), (2.0, [10.0, 0.0, 0.0])];

        assert_eq!(keyed(&keys, 0.0).x, 0.0);
        assert!((keyed(&keys, 1.5).x - 5.0).abs() < 1e-4);
        // Eased, so a quarter of the way in time is less than a quarter in value.
        assert!(keyed(&keys, 1.25).x < 2.5);
        assert_eq!(keyed(&keys, 3.0).x, 10.0);
        assert_eq!(keyed(&[], 1.0), Vec3::ZERO);
    }

    #[test]
    fn a_turn_made_by_hand_is_added_to_the_roles_track() {
        // The recorded head tips forward 20 degrees throughout.
        let frames = [[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0]; 4];
        let bvh = Bvh::parse(&two_joint_bvh(&frames)).unwrap();
        let (model, rest, roles) = character();
        let mut options = one_shot(10.0);
        options
            .edits
            .turn
            .insert("head".to_string(), vec![(0.0, [-5.0, 0.0, 0.0])]);

        let clip = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &options).unwrap();

        for key in track(&clip, "head") {
            assert!(near(key.1, [15.0, 0.0, 0.0]), "head at {:?}", key.1);
        }
    }

    #[test]
    fn body_position_is_stored_far_finer_than_a_pixel() {
        // Hips drifting by a fifth of a millimetre per frame.
        let mut frames = [[0.0f32; 9]; 5];
        for (index, frame) in frames.iter_mut().enumerate() {
            frame[0] = index as f32 * 0.0002;
            frame[1] = 10.0 + index as f32 * 0.0002;
        }
        let bvh = Bvh::parse(&two_joint_bvh(&frames)).unwrap();
        let (model, rest, roles) = character();

        let clip = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &one_shot(10.0)).unwrap();

        // Every frame keeps its own position instead of snapping to a shared one.
        let xs: Vec<f32> = clip.root.iter().map(|key| key.1[0]).collect();
        for pair in xs.windows(2) {
            assert!(
                (pair[1] - pair[0] - 0.0002).abs() < 0.00006,
                "x positions: {xs:?}"
            );
        }
    }

    #[test]
    fn a_planted_foot_stays_planted_on_a_differently_built_character() {
        use crate::anim::rig::Rig;
        use crate::anim::rig::RigPose;
        use crate::glb::Node;
        use crate::glb::Transform;

        // Recording: hips with one leg (thigh 1, shin 1). The performer does a
        // knee bend, sinking and shifting sideways while the foot stays put.
        let mut text = String::from(
            "HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n JOINT LeftUpLeg\n {\n  OFFSET 0.2 0 0\n  CHANNELS 3 Zrotation Yrotation Xrotation\n  JOINT LeftLeg\n  {\n   OFFSET 0 -1 0\n   CHANNELS 3 Zrotation Yrotation Xrotation\n   JOINT LeftFoot\n   {\n    OFFSET 0 -1 0\n    CHANNELS 3 Zrotation Yrotation Xrotation\n    End Site\n    {\n     OFFSET 0 0 0.2\n    }\n   }\n  }\n }\n}\nMOTION\nFrames: 9\nFrame Time: 0.1\n",
        );
        for frame in 0..9 {
            let bend = frame as f32 * 6.0;
            // Thigh swings forward by `bend`, shin back by twice that, so the
            // ankle stays directly below the hip joint, 2 cos(bend) down.
            let hip_height = 2.0 * bend.to_radians().cos();
            text.push_str(&format!(
                "0 {hip_height} 0 0 0 0 0 0 {} 0 0 {} 0 0 {}\n",
                -bend,
                2.0 * bend,
                -bend
            ));
        }
        let bvh = Bvh::parse(&text).unwrap();

        // Character: shorter, with thigh and shin of unequal length and a
        // narrower pelvis.
        let node = |name: &str, parent: Option<usize>, translation: Vec3| Node {
            name: name.to_string(),
            parent,
            children: Vec::new(),
            rest: Transform {
                translation,
                ..Transform::IDENTITY
            },
        };
        let mut nodes = vec![
            node("pelvis", None, Vec3::new(0.0, 1.0, 0.0)),
            node("thigh", Some(0), Vec3::new(0.1, 0.0, 0.0)),
            node("shin", Some(1), Vec3::new(0.0, -0.6, 0.0)),
            node("ankle", Some(2), Vec3::new(0.0, -0.4, 0.0)),
        ];
        for index in 1..nodes.len() {
            nodes[index - 1].children.push(index);
        }
        let model = Model {
            node_order: (0..nodes.len()).collect(),
            nodes,
            ..Model::default()
        };
        let rest = Pose::bind(&model);
        let roles = BTreeMap::from([
            ("hips".to_string(), "pelvis".to_string()),
            ("upper_leg_l".to_string(), "thigh".to_string()),
            ("lower_leg_l".to_string(), "shin".to_string()),
            ("foot_l".to_string(), "ankle".to_string()),
        ]);

        let clip = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &one_shot(10.0)).unwrap();

        // Play the action back through the rig and follow the ankle.
        let rig = Rig::new(&model, &rest, &roles).unwrap();
        let mut pose = Pose { locals: Vec::new() };
        let mut ankles = Vec::new();
        let mut hip_heights = Vec::new();
        for key in 0..clip.root.len() {
            let mut rig_pose = RigPose::neutral(rig.role_count());
            for (role, keys) in &clip.tracks {
                rig_pose.rotations[rig.role(role).unwrap()] = Vec3::from_array(keys[key].1);
            }
            rig_pose.root_offset = Vec3::from_array(clip.root[key].1);
            rig.apply(&rig_pose, &mut pose);
            let (mut rotations, mut positions) = (Vec::new(), Vec::new());
            forward_kinematics(&model, &pose, &mut rotations, &mut positions);
            ankles.push(positions[3]);
            hip_heights.push(positions[0].y);
        }
        // The hips sink as the performer's did...
        assert!(
            hip_heights[8] < hip_heights[0] - 0.2,
            "hips: {hip_heights:?}"
        );
        // ...while the ankle stays where it was, resting on the ground.
        for ankle in &ankles {
            assert!((*ankle - ankles[0]).length() < 0.01, "ankles: {ankles:?}");
        }
        assert!(ankles[0].y.abs() < 0.01, "ankle height: {}", ankles[0].y);
    }

    #[test]
    fn looping_action_ends_where_it_began() {
        // The head tips steadily forward; unlooped, the end is far from the start.
        let mut frames = [[0.0f32; 9]; 11];
        for (index, frame) in frames.iter_mut().enumerate() {
            frame[8] = index as f32 * 5.0;
        }
        let bvh = Bvh::parse(&two_joint_bvh(&frames)).unwrap();
        let (model, rest, roles) = character();
        let options = RetargetOptions {
            fps: 10.0,
            looping: true,
            loop_blend: 0.4,
            smoothing_passes: 0,
            ..RetargetOptions::default()
        };

        let clip = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &options).unwrap();

        // Ten keys over one second; the key after the last would be the first again.
        assert!(clip.looping);
        assert!((clip.duration - 1.0).abs() < 1e-6);
        let head = track(&clip, "head");
        assert_eq!(head.len(), 10);
        // Early keys are untouched; late ones bend back toward the start.
        assert!(near(head[3].1, [15.0, 0.0, 0.0]));
        assert!(head[9].1[0] < 20.0, "last key: {:?}", head[9]);
    }

    #[test]
    fn empty_range_is_rejected() {
        let bvh = Bvh::parse(&two_joint_bvh(&[[0.0; 9]; 3])).unwrap();
        let (model, rest, roles) = character();
        let options = RetargetOptions {
            start: 5.0,
            ..RetargetOptions::default()
        };

        let err = retarget(&bvh, CMU_SOURCES, &model, &rest, &roles, &options).unwrap_err();

        assert_eq!(
            err.to_string(),
            "retarget range 5..0.2 s is empty (recording is 0.20 s long)"
        );
    }
}
