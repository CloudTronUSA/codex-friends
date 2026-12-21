//! Moving from one action into the next without a visible seam.
//!
//! Five rules, each from established practice in game animation:
//!
//! 1. **Enter where it fits.** An action is not always started from its first
//!    frame. Recordings begin from a neutral stand, so starting one there
//!    from, say, folded arms would drop the arms only to raise them again.
//!    The action is entered at the moment whose pose is nearest the body's
//!    present one (pose matching), anywhere in a loop. A one-shot gesture is
//!    always played from its start, and so is cut to begin where the gesture
//!    does: with the performer's standing lead-in left on, the body would
//!    first be brought to that stance and only then begin to move.
//! 2. **Keep the momentum.** The old action is not frozen and faded out.
//!    The new action plays at once, with the difference between the two
//!    carried as an offset that dies away smoothly from the body's present
//!    position *and velocity* (inertialization, after D. Bollo, "Inertialization:
//!    High-Performance Animation Transitions in Gears of War", GDC 2018).
//! 3. **Take as long as the change is big.** A small adjustment settles
//!    quickly; a large change of pose is given more time, and never so
//!    little that a hand has to travel faster than a relaxed arm moves.
//! 4. **Quick into a gesture, slow out of it.** A one-shot gesture is the
//!    point of the change into it, so that change is kept to a fraction of
//!    the gesture's length: taken slowly, the gesture is over before the
//!    body has arrived in it, and reads as skipped. Settling afterwards, and
//!    changes between held poses, are unhurried. (A hand-set rule can still
//!    have a gesture start slowly and come up to speed.)
//! 5. **Not everything arrives at once.** The head settles first and the
//!    hands last, as a person's do; joints that all stop on the same frame
//!    look driven.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde::Serialize;

use super::clip::Clip;
use super::rig::RigPose;
use crate::math::Vec3;

/// Seconds between the moments of an action tried as its point of entry.
const ENTRY_STEP: f32 = 0.1;
/// A difference of pose, in degrees at the role that differs most, that
/// counts as a large change, and how the allowed time stretches from a small
/// change to a large one.
const LARGE_CHANGE: f32 = 120.0;
const SMALL_CHANGE_TIME: f32 = 0.6;
const LARGE_CHANGE_TIME: f32 = 1.6;
/// Fastest a hand should travel during a change of action, in heights of
/// the character a second, and the longest any change may take.
const COMFORTABLE_HAND_SPEED: f32 = 0.4826;
const LONGEST_CHANGE: f32 = 1.8;
/// A value eased from rest to rest peaks at this many times its average speed.
const PEAK_OVER_AVERAGE: f32 = 1.875;
/// Share of a one-shot gesture's length that the change into it may take,
/// and the least time any such change is given.
const GESTURE_ENTRY_SHARE: f32 = 0.3;
const SHORTEST_GESTURE_ENTRY: f32 = 0.35;
/// Share of its speed at which a one-shot action starts when entered from
/// another pose.
const GESTURE_START_SPEED: f32 = 1.0;
/// Displacement of the body, as a share of its height, that weighs as much
/// as a degree of turn.
const DISPLACEMENT_PER_DEGREE: f32 = 0.002681;

/// A rule set by hand for the change from one action to another, in place
/// of what the rules above would work out. Anything left unset is still
/// worked out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct BlendRule {
    /// Seconds the change takes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<f32>,
    /// Moment of the action entered, in seconds from its start, at which to
    /// enter it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enter: Option<f32>,
    /// Share of its speed at which the action entered starts, coming up to
    /// full speed as the change completes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_speed: Option<f32>,
}

/// Rules set by hand, keyed `"from>to"`; either side may be `*` for any
/// action. The most specific rule that matches a change applies.
pub type BlendRules = BTreeMap<String, BlendRule>;

/// The hand-set rule for a change, if there is one.
pub fn rule_for(rules: &BlendRules, from: &str, to: &str) -> Option<BlendRule> {
    [
        format!("{from}>{to}"),
        format!("{from}>*"),
        format!("*>{to}"),
        "*>*".to_string(),
    ]
    .iter()
    .find_map(|key| rules.get(key).copied())
}

/// What was decided for a change of action, for inspection.
#[derive(Clone, Debug, PartialEq)]
pub struct ChangeReport {
    pub from: String,
    pub to: String,
    /// Whether any part of it was set by hand.
    pub by_hand: bool,
    /// Whether the arms are steered round the body during it, which is done
    /// only where the change would otherwise put a hand through the body.
    pub steered: bool,
    /// Moment of the action entered at which it was entered, and the
    /// seconds the change takes.
    pub entered_at: f32,
    pub seconds: f32,
}

/// One value dying away from an offset and a velocity to nothing.
#[derive(Clone, Copy, Debug, Default)]
struct Decay {
    /// Unit direction of the offset; the decay runs along it.
    direction: Vec3,
    start: f32,
    velocity: f32,
    acceleration: f32,
    duration: f32,
    // Coefficients of the fifth, fourth and third powers of time.
    fifth: f32,
    fourth: f32,
    third: f32,
}

impl Decay {
    fn new(offset: Vec3, velocity: Vec3, duration: f32) -> Self {
        let start = offset.length();
        if start < 1e-6 || duration <= 0.0 {
            return Self::default();
        }
        let direction = offset * (1.0 / start);
        // Only velocity toward the target is kept; velocity away from it
        // would carry the body past where it was before turning back.
        let velocity = velocity.dot(direction).min(0.0);
        // A body already closing fast arrives early rather than overshooting.
        let duration = if velocity < 0.0 {
            duration.min(-5.0 * start / velocity)
        } else {
            duration
        };
        let (t, t2) = (duration, duration * duration);
        let acceleration = ((-8.0 * velocity * t - 20.0 * start) / t2).max(0.0);
        Self {
            direction,
            start,
            velocity,
            acceleration,
            duration,
            fifth: -(acceleration * t2 + 6.0 * velocity * t + 12.0 * start) / (2.0 * t2 * t2 * t),
            fourth: (3.0 * acceleration * t2 + 16.0 * velocity * t + 30.0 * start)
                / (2.0 * t2 * t2),
            third: -(3.0 * acceleration * t2 + 12.0 * velocity * t + 20.0 * start) / (2.0 * t2 * t),
        }
    }

    fn at(&self, time: f32) -> Vec3 {
        if time >= self.duration {
            return Vec3::ZERO;
        }
        let t = time;
        let value =
            ((((self.fifth * t + self.fourth) * t + self.third) * t + self.acceleration * 0.5) * t
                + self.velocity)
                * t
                + self.start;
        self.direction * value
    }
}

/// The offset between the action left and the action entered, dying away.
#[derive(Clone, Debug)]
pub struct Transition {
    rotations: Vec<Decay>,
    root: Decay,
    /// What each hand has left of its way round the trunk.
    hands: Vec<Decay>,
    gesture_start_speed: f32,
    elapsed: f32,
    duration: f32,
}

impl Transition {
    /// Begin a transition. `from` is the body's pose now and `velocity` its
    /// rate of change per second; `to` is the pose of the action entered, at
    /// its point of entry. `paces` scales the time each role takes.
    pub fn start(
        from: &RigPose,
        velocity: &RigPose,
        to: &RigPose,
        duration: f32,
        paces: &[f32],
    ) -> Self {
        let slowest = paces.iter().copied().fold(1.0f32, f32::max);
        let rotations = from
            .rotations
            .iter()
            .zip(&to.rotations)
            .zip(&velocity.rotations)
            .enumerate()
            .map(|(role, ((from, to), velocity))| {
                let pace = paces.get(role).copied().unwrap_or(1.0);
                Decay::new(*from - *to, *velocity, duration * pace)
            })
            .collect();
        let duration_of_all = duration * slowest;
        Self {
            rotations,
            root: Decay::new(
                from.root_offset - to.root_offset,
                velocity.root_offset,
                duration,
            ),
            hands: Vec::new(),
            gesture_start_speed: GESTURE_START_SPEED,
            elapsed: 0.0,
            duration: duration_of_all,
        }
    }

    /// Give each hand a way round the trunk to cover, as (angle, distance
    /// out, height), over the time the hands take. `speeds` is how fast each
    /// hand is already moving in the same measure, so that a hand in motion
    /// carries on rather than starting again from a standstill.
    pub fn set_hands(&mut self, ways: &[Vec3], speeds: &[Vec3], duration: f32) {
        self.hands = ways
            .iter()
            .enumerate()
            .map(|(hand, way)| {
                let speed = speeds.get(hand).copied().unwrap_or(Vec3::ZERO);
                Decay::new(*way, speed, duration)
            })
            .collect();
        self.duration = self.duration.max(duration);
    }

    /// Add to `pose` the offset there would be `time` seconds into the
    /// change, without advancing it: for looking ahead along the change.
    pub fn offset_at(&self, time: f32, pose: &mut RigPose) {
        for (rotation, decay) in pose.rotations.iter_mut().zip(&self.rotations) {
            *rotation = *rotation + decay.at(time);
        }
        pose.root_offset = pose.root_offset + self.root.at(time);
    }

    /// What each hand has left of its way round the trunk now.
    pub fn hands_left(&self, out: &mut Vec<Vec3>) {
        out.clear();
        out.extend(self.hands.iter().map(|decay| decay.at(self.elapsed)));
    }

    pub fn finished(&self) -> bool {
        self.elapsed >= self.duration
    }

    /// Speed at which a one-shot action entered by this transition should
    /// play for now: slow while the body is still far from it, full speed by
    /// the time the body has caught up.
    pub fn gesture_speed(&self) -> f32 {
        let progress = if self.duration > 0.0 {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.gesture_start_speed + (1.0 - self.gesture_start_speed) * progress
    }

    /// How far through the change is, from 0 to 1.
    pub fn progress(&self) -> f32 {
        if self.duration > 0.0 {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// Set the share of its speed at which an action entered starts.
    pub fn set_gesture_start_speed(&mut self, speed: f32) {
        self.gesture_start_speed = speed.clamp(0.0, 1.0);
    }

    /// How long the whole change takes, in seconds.
    pub fn seconds(&self) -> f32 {
        self.duration
    }

    /// Advance by `dt` seconds and add what is left of the offset to `pose`.
    pub fn apply(&mut self, dt: f32, pose: &mut RigPose) {
        self.elapsed += dt;
        for (rotation, decay) in pose.rotations.iter_mut().zip(&self.rotations) {
            *rotation = *rotation + decay.at(self.elapsed);
        }
        pose.root_offset = pose.root_offset + self.root.at(self.elapsed);
    }
}

/// How unlike two poses of a character `height` tall are: a weighted sum of
/// squared differences, and the largest single turn between them in degrees.
pub fn difference(a: &RigPose, b: &RigPose, weights: &[f32], height: f32) -> (f32, f32) {
    let mut total = 0.0;
    let mut largest = 0.0f32;
    for ((a, b), weight) in a.rotations.iter().zip(&b.rotations).zip(weights) {
        let turn = (*a - *b).length();
        total += turn * turn * weight;
        if *weight >= 1.0 {
            largest = largest.max(turn);
        }
    }
    let moved = (a.root_offset - b.root_offset).length() / (DISPLACEMENT_PER_DEGREE * height);
    (total + moved * moved, largest.max(moved))
}

/// The moment of `clip` at which to enter it from the pose `from`. An action
/// that plays through once is entered at its start; one that repeats, where
/// it is nearest the pose.
pub fn entry_time(
    clip: &Clip,
    from: &RigPose,
    weights: &[f32],
    height: f32,
    scratch: &mut RigPose,
) -> f32 {
    if !clip.looping {
        return 0.0;
    }
    let steps = (clip.duration / ENTRY_STEP).floor() as usize;
    let mut best = (0.0, f32::INFINITY);
    for step in 0..=steps {
        let time = step as f32 * ENTRY_STEP;
        if time >= clip.duration {
            break;
        }
        clip.sample(time, 1.0, scratch);
        let (cost, _) = difference(from, scratch, weights, height);
        // Entering at the start is preferred unless another moment is
        // clearly nearer.
        if cost < best.1 * 0.9 {
            best = (time, cost);
        }
    }
    best.0
}

/// The longest a change into a one-shot gesture of the given length may
/// take: a share of the gesture, and never less than a short beat.
pub fn gesture_entry_limit(gesture_seconds: f32) -> f32 {
    (gesture_seconds * GESTURE_ENTRY_SHARE).max(SHORTEST_GESTURE_ENTRY)
}

/// How long a transition between two poses takes, given the time asked
/// for, the largest turn between them in degrees, and how far the hand that
/// travels furthest has to go, as a share of the character's height.
pub fn duration(base: f32, largest_turn: f32, hand_travel: f32) -> f32 {
    let size = (largest_turn / LARGE_CHANGE).clamp(0.0, 1.0);
    let by_size = base * (SMALL_CHANGE_TIME + (LARGE_CHANGE_TIME - SMALL_CHANGE_TIME) * size);
    let by_travel = PEAK_OVER_AVERAGE * hand_travel / COMFORTABLE_HAND_SPEED;
    by_size.max(by_travel).min(LONGEST_CHANGE.max(by_size))
}

/// How the time a role takes compares with the others: the head leads, the
/// trunk follows, and each arm settles from the shoulder outward.
pub fn pace(role: &str) -> f32 {
    let part = role
        .rsplit_once('_')
        .filter(|(_, side)| matches!(*side, "l" | "r"))
        .map_or(role, |(part, _)| part);
    match part {
        "head" | "neck" => 0.8,
        "hips" | "spine" | "chest" | "upper_chest" => 0.9,
        "shoulder" | "upper_arm" => 1.0,
        "lower_arm" => 1.08,
        "hand" => 1.15,
        _ if ["thumb", "index", "middle", "ring", "pinky"]
            .iter()
            .any(|finger| part.starts_with(finger)) =>
        {
            1.2
        }
        _ => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(head: f32) -> RigPose {
        RigPose {
            rotations: vec![Vec3::new(head, 0.0, 0.0)],
            root_offset: Vec3::ZERO,
        }
    }

    fn head_after(transition: &mut Transition, dt: f32, target: f32) -> f32 {
        let mut out = pose(target);
        transition.apply(dt, &mut out);
        out.rotations[0].x
    }

    #[test]
    fn a_body_at_rest_eases_from_the_old_pose_to_the_new() {
        let mut transition = Transition::start(&pose(40.0), &pose(0.0), &pose(0.0), 1.0, &[]);

        assert!((head_after(&mut transition, 0.0, 0.0) - 40.0).abs() < 1e-3);
        assert!((head_after(&mut transition, 0.5, 0.0) - 20.0).abs() < 1e-3);
        assert!(head_after(&mut transition, 0.5, 0.0).abs() < 1e-3);
        assert!(transition.finished());
    }

    #[test]
    fn a_moving_body_keeps_moving_as_the_transition_starts() {
        // The head is at 40 degrees, the new action wants 0, and the head is
        // already on its way there at 60 degrees a second.
        let mut moving = Transition::start(&pose(40.0), &pose(-60.0), &pose(0.0), 1.0, &[]);
        let mut still = Transition::start(&pose(40.0), &pose(0.0), &pose(0.0), 1.0, &[]);

        let moved = 40.0 - head_after(&mut moving, 0.05, 0.0);
        let eased = 40.0 - head_after(&mut still, 0.05, 0.0);

        // In the first twentieth of a second it covers about what its
        // velocity says, where a body starting from rest has barely moved.
        assert!((moved - 3.0).abs() < 0.6, "moved {moved}");
        assert!(eased < 0.3, "eased {eased}");
    }

    #[test]
    fn a_body_moving_away_does_not_overshoot() {
        let mut transition = Transition::start(&pose(40.0), &pose(200.0), &pose(0.0), 1.0, &[]);
        let mut furthest = 0.0f32;
        for _ in 0..40 {
            furthest = furthest.max(head_after(&mut transition, 0.025, 0.0));
        }
        assert!(furthest <= 40.0 + 1e-3, "went out to {furthest}");
    }

    #[test]
    fn the_most_specific_hand_set_rule_applies() {
        let rule = |time: f32| BlendRule {
            time: Some(time),
            ..BlendRule::default()
        };
        let rules = BlendRules::from([
            ("*>*".to_string(), rule(1.0)),
            ("*>wave".to_string(), rule(2.0)),
            ("nod>*".to_string(), rule(3.0)),
            ("nod>wave".to_string(), rule(4.0)),
        ]);

        assert_eq!(rule_for(&rules, "nod", "wave"), Some(rule(4.0)));
        assert_eq!(rule_for(&rules, "nod", "idle"), Some(rule(3.0)));
        assert_eq!(rule_for(&rules, "idle", "wave"), Some(rule(2.0)));
        assert_eq!(rule_for(&rules, "idle", "talk"), Some(rule(1.0)));
        assert_eq!(rule_for(&BlendRules::new(), "idle", "talk"), None);
    }

    #[test]
    fn larger_changes_are_given_longer() {
        assert!((duration(0.5, 0.0, 0.0) - 0.3).abs() < 1e-5);
        assert!((duration(0.5, 60.0, 0.0) - 0.55).abs() < 1e-5);
        assert!((duration(0.5, 500.0, 0.0) - 0.8).abs() < 1e-5);
    }

    #[test]
    fn a_hand_with_far_to_go_is_not_rushed() {
        // A third of the character's height in the 0.3 s a small turn would
        // get means a hand moving two heights a second at its fastest; it is
        // given the time to do it at a relaxed speed.
        let given = duration(0.5, 0.0, 0.32);
        let relaxed = PEAK_OVER_AVERAGE * 0.32 / COMFORTABLE_HAND_SPEED;
        assert!((given - relaxed).abs() < 1e-4, "given {given}");
        // But no change drags on however far the hand has to go.
        assert!((duration(0.5, 0.0, 5.0) - LONGEST_CHANGE).abs() < 1e-5);
    }

    #[test]
    fn the_head_settles_before_the_hands() {
        assert!(pace("head") < pace("upper_arm_l"));
        assert!(pace("upper_arm_l") < pace("lower_arm_l"));
        assert!(pace("lower_arm_r") < pace("hand_r"));
        assert!(pace("hand_r") < pace("index_1_r"));
        assert_eq!(pace("upper_leg_l"), 1.0);
    }
}
