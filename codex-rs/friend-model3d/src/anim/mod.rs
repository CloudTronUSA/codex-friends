//! Character animation: keyframed actions, changes between them, automatic
//! life-like motion, spring bones and cloth.
//!
//! [`Animator`] is the entry point. Tell it which action to play (directly or
//! through a [`director::Directive`]), call [`Animator::update`] once per
//! frame, and pass the pose and face it returns to the renderer.

pub mod body;
pub mod bvh;
pub mod clip;
pub mod cloth;
pub mod collada;
pub mod director;
pub mod guard;
pub mod retarget;
pub mod rig;
pub mod spring;
pub mod transition;

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde::Deserialize;

use crate::Character;
use crate::FaceState;
use crate::config::Blink;
use crate::glb::Model;
use crate::math::Quat;
use crate::math::Vec3;
use crate::math::smoothstep;
use crate::skeleton::Pose;
use clip::Clip;
use clip::ClipFile;
use cloth::Cloth;
use director::Directive;
use director::Director;
use director::Mood;
use director::Situation;
use rig::Rig;
use rig::RigPose;
use spring::Springs;

/// Seconds asked for a change of action when the caller names none; the
/// engine stretches or shortens it to suit the change.
pub const CHANGE_TIME: f32 = 1.0;

/// Time asked for when an action that has played through hands back by
/// itself. Coming to rest after a gesture is unhurried: asked for less, the
/// body is back at rest before the gesture has registered, which reads as
/// snapping back.
const HANDOVER_FADE: f32 = 1.1;

/// How many moments along a change are looked at to see whether it would
/// put a hand through the body, and how deep counts, as a share of the
/// character's height.
const STEERING_LOOKAHEAD: usize = 24;
const STEERING_DEPTH: f32 = 0.00429;

/// Seconds the face a gesture ended on is kept after it hands back, so the
/// expression does not switch off with the gesture.
const FACE_AFTERGLOW: f32 = 1.6;

/// Seconds for eye contact to come back once an action lets the head return
/// toward the viewer, and to give way when an action takes the head away.
/// Without the first, a head rising from a bow is whipped round to the
/// viewer the moment it comes within range.
const EYE_CONTACT_RETURN: f32 = 0.7;
const EYE_CONTACT_YIELD: f32 = 0.3;

const BREATH_PERIOD: f32 = 3.6;
const SWAY_PERIOD: f32 = 7.3;

/// Shortest and longest wait between blinks, in seconds.
const BLINK_INTERVAL: (f32, f32) = (2.2, 5.5);
/// Time spent half-closing, closed, and half-opening.
const BLINK_PHASES: (f32, f32, f32) = (0.05, 0.09, 0.06);

/// Where the viewer is taken to be until told otherwise, in heights of the
/// character: in front, at about head height.
const DEFAULT_VIEWER: [f32; 3] = [0.0, 0.9117, 2.681];
/// How far from the viewer, in degrees, an action may turn the head before
/// eye contact starts to give way to it, and where it gives way entirely. A
/// glance aside is brought back to the viewer; a head hung in dejection or
/// thrown back in a laugh is acting, and is left as the action has it.
const HEAD_TURN_YIELD: (f32, f32) = (45.0, 75.0);

/// Loudness to move the mouth by for speech that has no sound to measure,
/// `seconds` into it: conversational, rising and falling by syllable and
/// phrase, with short pauses.
pub fn unvoiced_speech_level(seconds: f32) -> f32 {
    let syllable = (seconds * 5.5 * std::f32::consts::PI).sin().abs();
    let phrase = if (seconds * 0.45).fract() < 0.8 {
        1.0
    } else {
        0.0
    };
    let stress = 0.35 + 0.2 * (seconds * 1.3).sin().abs();
    syllable * phrase * stress
}

/// The contents of an actions file.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionsFile {
    pub actions: BTreeMap<String, ClipFile>,
    /// Rules set by hand for changes between actions; see
    /// [`transition::BlendRules`]. Changes without one follow the rules the
    /// engine works out.
    #[serde(default)]
    pub blends: transition::BlendRules,
}

/// Pose and face for one frame.
pub struct AnimationFrame<'a> {
    pub pose: &'a Pose,
    pub face: FaceState,
}

pub struct Animator {
    rig: Rig,
    clips: BTreeMap<String, Clip>,
    springs: Springs,
    cloth: Cloth,
    /// The action played at the start and after an action that plays
    /// through once and names no successor: what the idle situation plays.
    rest_action: String,
    /// The character's height, which lengths are judged against.
    height: f32,
    /// The drawings of the face that the animator itself puts on.
    blink: Option<Blink>,
    shut_eyes: Vec<String>,
    speech: Vec<(f32, String)>,

    current: String,
    time: f32,
    speed: f32,
    amplitude: f32,

    /// What is left of the action before this one, dying away.
    transition: Option<transition::Transition>,
    /// The time asked for a change of action that is yet to be set up.
    entering: Option<f32>,
    /// Seconds spent in the current action since it was entered.
    dwell: f32,
    /// Rules set by hand for changes between actions, the rule in force for
    /// the change being set up, and what was decided for the last change.
    blends: transition::BlendRules,
    rule: Option<transition::BlendRule>,
    change_from: String,
    last_change: Option<transition::ChangeReport>,
    /// The body's pose a frame ago and how long ago that was, for its velocity.
    previous: RigPose,
    previous_dt: f32,
    /// How much each role counts when poses are compared, and how the time
    /// it takes to change compares with the others'.
    weights: Vec<f32>,
    paces: Vec<f32>,
    scratch: RigPose,
    scratch_pose: Pose,
    /// Whether the arms are being steered round the body during this change.
    steering: bool,
    hands_left: Vec<Vec3>,
    guard: guard::HandGuard,

    sampled: RigPose,
    output: RigPose,
    pose: Pose,

    clock: f32,
    face: FaceState,
    speech_level: f32,
    /// How far eye contact is engaged, from 0 to 1, and the last time step.
    eye_contact: f32,
    frame_dt: f32,
    /// The face the last gesture ended on, and how long it has left.
    afterglow: Option<(Option<String>, Option<String>, f32)>,
    blink_started: Option<f32>,
    next_blink: f32,
    blinking: bool,
    random: u32,
    roles: LayerRoles,
    /// Head joint and its world rotation at rest, for facing the viewer.
    head: Option<(usize, Quat)>,
    attention: f32,
    viewer: Vec3,
    fk_rotations: Vec<Quat>,
    fk_positions: Vec<Vec3>,
}

/// Roles the automatic layers move, where the rig has them.
#[derive(Clone, Copy, Debug, Default)]
struct LayerRoles {
    chest: Option<usize>,
    upper_chest: Option<usize>,
    head: Option<usize>,
    shoulder_l: Option<usize>,
    shoulder_r: Option<usize>,
}

impl Animator {
    /// Build an animator for a character from the text of an actions file.
    pub fn new(character: &Character, actions_json: &str) -> Result<Self> {
        let file: ActionsFile = serde_json::from_str(actions_json).context("parse actions file")?;
        let config = &character.config;
        let rest = character.rest_pose();
        let rig = Rig::new(&character.model, &rest, &config.model.rig)?;
        let mut clips = BTreeMap::new();
        for (name, clip_file) in &file.actions {
            clips.insert(name.clone(), Clip::from_file(name, clip_file, &rig)?);
        }
        for (name, clip) in &clips {
            if let Some(then) = &clip.then
                && !clips.contains_key(then)
            {
                bail!("action {name} continues with unknown action {then:?}");
            }
        }
        // Working out what each situation plays also checks that the friend
        // file and the actions agree.
        let director = Director::new(config, clips.keys().map(String::as_str))?;
        let rest_action = director
            .direct(Situation::Idle, Mood::NEUTRAL, /*speaking*/ false)
            .action;
        let springs = Springs::new(&character.model, &config.motion.springs)?;
        let cloth = Cloth::new(&character.model, &rest, &config.motion.cloth)?;
        let role_count = rig.role_count();
        // When poses are compared, the trunk and limbs decide; fingers and
        // toes barely count.
        let weights = rig
            .role_names()
            .iter()
            .map(|role| {
                let small = ["thumb", "index", "middle", "ring", "pinky", "toes"]
                    .iter()
                    .any(|part| role.starts_with(part));
                if small { 0.05 } else { 1.0 }
            })
            .collect();
        let paces = rig
            .role_names()
            .iter()
            .map(|role| transition::pace(role))
            .collect();
        // What swings by itself is no obstacle to a hand; the rest of the
        // body is.
        let swinging: Vec<String> = config
            .motion
            .springs
            .iter()
            .flat_map(|chain| chain.joints.iter().cloned())
            .collect();
        let guard = guard::HandGuard::new(&character.model, &rest, &config.model.rig, &swinging);
        let face = config.model.face.as_ref();
        let height = character.model.height;
        let head = rig.joint("head");
        let roles = LayerRoles {
            chest: rig.role("chest"),
            upper_chest: rig.role("upper_chest"),
            head: rig.role("head"),
            shoulder_l: rig.role("shoulder_l"),
            shoulder_r: rig.role("shoulder_r"),
        };
        Ok(Self {
            rig,
            clips,
            springs,
            cloth,
            current: rest_action.clone(),
            rest_action,
            height,
            blink: face.and_then(|face| face.blink.clone()),
            shut_eyes: face.map(|face| face.shut_eyes.clone()).unwrap_or_default(),
            speech: face.map(|face| face.speech.clone()).unwrap_or_default(),
            time: 0.0,
            speed: 1.0,
            amplitude: 1.0,
            transition: None,
            entering: None,
            dwell: 0.0,
            blends: file.blends,
            rule: None,
            change_from: String::new(),
            last_change: None,
            previous: RigPose::neutral(role_count),
            previous_dt: 0.0,
            weights,
            paces,
            scratch: RigPose::neutral(role_count),
            scratch_pose: rest.clone(),
            steering: false,
            hands_left: Vec::new(),
            guard,
            sampled: RigPose::neutral(role_count),
            output: RigPose::neutral(role_count),
            pose: rest,
            clock: 0.0,
            face: FaceState::default(),
            speech_level: 0.0,
            eye_contact: 1.0,
            frame_dt: 0.0,
            afterglow: None,
            blink_started: None,
            next_blink: BLINK_INTERVAL.0,
            blinking: true,
            random: 0x2545_F491,
            roles,
            head,
            attention: 0.0,
            viewer: Vec3::from_array(DEFAULT_VIEWER) * height,
            fk_rotations: Vec::new(),
            fk_positions: Vec::new(),
        })
    }

    /// Build an animator from an actions file on disk.
    pub fn load(character: &Character, path: &Path) -> Result<Self> {
        let json =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::new(character, &json).with_context(|| format!("load actions {}", path.display()))
    }

    pub fn actions(&self) -> impl Iterator<Item = &str> {
        self.clips.keys().map(String::as_str)
    }

    pub fn current_action(&self) -> &str {
        &self.current
    }

    /// Length of an action in seconds.
    pub fn action_duration(&self, action: &str) -> Option<f32> {
        self.clips.get(action).map(|clip| clip.duration)
    }

    /// Start an action, blending from the current body state over `fade` seconds.
    pub fn play(&mut self, action: &str, fade: f32) -> Result<()> {
        if !self.clips.contains_key(action) {
            let known = self.actions().collect::<Vec<_>>().join(", ");
            bail!("unknown action {action:?}; available: {known}");
        }
        self.enter(action, fade);
        Ok(())
    }

    /// Change to an action known to exist; see the `transition` module for
    /// the rules.
    fn enter(&mut self, action: &str, fade: f32) {
        let Some(clip) = self.clips.get(action) else {
            return;
        };
        self.transition = None;
        self.change_from = std::mem::replace(&mut self.current, action.to_string());
        self.dwell = 0.0;
        if fade <= 0.0 {
            self.entering = None;
            self.rule = None;
            self.time = 0.0;
            return;
        }
        // A rule set by hand for this change decides what it sets; the rest
        // is worked out.
        self.rule = transition::rule_for(&self.blends, &self.change_from, action);
        // Enter where the action's pose is nearest the body's present one.
        // The change itself is set up on the next update, which has the
        // model to measure how far the hands must travel.
        self.time = match self.rule.and_then(|rule| rule.enter) {
            Some(enter) => clip.local_time(enter),
            None => transition::entry_time(
                clip,
                &self.output,
                &self.weights,
                self.height,
                &mut self.scratch,
            ),
        };
        self.entering = Some(fade);
    }

    /// Change to an action the way a director's instruction does: blended
    /// by the rule for this pair of actions, hand-set or worked out.
    pub fn change_to(&mut self, action: &str) -> Result<()> {
        self.play(action, CHANGE_TIME)
    }

    /// Whether an action repeats until told otherwise, rather than playing
    /// through once and handing back.
    pub fn action_loops(&self, action: &str) -> Option<bool> {
        self.clips.get(action).map(|clip| clip.looping)
    }

    /// What was decided for the most recent change of action.
    pub fn last_change(&self) -> Option<&transition::ChangeReport> {
        self.last_change.as_ref()
    }

    /// Set up the change into the action just entered.
    fn begin_transition(&mut self, model: &Model, fade: f32) {
        let Some(clip) = self.clips.get(&self.current) else {
            return;
        };
        clip.sample(self.time, self.amplitude, &mut self.scratch);
        let (_, largest) =
            transition::difference(&self.output, &self.scratch, &self.weights, self.height);
        // How far the hands have to go, from where they were last frame to
        // where the action entered has them.
        self.rig.apply(&self.scratch, &mut self.scratch_pose);
        let there = self.guard.wrists(
            model,
            &self.scratch_pose,
            &mut self.fk_rotations,
            &mut self.fk_positions,
        );
        let here = self.guard.wrists(
            model,
            &self.pose,
            &mut self.fk_rotations,
            &mut self.fk_positions,
        );
        let travel = here
            .iter()
            .zip(&there)
            .map(|(here, there)| (*here - *there).length())
            .fold(0.0, f32::max);
        // The body's velocity, from the last two frames.
        let mut velocity = RigPose::neutral(self.output.rotations.len());
        if self.previous_dt > 1e-4 {
            let rate = 1.0 / self.previous_dt;
            for ((velocity, now), before) in velocity
                .rotations
                .iter_mut()
                .zip(&self.output.rotations)
                .zip(&self.previous.rotations)
            {
                *velocity = (*now - *before) * rate;
            }
            velocity.root_offset = (self.output.root_offset - self.previous.root_offset) * rate;
        }
        let duration = self.rule.and_then(|rule| rule.time).unwrap_or_else(|| {
            let worked_out = transition::duration(fade, largest, travel / self.height);
            if clip.looping {
                worked_out
            } else {
                worked_out.min(transition::gesture_entry_limit(clip.duration))
            }
        });
        let mut change = transition::Transition::start(
            &self.output,
            &velocity,
            &self.scratch,
            duration,
            &self.paces,
        );
        // Left to itself, would this change put a hand or an elbow through
        // the body? Only then are the arms steered; otherwise they are left
        // exactly as the two actions and the blend between them have them.
        self.steering = (1..STEERING_LOOKAHEAD).any(|step| {
            let time = duration * step as f32 / STEERING_LOOKAHEAD as f32;
            // Where the action will be by then, with what is left of the
            // difference by then.
            clip.sample(
                self.time + time * self.speed,
                self.amplitude,
                &mut self.sampled,
            );
            change.offset_at(time, &mut self.sampled);
            self.rig.apply(&self.sampled, &mut self.scratch_pose);
            self.guard.depth(
                model,
                &self.scratch_pose,
                &mut self.fk_rotations,
                &mut self.fk_positions,
            ) > STEERING_DEPTH * self.height
        });
        self.rig.apply(&self.scratch, &mut self.scratch_pose);
        // The hands' way from here to there, measured round the trunk.
        let ways = self.guard.way_round(
            model,
            &self.pose,
            &self.scratch_pose,
            &mut self.fk_rotations,
            &mut self.fk_positions,
        );
        // How fast the hands are already moving round the trunk, from where
        // they were a frame ago.
        let mut speeds = Vec::new();
        if self.previous_dt > 1e-4 {
            self.rig.apply(&self.previous, &mut self.scratch_pose);
            speeds = self.guard.way_round(
                model,
                &self.pose,
                &self.scratch_pose,
                &mut self.fk_rotations,
                &mut self.fk_positions,
            );
            for speed in &mut speeds {
                *speed = *speed * (1.0 / self.previous_dt);
            }
        }
        change.set_hands(&ways, &speeds, duration * transition::pace("hand_l"));
        if let Some(speed) = self.rule.and_then(|rule| rule.start_speed) {
            change.set_gesture_start_speed(speed);
        }
        self.last_change = Some(transition::ChangeReport {
            from: self.change_from.clone(),
            to: self.current.clone(),
            by_hand: self.rule.is_some(),
            steered: self.steering,
            entered_at: self.time,
            seconds: change.seconds(),
        });
        self.transition = Some(change);
    }

    /// Follow a director's instruction. Replaying the action already playing
    /// only updates speed, breadth and face, so a loop is not restarted.
    pub fn apply(&mut self, directive: &Directive, fade: f32) -> Result<()> {
        if directive.action != self.current {
            self.play(&directive.action, fade)?;
        }
        self.speed = directive.speed.max(0.0);
        self.amplitude = directive.amplitude.max(0.0);
        self.set_face(&directive.eyes, &directive.mouth);
        Ok(())
    }

    /// Eye and mouth drawings to wear when nothing else overrides them.
    pub fn set_face(&mut self, eyes: &str, mouth: &str) {
        self.face = FaceState {
            eyes: eyes.to_string(),
            mouth: mouth.to_string(),
        };
    }

    /// How much the head turns toward the viewer, from 0 (the action alone
    /// decides where the character looks) to 1 (always at the viewer).
    pub fn set_attention(&mut self, attention: f32) {
        self.attention = attention.clamp(0.0, 1.0);
    }

    /// Where the viewer's eye is, in model space (the camera position).
    pub fn set_viewer(&mut self, position: Vec3) {
        self.viewer = position;
    }

    /// Whether the character blinks. A blink is over in a fifth of a
    /// second, so it is only worth showing when frames come several times
    /// faster than that. Turning it off ends a blink under way.
    pub fn set_blinking(&mut self, blinking: bool) {
        self.blinking = blinking;
    }

    /// Loudness of speech right now, from 0 (silent) to 1; drives the mouth.
    pub fn set_speech_level(&mut self, level: f32) {
        self.speech_level = level.clamp(0.0, 1.0);
    }

    /// Advance by `dt` seconds and return this frame's pose and face.
    pub fn update(&mut self, model: &Model, dt: f32) -> AnimationFrame<'_> {
        let dt = dt.max(0.0);
        self.frame_dt = dt;
        if let Some(fade) = self.entering.take() {
            self.begin_transition(model, fade);
        }
        self.clock += dt;
        self.dwell += dt;
        // A gesture entered from another pose waits for the body to catch up.
        let waiting = match (&self.transition, self.clips.get(&self.current)) {
            (Some(change), Some(clip)) if !clip.looping => change.gesture_speed(),
            _ => 1.0,
        };
        self.time += dt * self.speed * waiting;

        // A finished one-shot hands over to its successor.
        if let Some(clip) = self.clips.get(&self.current)
            && clip.finished(self.time)
        {
            let next = clip
                .then
                .clone()
                .unwrap_or_else(|| self.rest_action.clone());
            if next != self.current && self.clips.contains_key(&next) {
                // The face the gesture ended on stays a while.
                self.afterglow = Some((
                    clip.eyes_at(clip.duration).map(str::to_string),
                    clip.mouth_at(clip.duration).map(str::to_string),
                    FACE_AFTERGLOW,
                ));
                self.enter(&next, HANDOVER_FADE);
                // Set the change up now, while the body's pose is still the
                // finished action's: later in this update it becomes the
                // successor's, and there would be nothing left to ease from.
                if let Some(fade) = self.entering.take() {
                    self.begin_transition(model, fade);
                }
            }
        }

        let mut clip_eyes = None;
        let mut clip_mouth = None;
        if let Some(clip) = self.clips.get(&self.current) {
            clip.sample(self.time, self.amplitude, &mut self.sampled);
            // What the action keys at this moment comes first; failing that,
            // what having stayed in it this long has brought to the face.
            let (lingering_eyes, lingering_mouth) = clip.linger_at(self.dwell);
            clip_eyes = clip
                .eyes_at(self.time)
                .or(lingering_eyes)
                .map(str::to_string);
            clip_mouth = clip
                .mouth_at(self.time)
                .or(lingering_mouth)
                .map(str::to_string);
            // What is left of the last gesture's face comes before the
            // lingering face of the action it handed back to.
            if let Some((eyes, mouth, left)) = &mut self.afterglow {
                *left -= dt;
                if clip.eyes_at(self.time).is_none() {
                    clip_eyes = eyes.clone().or(clip_eyes);
                }
                if clip.mouth_at(self.time).is_none() {
                    clip_mouth = mouth.clone().or(clip_mouth);
                }
                if *left <= 0.0 {
                    self.afterglow = None;
                }
            }
        } else {
            self.sampled.reset();
        }

        // The action's own pose, plus what is left of the one before it.
        self.previous.clone_from(&self.output);
        self.previous_dt = dt;
        self.output.clone_from(&self.sampled);
        if let Some(transition) = &mut self.transition {
            transition.apply(dt, &mut self.output);
            if transition.finished() {
                self.transition = None;
            }
        }

        self.add_life_layers();
        self.rig.apply(&self.output, &mut self.pose);
        if self.transition.is_some() {
            // The body as the action being entered alone would have it.
            self.rig.apply(&self.sampled, &mut self.scratch_pose);
            // Feet stand where that action stands them all through the
            // change; a blend of leg joints would let them slide.
            self.guard.plant_feet(
                model,
                &mut self.pose,
                &self.scratch_pose,
                &mut self.fk_rotations,
                &mut self.fk_positions,
            );
        }
        if let Some(change) = self.transition.as_ref().filter(|_| self.steering) {
            // Hands go round the body, measured from where the new action
            // alone would have them, and nothing ends up inside it.
            change.hands_left(&mut self.hands_left);
            self.guard.go_round(
                model,
                &mut self.pose,
                &self.scratch_pose,
                &self.hands_left,
                &mut self.fk_rotations,
                &mut self.fk_positions,
            );
            // The guard lets go over the last part of the change.
            let strength = 1.0 - smoothstep(0.85, 1.0, change.progress());
            self.guard.apply(
                model,
                &mut self.pose,
                &mut self.fk_rotations,
                &mut self.fk_positions,
                strength,
            );
        }
        self.face_viewer(model);
        // Remove the life layers again so the next crossfade starts from the
        // action's own motion, not from a breath.
        self.remove_life_layers();
        self.springs.update(model, &mut self.pose, dt);
        self.cloth.update(model, &mut self.pose, dt);

        let eyes = self.blink_eyes(dt, clip_eyes);
        let mouth = self.speech_mouth().map(str::to_string).or(clip_mouth);
        AnimationFrame {
            pose: &self.pose,
            face: FaceState {
                eyes: eyes.unwrap_or_else(|| self.face.eyes.clone()),
                mouth: mouth.unwrap_or_else(|| self.face.mouth.clone()),
            },
        }
    }

    /// Turn the head part of the way from where the action points it toward
    /// the viewer.
    fn face_viewer(&mut self, model: &Model) {
        let Some((node, rest_world)) = self.head else {
            return;
        };
        if self.attention <= 0.0 {
            return;
        }
        crate::skeleton::forward_kinematics(
            model,
            &self.pose,
            &mut self.fk_rotations,
            &mut self.fk_positions,
        );
        let parent = match model.nodes[node].parent {
            Some(parent) => self.fk_rotations[parent],
            None => Quat::IDENTITY,
        };
        let world = self.fk_rotations[node];
        // The character faces +Z at rest; this is where the head faces now.
        let facing = (world * rest_world.conjugate()).rotate(Vec3::new(0.0, 0.0, 1.0));
        let toward_viewer = (self.viewer - self.fk_positions[node]).normalized();
        if toward_viewer.length() < 0.5 {
            return;
        }
        let turn = Quat::from_to(facing, toward_viewer).to_rotation_vector_degrees();
        // A head the action has turned far away is not wrenched round.
        let (start, end) = HEAD_TURN_YIELD;
        let wanted = 1.0 - smoothstep(start, end, turn.length());
        // Eye contact comes and goes over time rather than with the angle
        // alone, quicker to give way than to return.
        if self.frame_dt <= 0.0 {
            self.eye_contact = wanted;
        } else {
            let seconds = if wanted > self.eye_contact {
                EYE_CONTACT_RETURN
            } else {
                EYE_CONTACT_YIELD
            };
            let step = 1.0 - (-self.frame_dt / seconds).exp();
            self.eye_contact += (wanted - self.eye_contact) * step;
        }
        let held = self.eye_contact;
        let partial = Quat::from_rotation_vector_degrees(turn * (self.attention * held));
        self.pose.locals[node].rotation =
            (parent.conjugate() * (partial * world).normalized()).normalized();
    }

    /// Breathing and a slow tilt of the head, as rotation offsets per role.
    ///
    /// Nothing below the chest is touched: turning the hips swings the legs,
    /// and feet that swing slide across the floor. Shifts of weight belong to
    /// the actions, which keep the feet planted through them.
    fn life_offsets(&self) -> [(Option<usize>, Vec3); 5] {
        let breath = (self.clock / BREATH_PERIOD * std::f32::consts::TAU).sin();
        let sway = (self.clock / SWAY_PERIOD * std::f32::consts::TAU).sin();
        [
            // Breathing in opens the chest, lifts the shoulders, and the head
            // tips forward a touch to stay level.
            (self.roles.chest, Vec3::new(-0.9 * breath, 0.0, 0.0)),
            (self.roles.upper_chest, Vec3::new(-0.7 * breath, 0.0, 0.0)),
            (self.roles.shoulder_l, Vec3::new(0.0, 0.0, 1.0 * breath)),
            (self.roles.shoulder_r, Vec3::new(0.0, 0.0, -breath)),
            (self.roles.head, Vec3::new(0.9 * breath, 0.0, -0.4 * sway)),
        ]
    }

    fn add_life_layers(&mut self) {
        for (role, offset) in self.life_offsets() {
            if let Some(role) = role {
                self.output.rotations[role] = self.output.rotations[role] + offset;
            }
        }
    }

    fn remove_life_layers(&mut self) {
        for (role, offset) in self.life_offsets() {
            if let Some(role) = role {
                self.output.rotations[role] = self.output.rotations[role] - offset;
            }
        }
    }

    /// Eye drawing for this frame when a blink or the action overrides the face.
    fn blink_eyes(&mut self, dt: f32, clip_eyes: Option<String>) -> Option<String> {
        let Some(blink) = &self.blink else {
            return clip_eyes;
        };
        let base = clip_eyes.as_deref().unwrap_or(&self.face.eyes);
        // Eyes that are already shut do not blink.
        let can_blink = self.blinking && !self.shut_eyes.iter().any(|shut| shut == base);
        let half = blink.half.as_ref().unwrap_or(&blink.closed).clone();
        let closed = blink.closed.clone();

        match self.blink_started {
            Some(started) => {
                let elapsed = self.clock - started;
                let (closing, closed_for, opening) = BLINK_PHASES;
                if !can_blink || elapsed >= closing + closed_for + opening {
                    self.blink_started = None;
                    self.next_blink = self.clock + self.random_between(BLINK_INTERVAL);
                } else if elapsed < closing || elapsed >= closing + closed_for {
                    return Some(half);
                } else {
                    return Some(closed);
                }
            }
            None => {
                if can_blink && dt > 0.0 && self.clock >= self.next_blink {
                    self.blink_started = Some(self.clock);
                    return Some(half);
                }
            }
        }
        clip_eyes
    }

    /// Mouth drawing for the current speech loudness, if there is speech.
    fn speech_mouth(&self) -> Option<&str> {
        self.speech
            .iter()
            .rev()
            .find(|(loudness, _)| self.speech_level >= *loudness)
            .map(|(_, mouth)| mouth.as_str())
    }

    /// A repeatable pseudo-random value in a range (xorshift).
    fn random_between(&mut self, range: (f32, f32)) -> f32 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 17;
        self.random ^= self.random << 5;
        let unit = (self.random >> 8) as f32 / (1u32 << 24) as f32;
        range.0 + (range.1 - range.0) * unit
    }
}

#[cfg(test)]
mod tests;
