use pretty_assertions::assert_eq;

use super::director::Director;
use super::director::Mood;
use super::director::Situation;
use super::*;
use crate::config::CharacterConfig;
use crate::glb::test_support::skinned_strip_glb;

/// A friend file for the test strip: two joints, a face of named drawings
/// that cover none of its triangles, and one emotion.
const FRIEND: &str = r#"{
    "model": {
        "file": "strip.glb",
        "framing": {"center": [0, 1, 0], "height": 4.0, "aspect": 1.0},
        "rig": {"hips": "root", "head": "tip"},
        "face": {
            "material": "Skin",
            "cell": [0.01, 0.01],
            "eyes": {"rect": [0.9, 0.9, 0.95, 0.95], "default": "open", "cells": {
                "open": [0, 0], "half": [1, 0], "shut": [2, 0], "pained": [3, 0],
                "wink": [4, 0], "cross": [5, 0]}},
            "mouth": {"rect": [0.9, 0.8, 0.95, 0.85], "default": "closed", "cells": {
                "closed": [0, 0], "smile": [1, 0], "frown": [2, 0], "ajar": [3, 0],
                "open": [4, 0], "wide": [5, 0], "teeth": [6, 0]}},
            "blink": {"half": "half", "closed": "shut"},
            "shutEyes": ["shut", "pained"],
            "speech": [[0.08, "ajar"], [0.3, "open"], [0.6, "wide"]]
        }
    },
    "motion": {
        "actions": "actions.json",
        "emotions": {"annoyed": {"eyes": "cross", "mouth": "teeth", "speed": 0.2, "amplitude": 0.15}}
    }
}"#;

const ACTIONS: &str = r#"{"actions": {
    "idle": {"duration": 2.0, "tracks": {"head": [[0.0, [0, 0, 0]]]}},
    "nod": {"duration": 2.0, "tracks": {"head": [[0.0, [40, 0, 0]]]}},
    "wave": {"duration": 1.0, "loop": false, "then": "nod",
             "tracks": {"head": [[0.0, [0, 0, 20]]]},
             "eyes": [[0.0, "wink"]], "mouth": [[0.5, "smile"]]},
    "talking": {"duration": 1.0, "tracks": {"head": [[0.0, [5, 0, 0]]]}}
}}"#;

fn character() -> Character {
    character_from(FRIEND)
}

fn character_from(friend: &str) -> Character {
    let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
    Character::from_parts(model, CharacterConfig::from_json(friend).unwrap()).unwrap()
}

/// Degrees the head is tipped forward, read back from the pose.
fn head_pitch(character: &Character, pose: &Pose) -> f32 {
    let up = pose
        .world_rotation(&character.model, 1)
        .rotate(Vec3::new(0.0, 1.0, 0.0));
    up.z.atan2(up.y).to_degrees()
}

#[test]
fn starts_in_idle_and_lists_its_actions() {
    let character = character();
    let animator = Animator::new(&character, ACTIONS).unwrap();

    assert_eq!(animator.current_action(), "idle");
    assert_eq!(
        animator.actions().collect::<Vec<_>>(),
        vec!["idle", "nod", "talking", "wave"]
    );
    assert_eq!(animator.action_duration("wave"), Some(1.0));
}

#[test]
fn a_change_of_action_starts_at_the_old_pose_and_ends_at_the_new() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    animator.update(&character.model, 0.0);

    animator.play("nod", /*fade*/ 1.0).unwrap();
    let start = head_pitch(&character, animator.update(&character.model, 0.0).pose);
    let middle = head_pitch(&character, animator.update(&character.model, 0.5).pose);
    let end = head_pitch(&character, animator.update(&character.model, 0.6).pose);

    // Breathing adds under a degree of head motion on top of the action.
    assert!(start.abs() < 1.5, "start: {start}");
    // Part of the way there half way through (the head is quick to settle),
    // and arrived once it is over.
    assert!(middle > 12.0 && middle < 38.0, "middle: {middle}");
    assert!((end - 40.0).abs() < 1.5, "end: {end}");
}

#[test]
fn attention_turns_the_head_back_toward_the_viewer() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    // "nod" tips the head forty degrees down.
    animator.play("nod", 0.0).unwrap();
    let alone = head_pitch(&character, animator.update(&character.model, 0.0).pose);

    animator.set_viewer(Vec3::new(0.0, 1.0, 10.0));
    animator.set_attention(0.5);
    let half = head_pitch(&character, animator.update(&character.model, 0.0).pose);
    animator.set_attention(1.0);
    let full = head_pitch(&character, animator.update(&character.model, 0.0).pose);

    assert!((alone - 40.0).abs() < 1.5, "alone: {alone}");
    // The viewer is level with her head here, so facing them is zero pitch.
    assert!((half - 20.0).abs() < 2.0, "half: {half}");
    assert!(full.abs() < 1.0, "full: {full}");
}

#[test]
fn the_face_changes_the_longer_an_action_is_stayed_in() {
    let character = character();
    let actions = r#"{"actions": {
        "idle": {"duration": 2.0, "tracks": {"head": [[0.0, [0, 0, 0]]]}},
        "think": {"duration": 1.0, "tracks": {"head": [[0.0, [0, 0, 0]]]},
                  "linger": [[3.0, "wink", ""], [6.0, "", "smile"]]}
    }}"#;
    let mut animator = Animator::new(&character, actions).unwrap();
    animator.play("think", 0.0).unwrap();
    let face_after = |animator: &mut Animator, seconds: f32| {
        // Small steps, so a blink never spans the moment looked at.
        let mut face = animator.update(&character.model, 0.0).face;
        let mut left = seconds;
        while left > 0.0 {
            face = animator.update(&character.model, left.min(0.5)).face;
            left -= 0.5;
        }
        face
    };

    // The action loops every second; the face follows time spent in it.
    let plain = face_after(&mut animator, 2.0).mouth;
    let later = face_after(&mut animator, 1.5);
    let longer = face_after(&mut animator, 3.0);
    assert_ne!(plain, "smile");
    assert_eq!(later.mouth, plain);
    assert_eq!(longer.mouth, "smile");

    // Entering the action again starts the count again.
    animator.play("idle", 0.0).unwrap();
    animator.play("think", 0.0).unwrap();
    assert_eq!(face_after(&mut animator, 1.0).mouth, plain);
}

#[test]
fn an_action_that_ends_eases_into_its_successor() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    // "wave" plays once for a second with the head level, then hands over to
    // "nod", which tips the head forty degrees down.
    animator.play("wave", 0.0).unwrap();
    animator.update(&character.model, 0.98);

    // The frame on which it hands over: still where the wave left the head.
    let handed_over = head_pitch(&character, animator.update(&character.model, 0.04).pose);
    let soon_after = head_pitch(&character, animator.update(&character.model, 0.04).pose);
    let settled = head_pitch(&character, animator.update(&character.model, 2.0).pose);

    assert_eq!(animator.current_action(), "nod");
    assert!(handed_over.abs() < 3.0, "handed over at {handed_over}");
    assert!(soon_after < 12.0, "soon after: {soon_after}");
    assert!((settled - 40.0).abs() < 1.5, "settled: {settled}");
}

#[test]
fn a_head_the_action_turns_far_away_is_left_to_the_action() {
    let character = character();
    let actions = r#"{"actions": {
        "idle": {"duration": 2.0, "tracks": {"head": [[0.0, [0, 0, 0]]]}},
        "bow": {"duration": 2.0, "tracks": {"head": [[0.0, [85, 0, 0]]]}}
    }}"#;
    let mut animator = Animator::new(&character, actions).unwrap();
    animator.play("bow", 0.0).unwrap();
    animator.set_viewer(Vec3::new(0.0, 1.0, 10.0));
    animator.set_attention(1.0);

    let bowed = head_pitch(&character, animator.update(&character.model, 0.0).pose);

    // Full attention would otherwise lift the head back to level.
    assert!((bowed - 85.0).abs() < 1.5, "bowed: {bowed}");
}

#[test]
fn unknown_action_is_rejected_with_the_available_ones() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();

    let err = animator.play("dance", 0.2).unwrap_err();

    assert_eq!(
        err.to_string(),
        "unknown action \"dance\"; available: idle, nod, talking, wave"
    );
    assert_eq!(animator.current_action(), "idle");
}

#[test]
fn one_shot_action_hands_over_to_its_successor() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    animator.play("wave", 0.0).unwrap();

    animator.update(&character.model, 0.9);
    assert_eq!(animator.current_action(), "wave");
    animator.update(&character.model, 0.2);

    assert_eq!(animator.current_action(), "nod");
}

#[test]
fn action_face_keys_override_the_set_face() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    animator.set_face("open", "closed");
    animator.play("wave", 0.0).unwrap();

    let early = animator.update(&character.model, 0.1).face;
    let late = animator.update(&character.model, 0.5).face;

    assert_eq!(
        (early.eyes.as_str(), early.mouth.as_str()),
        ("wink", "closed")
    );
    assert_eq!((late.eyes.as_str(), late.mouth.as_str()), ("wink", "smile"));
}

#[test]
fn eyes_blink_at_intervals_through_half_and_closed() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    animator.set_face("open", "closed");

    let mut sequence: Vec<String> = Vec::new();
    for _ in 0..(12 * 100) {
        let eyes = animator.update(&character.model, 0.01).face.eyes;
        if sequence.last() != Some(&eyes) {
            sequence.push(eyes);
        }
    }

    // Twelve seconds hold at least two blinks, each open -> half -> shut -> half -> open.
    assert!(sequence.len() >= 9, "sequence: {sequence:?}");
    assert_eq!(&sequence[0..5], &["open", "half", "shut", "half", "open"]);
}

#[test]
fn with_blinking_off_the_eyes_stay_as_they_are() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    animator.set_face("open", "closed");

    // Turned off in the middle of a blink, the blink ends at once.
    let mut eyes = String::new();
    while eyes != "shut" {
        eyes = animator.update(&character.model, 0.01).face.eyes;
    }
    animator.set_blinking(false);
    for _ in 0..(12 * 100) {
        assert_eq!(animator.update(&character.model, 0.01).face.eyes, "open");
    }

    // Turned on again, there are blinks again.
    animator.set_blinking(true);
    let blinked =
        (0..(12 * 100)).any(|_| animator.update(&character.model, 0.01).face.eyes == "shut");
    assert!(blinked);
}

#[test]
fn shut_eyes_do_not_blink() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    animator.set_face("pained", "frown");

    for _ in 0..(12 * 100) {
        let eyes = animator.update(&character.model, 0.01).face.eyes;
        assert_eq!(eyes, "pained");
    }
}

#[test]
fn speech_level_opens_the_mouth_in_steps() {
    let character = character();
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    animator.set_face("open", "smile");
    let mut mouth_at = |level: f32| {
        animator.set_speech_level(level);
        animator.update(&character.model, 0.01).face.mouth
    };

    assert_eq!(mouth_at(0.0), "smile");
    assert_eq!(mouth_at(0.1), "ajar");
    assert_eq!(mouth_at(0.4), "open");
    assert_eq!(mouth_at(0.9), "wide");
    assert_eq!(mouth_at(0.0), "smile");
}

#[test]
fn directive_sets_action_face_and_scaling_without_restarting_a_loop() {
    let character = character_from(&FRIEND.replace(
        r#""actions": "actions.json","#,
        r#""actions": "actions.json", "situations": {"idle": {"whileSpeaking": "talking"}},"#,
    ));
    let mut animator = Animator::new(&character, ACTIONS).unwrap();
    let director = Director::new(&character.config, animator.actions()).unwrap();
    let talking = director.direct(Situation::Idle, Mood::NEUTRAL, /*speaking*/ true);

    animator.apply(&talking, 0.0).unwrap();
    animator.update(&character.model, 0.4);
    let annoyed = director.direct(
        Situation::Idle,
        Mood {
            emotion: character.config.motion.emotion("annoyed"),
            intensity: 1.0,
        },
        /*speaking*/ true,
    );
    animator.apply(&annoyed, 0.0).unwrap();
    let frame = animator.update(&character.model, 0.0);

    assert_eq!(frame.face.eyes, "cross");
    assert_eq!(frame.face.mouth, "teeth");
    // Amplitude 1.15 scales the talking action's five-degree head tip.
    let pitch = head_pitch(&character, frame.pose);
    assert!((pitch - 5.75).abs() < 1.5, "pitch: {pitch}");
    assert_eq!(animator.current_action(), "talking");
}

#[test]
fn actions_file_problems_are_reported() {
    let character = character();
    let message = |json: &str| format!("{:#}", Animator::new(&character, json).err().unwrap());

    assert!(
        message(r#"{"actions": {"nod": {"duration": 1.0}}}"#)
            .starts_with("there is no action for the idle situation"),
    );
    assert_eq!(
        message(r#"{"actions": {"idle": {"duration": 1.0, "loop": false, "then": "nap"}}}"#),
        "action idle continues with unknown action \"nap\""
    );
    assert!(message("{").starts_with("parse actions file"));
}
