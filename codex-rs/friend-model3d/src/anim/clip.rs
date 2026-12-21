//! Keyframed actions.
//!
//! A clip holds, for each role it animates, a list of timed rotation vectors
//! (degrees, see [`super::rig`]). Values between keys follow a Catmull-Rom
//! curve, which passes through every key and keeps motion smooth across them.
//! Looping clips treat their last key as leading back into their first.

use std::collections::BTreeMap;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde::Deserialize;

use super::rig::Rig;
use super::rig::RigPose;
use crate::math::Vec3;

/// One action as written in the actions file.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipFile {
    /// Length in seconds.
    pub duration: f32,
    #[serde(default = "default_true", rename = "loop")]
    pub looping: bool,
    /// Action that follows when a non-looping clip ends.
    #[serde(default)]
    pub then: Option<String>,
    /// Role name to `[time, [x, y, z]]` keys.
    #[serde(default)]
    pub tracks: BTreeMap<String, Vec<(f32, [f32; 3])>>,
    /// Displacement of the whole body over time, in model units.
    #[serde(default)]
    pub root: Vec<(f32, [f32; 3])>,
    /// Eye drawing to switch to at each time.
    #[serde(default)]
    pub eyes: Vec<(f32, String)>,
    /// Mouth drawing to switch to at each time.
    #[serde(default)]
    pub mouth: Vec<(f32, String)>,
    /// How the face changes the longer the character stays in this action:
    /// `[seconds in the action, eyes, mouth]`, in order. From each entry's
    /// time on, its drawings are worn until the next entry's; an empty name
    /// leaves that part of the face as it was. Unlike `eyes` and `mouth`,
    /// which follow the action's own clock and repeat with a loop, these
    /// count from when the action was entered and do not repeat: someone
    /// who has been thinking for ten seconds does not look as they did at one.
    #[serde(default)]
    pub linger: Vec<(f32, String, String)>,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Key {
    time: f32,
    value: Vec3,
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub duration: f32,
    pub looping: bool,
    pub then: Option<String>,
    /// Role index and its keys.
    tracks: Vec<(usize, Vec<Key>)>,
    root: Vec<Key>,
    eyes: Vec<(f32, String)>,
    mouth: Vec<(f32, String)>,
    linger: Vec<(f32, String, String)>,
}

impl Clip {
    /// Check an action against a rig and resolve its role names.
    pub fn from_file(name: &str, file: &ClipFile, rig: &Rig) -> Result<Self> {
        if file.duration.is_nan() || file.duration <= 0.0 {
            bail!("action {name} must have a positive duration");
        }
        let mut tracks = Vec::with_capacity(file.tracks.len());
        for (role, keys) in &file.tracks {
            let index = rig
                .role(role)
                .with_context(|| format!("action {name} animates unknown role {role:?}"))?;
            let keys = convert_keys(keys, file.duration)
                .with_context(|| format!("action {name}, role {role}"))?;
            tracks.push((index, keys));
        }
        let root = convert_keys(&file.root, file.duration)
            .with_context(|| format!("action {name}, root"))?;
        for (label, switches) in [("eyes", &file.eyes), ("mouth", &file.mouth)] {
            if switches.windows(2).any(|pair| pair[1].0 < pair[0].0) {
                bail!("action {name}: {label} times must not decrease");
            }
        }
        if file.linger.windows(2).any(|pair| pair[1].0 < pair[0].0) {
            bail!("action {name}: linger times must not decrease");
        }
        Ok(Self {
            duration: file.duration,
            looping: file.looping,
            then: file.then.clone(),
            tracks,
            root,
            eyes: file.eyes.clone(),
            mouth: file.mouth.clone(),
            linger: file.linger.clone(),
        })
    }

    /// Eye and mouth drawings for having been in this action `seconds`
    /// long, where it sets them.
    pub fn linger_at(&self, seconds: f32) -> (Option<&str>, Option<&str>) {
        let (mut eyes, mut mouth) = (None, None);
        for (from, stage_eyes, stage_mouth) in &self.linger {
            if *from > seconds {
                break;
            }
            if !stage_eyes.is_empty() {
                eyes = Some(stage_eyes.as_str());
            }
            if !stage_mouth.is_empty() {
                mouth = Some(stage_mouth.as_str());
            }
        }
        (eyes, mouth)
    }

    /// Bring a playback time into the clip: wrapped for loops, clamped otherwise.
    pub fn local_time(&self, time: f32) -> f32 {
        if self.looping {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration)
        }
    }

    /// Whether a non-looping clip has played through.
    pub fn finished(&self, time: f32) -> bool {
        !self.looping && time >= self.duration
    }

    /// Write the clip's values at `time` into `out`, scaled by `amplitude`.
    /// Roles the clip does not animate are left at zero.
    pub fn sample(&self, time: f32, amplitude: f32, out: &mut RigPose) {
        out.reset();
        let time = self.local_time(time);
        for (role, keys) in &self.tracks {
            out.rotations[*role] = sample_keys(keys, time, self.duration, self.looping) * amplitude;
        }
        if !self.root.is_empty() {
            out.root_offset =
                sample_keys(&self.root, time, self.duration, self.looping) * amplitude;
        }
    }

    /// Eye drawing the clip asks for at `time`, if it sets one.
    pub fn eyes_at(&self, time: f32) -> Option<&str> {
        switch_at(&self.eyes, self.local_time(time))
    }

    /// Mouth drawing the clip asks for at `time`, if it sets one.
    pub fn mouth_at(&self, time: f32) -> Option<&str> {
        switch_at(&self.mouth, self.local_time(time))
    }
}

fn convert_keys(keys: &[(f32, [f32; 3])], duration: f32) -> Result<Vec<Key>> {
    let mut out = Vec::with_capacity(keys.len());
    let mut previous = f32::NEG_INFINITY;
    for (time, value) in keys {
        if *time < 0.0 || *time > duration {
            bail!("key time {time} is outside 0..{duration}");
        }
        if *time <= previous {
            bail!("key times must increase; {time} follows {previous}");
        }
        previous = *time;
        out.push(Key {
            time: *time,
            value: Vec3::from_array(*value),
        });
    }
    Ok(out)
}

fn switch_at(switches: &[(f32, String)], time: f32) -> Option<&str> {
    switches
        .iter()
        .rev()
        .find(|(start, _)| *start <= time)
        .map(|(_, name)| name.as_str())
}

/// Value of a keyed track at `time`.
fn sample_keys(keys: &[Key], time: f32, duration: f32, looping: bool) -> Vec3 {
    match keys {
        [] => return Vec3::ZERO,
        [only] => return only.value,
        _ => {}
    }
    let count = keys.len();
    // Index of the last key at or before `time`, if any.
    let before = keys.iter().rposition(|key| key.time <= time);

    // Neighbouring keys by signed index. For loops, indices outside the list
    // wrap around with their times shifted by whole clip lengths.
    let key_at = |index: isize| -> Key {
        if looping {
            let wrapped = index.rem_euclid(count as isize) as usize;
            let laps = index.div_euclid(count as isize) as f32;
            Key {
                time: keys[wrapped].time + laps * duration,
                value: keys[wrapped].value,
            }
        } else {
            keys[index.clamp(0, count as isize - 1) as usize]
        }
    };

    let i1 = match before {
        Some(index) => index as isize,
        None if looping => -1,
        None => return keys[0].value,
    };
    if !looping && i1 as usize == count - 1 {
        return keys[count - 1].value;
    }
    let (k0, k1, k2, k3) = (key_at(i1 - 1), key_at(i1), key_at(i1 + 1), key_at(i1 + 2));
    let span = k2.time - k1.time;
    if span <= 0.0 {
        return k1.value;
    }
    let t = ((time - k1.time) / span).clamp(0.0, 1.0);

    // Catmull-Rom with tangents scaled for uneven key spacing.
    let tangent = |before: Key, after: Key| -> Vec3 {
        let dt = after.time - before.time;
        if dt > 0.0 {
            (after.value - before.value) * (span / dt)
        } else {
            Vec3::ZERO
        }
    };
    let m1 = tangent(k0, k2);
    let m2 = tangent(k1, k3);
    let t2 = t * t;
    let t3 = t2 * t;
    k1.value * (2.0 * t3 - 3.0 * t2 + 1.0)
        + m1 * (t3 - 2.0 * t2 + t)
        + k2.value * (-2.0 * t3 + 3.0 * t2)
        + m2 * (t3 - t2)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::glb::Model;
    use crate::glb::test_support::skinned_strip_glb;
    use crate::skeleton::Pose;

    fn rig() -> Rig {
        let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
        let roles = BTreeMap::from([
            ("hips".to_string(), "root".to_string()),
            ("head".to_string(), "tip".to_string()),
        ]);
        Rig::new(&model, &Pose::bind(&model), &roles).unwrap()
    }

    fn clip(json: &str) -> Clip {
        let file: ClipFile = serde_json::from_str(json).unwrap();
        Clip::from_file("test", &file, &rig()).unwrap()
    }

    fn head_x(clip: &Clip, time: f32) -> f32 {
        let rig = rig();
        let mut pose = RigPose::neutral(rig.role_count());
        clip.sample(time, /*amplitude*/ 1.0, &mut pose);
        pose.rotations[rig.role("head").unwrap()].x
    }

    fn near(actual: f32, expected: f32) -> bool {
        (actual - expected).abs() < 1e-4
    }

    #[test]
    fn passes_through_every_key() {
        let clip = clip(
            r#"{"duration": 4.0, "loop": false,
                "tracks": {"head": [[0.0, [0, 0, 0]], [1.0, [10, 0, 0]], [3.0, [-5, 0, 0]], [4.0, [0, 0, 0]]]}}"#,
        );

        for (time, expected) in [(0.0, 0.0), (1.0, 10.0), (3.0, -5.0), (4.0, 0.0)] {
            assert!(near(head_x(&clip, time), expected), "at {time}");
        }
        // Between keys the value lies between them and moves smoothly.
        let middle = head_x(&clip, 0.5);
        assert!(middle > 0.0 && middle < 10.0, "middle: {middle}");
    }

    #[test]
    fn non_looping_clip_holds_its_ends() {
        let clip = clip(
            r#"{"duration": 2.0, "loop": false,
                "tracks": {"head": [[0.5, [4, 0, 0]], [1.5, [8, 0, 0]]]}}"#,
        );

        assert!(near(head_x(&clip, 0.0), 4.0));
        assert!(near(head_x(&clip, 2.0), 8.0));
        assert!(near(head_x(&clip, 99.0), 8.0));
        assert!(clip.finished(2.0));
        assert!(!clip.finished(1.9));
    }

    #[test]
    fn looping_clip_wraps_smoothly_from_last_key_to_first() {
        let clip = clip(
            r#"{"duration": 4.0,
                "tracks": {"head": [[0.0, [0, 0, 0]], [1.0, [10, 0, 0]], [2.0, [0, 0, 0]], [3.0, [-10, 0, 0]]]}}"#,
        );

        // Same value one lap later.
        assert!(near(head_x(&clip, 0.5), head_x(&clip, 4.5)));
        // Between the last key (t = 3, -10) and the first again (t = 4, 0).
        let wrapping = head_x(&clip, 3.5);
        assert!(wrapping < 0.0 && wrapping > -10.0, "wrapping: {wrapping}");
        assert!(near(head_x(&clip, 4.0), 0.0));
        assert!(!clip.finished(100.0));
    }

    #[test]
    fn amplitude_scales_motion_and_unanimated_roles_stay_zero() {
        let clip = clip(
            r#"{"duration": 1.0, "loop": false,
                "tracks": {"head": [[0.0, [10, 0, 0]]]},
                "root": [[0.0, [0, 0.1, 0]]]}"#,
        );
        let rig = rig();
        let mut pose = RigPose::neutral(rig.role_count());

        clip.sample(0.0, /*amplitude*/ 0.5, &mut pose);

        assert_eq!(
            pose.rotations[rig.role("head").unwrap()],
            Vec3::new(5.0, 0.0, 0.0)
        );
        assert_eq!(pose.rotations[rig.role("hips").unwrap()], Vec3::ZERO);
        assert_eq!(pose.root_offset, Vec3::new(0.0, 0.05, 0.0));
    }

    #[test]
    fn face_drawings_switch_at_their_times() {
        let clip = clip(
            r#"{"duration": 2.0, "loop": false,
                "eyes": [[0.5, "closed"], [1.0, "open"]],
                "mouth": [[0.0, "smile"]]}"#,
        );

        assert_eq!(clip.eyes_at(0.2), None);
        assert_eq!(clip.eyes_at(0.5), Some("closed"));
        assert_eq!(clip.eyes_at(1.5), Some("open"));
        assert_eq!(clip.mouth_at(1.9), Some("smile"));
    }

    #[test]
    fn bad_actions_are_rejected_with_the_reason() {
        let check = |json: &str| {
            let file: ClipFile = serde_json::from_str(json).unwrap();
            format!("{:#}", Clip::from_file("wave", &file, &rig()).unwrap_err())
        };

        assert_eq!(
            check(r#"{"duration": 1.0, "tracks": {"tail": [[0.0, [0, 0, 0]]]}}"#),
            "action wave animates unknown role \"tail\""
        );
        assert_eq!(
            check(r#"{"duration": 1.0, "tracks": {"head": [[0.5, [0, 0, 0]], [0.5, [1, 0, 0]]]}}"#),
            "action wave, role head: key times must increase; 0.5 follows 0.5"
        );
        assert_eq!(
            check(r#"{"duration": 1.0, "tracks": {"head": [[2.0, [0, 0, 0]]]}}"#),
            "action wave, role head: key time 2 is outside 0..1"
        );
        assert_eq!(
            check(r#"{"duration": 0.0}"#),
            "action wave must have a positive duration"
        );
    }
}
