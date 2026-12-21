//! Build a friend's actions file by retargeting motion-capture recordings
//! onto its model.
//!
//! ```text
//! cargo run -p codex-friend-model3d --example import_motion -- \
//!     FRIEND.json MOTIONS.json [OUT_ACTIONS.json]
//! ```
//!
//! The actions are written to the file the friend file names unless another
//! is given. `MOTIONS.json` lists, per action, which recording to use and
//! how:
//!
//! ```json
//! {
//!   "sourceDir": "recordings",
//!   "fps": 30,
//!   "fingerCurl": 25,
//!   "actions": {
//!     "idle": {"file": "140_06.bvh", "start": 2.0, "end": 12.0},
//!     "greeting": {"file": "141_16.bvh", "loop": false, "then": "idle",
//!                  "mouth": [[0.2, "smile"]]}
//!   }
//! }
//! ```
//!
//! An action may carry corrections made by hand, each keyed in seconds from
//! the action's start and eased between keys:
//!
//! ```json
//! "edits": {
//!   "turn": {"head": [[0.8, [0, 0, 0]], [1.4, [-12, 0, 0]]]},
//!   "hand_r": [[0.0, [-0.08, 0.02, 0.0]]],
//!   "hips": [[0.0, [0, -0.01, 0]]]
//! }
//! ```
//!
//! `turn` adds a rotation vector in degrees to a role (+x tips it forward,
//! +y turns it to the character's left, +z rolls it toward the character's
//! right); `hand_l`/`hand_r` shift a wrist and `hips` the hips, in model
//! units (x to the character's left, y up, z forward); `elbow_l`/`elbow_r`
//! pull an elbow that way round the arm, the hand staying put.
//!
//! Recordings may be BVH files (CMU joint names) or Collada `.dae` files
//! exported by Mixamo. Paths are relative to the motions file. `fingerCurl`
//! bends the fingers by that many degrees in every action, since body
//! recordings carry no finger motion and straight fingers look stiff.
//!
//! The model is taken to stand upright along +Y, facing +Z, with its left
//! toward +X.

use std::collections::BTreeMap;
use std::path::Path;
use std::path::PathBuf;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use codex_friend_model3d::Character;
use codex_friend_model3d::anim::body::BodyShape;
use codex_friend_model3d::anim::bvh::Bvh;
use codex_friend_model3d::anim::clip::ClipFile;
use codex_friend_model3d::anim::collada;
use codex_friend_model3d::anim::retarget::CMU_SOURCES;
use codex_friend_model3d::anim::retarget::Edits;
use codex_friend_model3d::anim::retarget::Keys;
use codex_friend_model3d::anim::retarget::MIXAMO_SOURCES;
use codex_friend_model3d::anim::retarget::POSITION_PRECISION;
use codex_friend_model3d::anim::retarget::RetargetOptions;
use codex_friend_model3d::anim::retarget::RoleSource;
use codex_friend_model3d::anim::retarget::retarget;
use codex_friend_model3d::anim::transition::BlendRules;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Motions {
    source_dir: String,
    /// A recording of the same skeleton standing in its rest pose, for
    /// skeletons whose files do not carry one (Mixamo exports without a mesh).
    rest_pose: Option<String>,
    #[serde(default = "default_fps")]
    fps: f32,
    #[serde(default)]
    finger_curl: f32,
    /// Defaults for every action; an action may override them.
    stance_width: Option<f32>,
    knee_bend: Option<f32>,
    hip_sway: Option<f32>,
    plant_feet: Option<f32>,
    hand_placement: Option<f32>,
    face_front: Option<f32>,
    /// Rules set by hand for changes between actions, keyed `"from>to"`
    /// (`*` for any); copied into the actions file. Changes without one
    /// follow the rules the animation engine works out.
    #[serde(default)]
    blends: BlendRules,
    actions: BTreeMap<String, Motion>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Motion {
    file: String,
    #[serde(default)]
    start: f32,
    end: Option<f32>,
    #[serde(default = "default_true", rename = "loop")]
    looping: bool,
    loop_blend: Option<f32>,
    /// Speed the recording is played at; below 1 stretches it.
    rate: Option<f32>,
    then: Option<String>,
    sway_limit: Option<f32>,
    face_front: Option<f32>,
    stance_width: Option<f32>,
    knee_bend: Option<f32>,
    hip_sway: Option<f32>,
    plant_feet: Option<f32>,
    hand_placement: Option<f32>,
    #[serde(default)]
    eyes: Vec<(f32, String)>,
    #[serde(default)]
    mouth: Vec<(f32, String)>,
    /// How the face changes the longer the action is stayed in:
    /// `[seconds, eyes, mouth]`; see `ClipFile::linger`.
    #[serde(default)]
    linger: Vec<(f32, String, String)>,
    /// Corrections made by hand, keyed in seconds from the action's start.
    #[serde(default)]
    edits: MotionEdits,
}

/// See `Edits` in the retargeting module for what each correction does.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct MotionEdits {
    turn: BTreeMap<String, Keys>,
    hand_l: Keys,
    hand_r: Keys,
    elbow_l: Keys,
    elbow_r: Keys,
    hips: Keys,
}

fn default_fps() -> f32 {
    30.0
}

fn default_true() -> bool {
    true
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (friend_path, motions_path, out_path) = match args.as_slice() {
        [friend, motions] => (friend, motions, None),
        [friend, motions, out] => (friend, motions, Some(out)),
        _ => bail!("usage: import_motion FRIEND.json MOTIONS.json [OUT_ACTIONS.json]"),
    };
    let character = Character::load(Path::new(friend_path))?;
    let motions_path = Path::new(motions_path);
    let motions: Motions = serde_json::from_str(
        &std::fs::read_to_string(motions_path)
            .with_context(|| format!("read {}", motions_path.display()))?,
    )
    .with_context(|| format!("parse {}", motions_path.display()))?;
    let source_dir = motions_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(&motions.source_dir);
    let rest = character.rest_pose();
    // What swings by itself is no obstacle to a hand; everything else the
    // trunk, head and legs carry is.
    let swinging: Vec<String> = character
        .config
        .motion
        .springs
        .iter()
        .flat_map(|chain| chain.joints.iter().cloned())
        .collect();
    let rig = &character.config.model.rig;
    let body = BodyShape::fit(&character.model, &rest, rig, &swinging);
    let reference = match &motions.rest_pose {
        Some(file) => Some(read_recording(&source_dir.join(file))?.0),
        None => None,
    };

    let mut actions: BTreeMap<String, ClipFile> = BTreeMap::new();
    for (name, motion) in &motions.actions {
        let path = source_dir.join(&motion.file);
        let (mut bvh, sources) = read_recording(&path)?;
        if let Some(reference) = &reference {
            bvh.set_rest_from(reference, 0);
        }
        let defaults = RetargetOptions::default();
        let options = RetargetOptions {
            start: motion.start,
            end: motion.end,
            fps: motions.fps,
            rate: motion.rate.unwrap_or(defaults.rate),
            looping: motion.looping,
            loop_blend: motion.loop_blend.unwrap_or(defaults.loop_blend),
            then: motion.then.clone(),
            sway_limit: motion.sway_limit,
            smoothing_passes: defaults.smoothing_passes,
            face_front: motion
                .face_front
                .or(motions.face_front)
                .unwrap_or(defaults.face_front),
            stance_width: motion
                .stance_width
                .or(motions.stance_width)
                .unwrap_or(defaults.stance_width),
            knee_bend: motion
                .knee_bend
                .or(motions.knee_bend)
                .unwrap_or(defaults.knee_bend),
            hip_sway: motion
                .hip_sway
                .or(motions.hip_sway)
                .unwrap_or(defaults.hip_sway),
            plant_feet: motion.plant_feet.or(motions.plant_feet),
            hand_placement: motion
                .hand_placement
                .or(motions.hand_placement)
                .unwrap_or(defaults.hand_placement),
            body: Some(body.clone()),
            edits: Edits {
                turn: motion.edits.turn.clone(),
                hand_l: motion.edits.hand_l.clone(),
                hand_r: motion.edits.hand_r.clone(),
                elbow_l: motion.edits.elbow_l.clone(),
                elbow_r: motion.edits.elbow_r.clone(),
                hips: motion.edits.hips.clone(),
            },
        };
        let mut clip = retarget(&bvh, sources, &character.model, &rest, rig, &options)
            .with_context(|| format!("retarget action {name} from {}", motion.file))?;
        clip.eyes.clone_from(&motion.eyes);
        clip.mouth.clone_from(&motion.mouth);
        clip.linger.clone_from(&motion.linger);
        if motions.finger_curl != 0.0 {
            add_finger_curl(&mut clip, &character, motions.finger_curl);
        }
        eprintln!(
            "{name}: {} ({:.1} s recorded) -> {:.2} s, {} tracks",
            motion.file,
            bvh.duration(),
            clip.duration,
            clip.tracks.len()
        );
        actions.insert(name.clone(), clip);
    }

    let out_path = out_path.map_or_else(|| character.actions_path(), PathBuf::from);
    for key in motions.blends.keys() {
        let known = |name: &str| name == "*" || actions.contains_key(name);
        match key.split_once('>') {
            Some((from, to)) if known(from) && known(to) => {}
            _ => bail!("blend rule {key:?} must be \"from>to\" naming actions or *"),
        }
    }
    // Positions are written as finely as they were worked out.
    let position_decimals = (-(character.model.height * POSITION_PRECISION).log10())
        .ceil()
        .max(0.0) as usize;
    let json = to_json(&actions, &motions.blends, position_decimals)?;
    std::fs::write(&out_path, json).with_context(|| format!("write {}", out_path.display()))?;
    eprintln!("wrote {} actions to {}", actions.len(), out_path.display());
    Ok(())
}

/// Read a recording; the file type decides both the reader and which
/// skeleton's joint names to expect.
fn read_recording(path: &Path) -> Result<(Bvh, &'static [RoleSource])> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let is_collada = path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("dae"));
    let (recording, sources) = if is_collada {
        (collada::parse(&text), MIXAMO_SOURCES)
    } else {
        (Bvh::parse(&text), CMU_SOURCES)
    };
    Ok((
        recording.with_context(|| format!("parse {}", path.display()))?,
        sources,
    ))
}

/// Hold every finger joint the rig has in a relaxed curl toward the palm.
fn add_finger_curl(clip: &mut ClipFile, character: &Character, degrees: f32) {
    for role in character.config.model.rig.keys() {
        let Some((finger, side)) = role
            .rsplit_once('_')
            .filter(|(finger, _)| !clip.tracks.contains_key(role) && finger.contains('_'))
        else {
            continue;
        };
        // Outer fingers curl a little more, as a resting hand does.
        let amount = match finger.split('_').next() {
            Some("index") => degrees * 0.8,
            Some("middle") => degrees,
            Some("ring") => degrees * 1.15,
            Some("pinky") => degrees * 1.3,
            _ => continue,
        };
        // Fingers curl toward the body in the rest pose: about +Z on the
        // right hand, -Z on the left.
        let sign = if side == "r" { 1.0 } else { -1.0 };
        clip.tracks
            .insert(role.clone(), vec![(0.0, [0.0, 0.0, amount * sign])]);
    }
}

/// Write the actions as JSON with one line per track, which keeps the file
/// both diffable and far smaller than fully indented output.
fn to_json(
    actions: &BTreeMap<String, ClipFile>,
    blends: &BlendRules,
    position_decimals: usize,
) -> Result<String> {
    /// Keys whose values are written to `decimals` places.
    fn keys(values: &[(f32, [f32; 3])], decimals: usize) -> String {
        let parts: Vec<String> = values
            .iter()
            .map(|(time, value)| {
                format!(
                    "[{},[{},{},{}]]",
                    trim(*time),
                    places(value[0], decimals),
                    places(value[1], decimals),
                    places(value[2], decimals)
                )
            })
            .collect();
        format!("[{}]", parts.join(","))
    }
    fn switches(values: &[(f32, String)]) -> String {
        let parts: Vec<String> = values
            .iter()
            .map(|(time, name)| format!("[{},{name:?}]", trim(*time)))
            .collect();
        format!("[{}]", parts.join(","))
    }
    fn trim(value: f32) -> String {
        places(value, 4)
    }
    fn places(value: f32, decimals: usize) -> String {
        let text = format!("{value:.decimals$}");
        let text = if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.')
        } else {
            text.as_str()
        };
        if text.is_empty() || text == "-" || text == "-0" {
            "0".to_string()
        } else {
            text.to_string()
        }
    }

    let mut out = String::from("{\n  \"actions\": {\n");
    for (action_index, (name, clip)) in actions.iter().enumerate() {
        out.push_str(&format!("    {name:?}: {{\n"));
        out.push_str(&format!("      \"duration\": {},\n", trim(clip.duration)));
        out.push_str(&format!("      \"loop\": {},\n", clip.looping));
        if let Some(then) = &clip.then {
            out.push_str(&format!("      \"then\": {then:?},\n"));
        }
        if !clip.eyes.is_empty() {
            out.push_str(&format!("      \"eyes\": {},\n", switches(&clip.eyes)));
        }
        if !clip.mouth.is_empty() {
            out.push_str(&format!("      \"mouth\": {},\n", switches(&clip.mouth)));
        }
        if !clip.linger.is_empty() {
            let stages: Vec<String> = clip
                .linger
                .iter()
                .map(|(seconds, eyes, mouth)| format!("[{},{eyes:?},{mouth:?}]", trim(*seconds)))
                .collect();
            out.push_str(&format!("      \"linger\": [{}],\n", stages.join(",")));
        }
        if !clip.root.is_empty() {
            out.push_str(&format!(
                "      \"root\": {},\n",
                keys(&clip.root, position_decimals)
            ));
        }
        out.push_str("      \"tracks\": {\n");
        for (track_index, (role, values)) in clip.tracks.iter().enumerate() {
            let comma = if track_index + 1 < clip.tracks.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!("        {role:?}: {}{comma}\n", keys(values, 4)));
        }
        out.push_str("      }\n");
        let comma = if action_index + 1 < actions.len() {
            ","
        } else {
            ""
        };
        out.push_str(&format!("    }}{comma}\n"));
    }
    out.push_str("  }");
    if !blends.is_empty() {
        out.push_str(",\n  \"blends\": ");
        out.push_str(&serde_json::to_string(blends).context("write blend rules")?);
    }
    out.push_str("\n}\n");
    Ok(out)
}
