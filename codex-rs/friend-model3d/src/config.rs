//! A character's settings, as written in a friend file.
//!
//! A friend file describes one character completely, and nothing about a
//! character is decided anywhere else: this crate holds no name, colour,
//! drawing or action of any particular one. Two of the file's keys are read
//! here. `model` says which mesh to load and how it is shaded, framed and
//! rigged. `motion` says which actions the character has, which of them each
//! situation plays, the face that goes with each feeling, and the parts that
//! move by themselves. Whatever else the file holds belongs to the program
//! showing the character and is passed over.
//!
//! Material settings follow the MToon 1.0 shading model
//! (`VRMC_materials_mtoon`), the published toon-shading specification used by
//! VRM avatars. Field names mirror the specification's, minus the `Factor`
//! suffix. Colours are written sRGB-encoded, as in an image editor. Lengths
//! and positions are in the model's own units.

use std::collections::BTreeMap;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde::Deserialize;

use crate::anim::cloth::ClothDef;
use crate::anim::director::Situation;
use crate::anim::spring::SpringChain;

/// The parts of a friend file that describe the character itself.
#[derive(Clone, Debug, Deserialize)]
pub struct CharacterConfig {
    pub model: ModelConfig,
    pub motion: MotionConfig,
}

impl CharacterConfig {
    pub fn from_json(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json).context("parse friend file")?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        let framing = &self.model.framing;
        if framing.height <= 0.0 || framing.aspect <= 0.0 {
            bail!("framing must have a positive height and aspect");
        }
        if let Some(face) = &self.model.face {
            face.validate()?;
        }
        if self.model.skin.is_some()
            && self
                .model
                .face
                .as_ref()
                .is_none_or(|face| face.skin_sample.is_none())
        {
            bail!("skin shading needs face.skinSample to say what colour skin is");
        }
        let face = self.model.face.as_ref();
        let check = |what: &str, eyes: Option<&String>, mouth: Option<&String>| -> Result<()> {
            for (part, name) in [("eyes", eyes), ("mouth", mouth)] {
                let Some(name) = name else {
                    continue;
                };
                let known = face.is_some_and(|face| {
                    let patch = if part == "eyes" {
                        &face.eyes
                    } else {
                        &face.mouth
                    };
                    patch.cells.contains_key(name)
                });
                if !known {
                    bail!("{what} wears {part} {name:?}, which the face does not define");
                }
            }
            Ok(())
        };
        for (situation, staging) in &self.motion.situations {
            check(
                &format!("situation {}", situation.name()),
                staging.eyes.as_ref(),
                staging.mouth.as_ref(),
            )?;
        }
        for (name, emotion) in &self.motion.emotions {
            if name.is_empty() {
                bail!("an emotion needs a name");
            }
            check(
                &format!("emotion {name}"),
                emotion.eyes.as_ref(),
                emotion.mouth.as_ref(),
            )?;
            if let Some(strong) = &emotion.strong {
                check(
                    &format!("emotion {name}, when strong,"),
                    strong.eyes.as_ref(),
                    strong.mouth.as_ref(),
                )?;
            }
        }
        if self.motion.emotions.len() > usize::from(u16::MAX) {
            bail!("too many emotions");
        }
        Ok(())
    }
}

/// The mesh and how it is drawn.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ModelConfig {
    /// Path to the `.glb` file, relative to the friend file.
    pub file: String,
    /// The view the character is drawn in.
    pub framing: Framing,
    #[serde(default)]
    pub light: Light,
    /// Shading used for materials that have no entry in `materials`.
    #[serde(default)]
    pub default_material: MaterialStyle,
    /// Shading by material name. A setting left out of an entry takes the
    /// built-in default, not the one in `defaultMaterial`.
    #[serde(default)]
    pub materials: BTreeMap<String, MaterialStyle>,
    pub head: Option<Head>,
    pub face: Option<Face>,
    /// Shadow that one material drops onto another, such as a fringe onto the face.
    pub cast_shadow: Option<CastShadow>,
    /// Shadows that any part drops onto parts further from the camera: the chin
    /// onto the neck, a sleeve onto the body, an arm across the chest.
    pub self_shadow: Option<SelfShadow>,
    /// Shade colour for bare skin wherever it appears, including on materials
    /// that also cover clothing.
    pub skin: Option<SkinShade>,
    /// Rotations that take the model from the pose it was built in to the
    /// pose it rests in, applied in order.
    #[serde(default)]
    pub rest_pose: Vec<JointRotation>,
    /// Body-part roles (`head`, `upper_arm_l`, ...) to joint names, for animation.
    #[serde(default)]
    pub rig: BTreeMap<String, String>,
}

impl ModelConfig {
    pub(crate) fn material_style(&self, name: &str) -> &MaterialStyle {
        self.materials.get(name).unwrap_or(&self.default_material)
    }
}

/// What the character does, and what moves by itself.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct MotionConfig {
    /// File of the character's actions, relative to the friend file. Actions
    /// are fitted to one body, so every character has its own.
    pub actions: String,
    /// What each situation plays and the face worn in it when no emotion is
    /// shown. A situation left out plays the action of its own name if there
    /// is one, and otherwise what `idle` plays.
    #[serde(default)]
    pub situations: BTreeMap<Situation, Staging>,
    /// The feelings the character can show, by name, and how each looks.
    #[serde(default)]
    pub emotions: BTreeMap<String, EmotionConfig>,
    /// How much the head turns to the viewer, from 0 (the action alone
    /// decides where the character looks) to 1 (always at the viewer).
    #[serde(default = "default_eye_contact")]
    pub eye_contact: f32,
    /// Chains of joints that swing by themselves, such as hair.
    #[serde(default)]
    pub springs: Vec<SpringChain>,
    /// Garments simulated as fabric.
    #[serde(default)]
    pub cloth: Vec<ClothDef>,
}

fn default_eye_contact() -> f32 {
    0.9
}

impl MotionConfig {
    /// The emotion called `name`, if the character has one.
    pub fn emotion(&self, name: &str) -> Option<EmotionId> {
        self.emotions
            .keys()
            .position(|known| known == name)
            .map(|index| EmotionId(index as u16))
    }

    /// The names of the character's emotions, in the order of their ids.
    pub fn emotion_names(&self) -> impl Iterator<Item = &str> {
        self.emotions.keys().map(String::as_str)
    }

    pub(crate) fn emotion_config(&self, id: EmotionId) -> Option<&EmotionConfig> {
        self.emotions.values().nth(usize::from(id.0))
    }
}

/// One of a character's emotions: its place among the names in the friend file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmotionId(u16);

/// What a situation plays.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase", default)]
pub struct Staging {
    /// Action played. By default, the action with the situation's own name.
    pub action: Option<String>,
    /// Action played instead while the character is speaking.
    pub while_speaking: Option<String>,
    /// Drawings worn when no emotion is shown. By default, the face's own.
    pub eyes: Option<String>,
    pub mouth: Option<String>,
}

/// How one emotion looks.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase", default)]
pub struct EmotionConfig {
    pub eyes: Option<String>,
    pub mouth: Option<String>,
    /// Drawings worn instead when the emotion is strong.
    pub strong: Option<Expression>,
    /// How much faster actions play at full intensity: 0.2 is a fifth
    /// faster, a negative value slower.
    pub speed: f32,
    /// How much broader actions are at full intensity, likewise.
    pub amplitude: f32,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Expression {
    pub eyes: Option<String>,
    pub mouth: Option<String>,
}

/// Key light plus a uniform ambient term.
///
/// The direction points from the character toward the light and is given
/// relative to the camera (x right, y up, z toward the viewer), the way
/// character viewers light avatars, so the side facing the viewer is never
/// entirely in shade.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Light {
    pub direction: [f32; 3],
    pub intensity: f32,
    /// Light that reaches every surface regardless of direction.
    pub ambient: f32,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            direction: [-0.5, 0.45, 0.75],
            intensity: 0.92,
            ambient: 0.08,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "camelCase", default)]
pub struct MaterialStyle {
    /// Multiplied with the texture to give the colour in shade (MToon
    /// `shadeColorFactor`, with the base texture as the shade texture).
    pub shade_color: [f32; 3],
    /// Saturation applied to the shade colour: above 1 makes shadows richer
    /// rather than greyer (the shadow colour control of NiloToon and lilToon).
    pub shade_saturation: f32,
    /// Moves the lit/shade boundary: positive values light more of the surface
    /// (MToon `shadingShiftFactor`).
    pub shading_shift: f32,
    /// Sharpness of the boundary: 1 is a hard edge, 0 is smooth diffuse shading
    /// (MToon `shadingToonyFactor`).
    pub shading_toony: f32,
    /// Colour of the deeper second shade, multiplied with the texture (Unity
    /// Toon Shader's 2nd shade colour). Only used when `shade2Step` is above -1.
    pub shade2_color: [f32; 3],
    /// Light angle (cosine) below which the second shade replaces the first.
    /// -1 disables the second shade.
    pub shade2_step: f32,
    /// Least amount of light the surface ever shows, from 0 to 1. The NiloToon
    /// example shader holds faces at 0.5 so they never fall fully into shade.
    pub min_light: f32,
    /// Colour added in a thin band just inside silhouette edges on the lit side.
    pub rim_color: [f32; 3],
    /// Width of that band as a fraction of the frame height. It is measured on
    /// screen, so it stays the same width wherever it appears.
    pub rim_width: f32,
    /// 0 makes the rim glow on its own; 1 scales it by the light it receives
    /// (MToon `rimLightingMixFactor`).
    pub rim_lighting_mix: f32,
    /// Outline thickness as a fraction of the frame height (MToon
    /// `screenCoordinates` width mode). 0 draws no outline.
    pub outline_width: f32,
    pub outline_color: [f32; 3],
    /// 0 uses the outline colour as is; 1 multiplies it by the lit surface
    /// colour (MToon `outlineLightingMixFactor`).
    pub outline_lighting_mix: f32,
    /// Saturation applied to the finished outline colour, so lines read as a
    /// deeper version of the surface they surround rather than as grey or black.
    pub outline_saturation: f32,
    /// Pushes the outline away from the camera so that it only shows at the
    /// silhouette. Used on faces to hide lines around the nose.
    pub outline_z_offset: f32,
    pub double_sided: bool,
    /// 0 keeps the mesh normals; 1 replaces them with directions from the head
    /// centre, which gives faces and hair one clean shadow edge.
    pub sphere_normals: f32,
}

impl Default for MaterialStyle {
    fn default() -> Self {
        Self {
            shade_color: [0.75, 0.75, 0.75],
            shade_saturation: 1.0,
            shading_shift: 0.0,
            shading_toony: 0.9,
            shade2_color: [0.55, 0.55, 0.55],
            shade2_step: -1.0,
            min_light: 0.0,
            rim_color: [0.0, 0.0, 0.0],
            rim_width: 0.006,
            rim_lighting_mix: 1.0,
            outline_width: 0.0035,
            outline_color: [0.3, 0.3, 0.3],
            outline_lighting_mix: 1.0,
            outline_saturation: 1.0,
            outline_z_offset: 0.0,
            double_sided: false,
            sphere_normals: 0.0,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Head {
    pub joint: String,
    /// Centre of the head in bind-pose model space.
    pub center: [f32; 3],
}

/// A face drawn from a sheet of eye and mouth drawings in a texture.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Face {
    /// Material whose texture holds the eye and mouth drawings.
    pub material: String,
    /// Size of one drawing cell in texture coordinates.
    pub cell: [f32; 2],
    pub eyes: FacePatch,
    pub mouth: FacePatch,
    /// The eye drawings of a blink. Left out, the character does not blink.
    pub blink: Option<Blink>,
    /// Eye drawings in which the eyes are already shut: no blink is played
    /// over them.
    #[serde(default)]
    pub shut_eyes: Vec<String>,
    /// Mouth drawings for speech, as `[loudness, drawing]` from quietest to
    /// loudest: each is worn while speech is at least that loud, from 0 to 1.
    /// Left out, the mouth does not move with speech.
    #[serde(default)]
    pub speech: Vec<(f32, String)>,
    /// A point of the face texture that is plain skin, in texture coordinates.
    pub skin_sample: Option<[f32; 2]>,
    /// Lets the eye and eyebrow line art show through hair that hangs in front
    /// of it, as hand-drawn animation does.
    pub eyes_through: Option<EyesThrough>,
}

impl Face {
    fn validate(&self) -> Result<()> {
        if self.cell[0] <= 0.0 || self.cell[1] <= 0.0 {
            bail!("face cell size must be positive");
        }
        self.eyes.validate("eyes")?;
        self.mouth.validate("mouth")?;
        let eyes = |name: &String, what: &str| -> Result<()> {
            if !self.eyes.cells.contains_key(name) {
                bail!("{what} names eyes {name:?}, which the face does not define");
            }
            Ok(())
        };
        if let Some(blink) = &self.blink {
            eyes(&blink.closed, "blink")?;
            if let Some(half) = &blink.half {
                eyes(half, "blink")?;
            }
        }
        for name in &self.shut_eyes {
            eyes(name, "shutEyes")?;
        }
        let mut quieter = f32::NEG_INFINITY;
        for (loudness, name) in &self.speech {
            if !self.mouth.cells.contains_key(name) {
                bail!("speech names mouth {name:?}, which the face does not define");
            }
            if *loudness <= quieter {
                bail!("speech mouths must go from quietest to loudest");
            }
            quieter = *loudness;
        }
        Ok(())
    }
}

/// The drawings a blink passes through.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Blink {
    /// Shown on the way to closed and back, if the face has such a drawing.
    pub half: Option<String>,
    pub closed: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EyesThrough {
    /// Material the eyes show through.
    pub material: String,
    /// How strongly they show, from 0 to 1.
    pub opacity: f32,
}

/// A piece of face geometry whose texture coordinates can be shifted to show another drawing.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FacePatch {
    /// Texture rectangle `[u0, v0, u1, v1]` the patch occupies in the model file.
    pub rect: [f32; 4],
    /// Named drawings as `[column, row]` offsets, in cells, from the patch's own cell.
    pub cells: BTreeMap<String, [i32; 2]>,
    pub default: String,
}

impl FacePatch {
    fn validate(&self, label: &str) -> Result<()> {
        if self.rect[0] >= self.rect[2] || self.rect[1] >= self.rect[3] {
            bail!("face {label} rectangle is empty");
        }
        if !self.cells.contains_key(&self.default) {
            bail!(
                "face {label} default cell {:?} is not defined",
                self.default
            );
        }
        Ok(())
    }

    /// Cell offset for a named drawing, falling back to the default drawing.
    pub(crate) fn cell(&self, name: &str) -> [i32; 2] {
        self.cells
            .get(name)
            .or_else(|| self.cells.get(&self.default))
            .copied()
            .unwrap_or([0, 0])
    }

    pub(crate) fn contains(&self, u: f32, v: f32) -> bool {
        u >= self.rect[0] && u <= self.rect[2] && v >= self.rect[1] && v <= self.rect[3]
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CastShadow {
    /// Material that casts the shadow.
    pub caster: String,
    /// Material that receives it.
    pub receiver: String,
    /// How far the shadow falls from its caster.
    pub offset: f32,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelfShadow {
    /// How far a shadow falls from the part casting it.
    pub offset: f32,
    /// How much nearer the casting part must be. Keeps a rounded surface from
    /// shadowing itself.
    pub gap: f32,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct SkinShade {
    /// Multiplied with the texture to give skin's colour in shade.
    pub shade_color: [f32; 3],
    pub shade_saturation: f32,
    /// How far a texture colour may differ from the face's skin colour and
    /// still count as skin, from 0 to 1.
    pub tolerance: f32,
}

/// One step of the resting pose: rotate a joint about a model-space axis.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointRotation {
    pub joint: String,
    pub axis: [f32; 3],
    pub degrees: f32,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Framing {
    /// Point the camera looks at, in model space.
    pub center: [f32; 3],
    /// Height of the model space covered by the frame.
    pub height: f32,
    /// Frame width divided by height.
    pub aspect: f32,
    /// How far above the target the camera sits, as a downward viewing angle
    /// in degrees. A camera level with the middle of a standing figure looks
    /// up at the face; a few degrees of pitch puts it near eye level.
    #[serde(default)]
    pub pitch: f32,
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// A friend file with `model` and `motion` filled in from the pieces given.
    fn friend_file(model: &str, motion: &str) -> String {
        format!(
            r#"{{
                "displayName": "Someone",
                "model": {{
                    "file": "model.glb",
                    "framing": {{"center": [0, 1, 0], "height": 2.0, "aspect": 0.5}}
                    {model}
                }},
                "motion": {{"actions": "actions.json" {motion}}}
            }}"#
        )
    }

    const FACE: &str = r#", "face": {
        "material": "Face",
        "cell": [0.25, 0.125],
        "eyes": {"rect": [0, 0, 0.25, 0.125], "cells": {"open": [0, 0], "shut": [1, 0]}, "default": "open"},
        "mouth": {"rect": [0, 0.5, 0.25, 0.625], "cells": {"closed": [0, 0], "open": [1, 0]}, "default": "closed"}
        EXTRA
    }"#;

    fn face(extra: &str) -> String {
        FACE.replace("EXTRA", extra)
    }

    #[test]
    fn a_file_with_only_what_is_required_uses_defaults_and_passes_other_keys_over() {
        let config = CharacterConfig::from_json(&friend_file("", "")).unwrap();

        assert_eq!(config.model.file, "model.glb");
        assert_eq!(config.motion.actions, "actions.json");
        assert_eq!(
            *config.model.material_style("Anything"),
            MaterialStyle::default()
        );
        assert!(config.model.face.is_none());
        assert!(config.model.rest_pose.is_empty());
        assert!(config.motion.emotions.is_empty());
        assert_eq!(config.motion.eye_contact, 0.9);
    }

    #[test]
    fn default_material_matches_mtoon_defaults_where_it_follows_them() {
        let style = MaterialStyle::default();

        assert_eq!(style.shading_shift, 0.0);
        assert_eq!(style.shading_toony, 0.9);
        assert_eq!(style.rim_color, [0.0, 0.0, 0.0]);
        assert_eq!(style.rim_lighting_mix, 1.0);
        assert_eq!(style.outline_lighting_mix, 1.0);
        assert!(!style.double_sided);
    }

    #[test]
    fn material_override_keeps_unspecified_defaults() {
        let config = CharacterConfig::from_json(&friend_file(
            r#", "materials": {"Face": {"sphereNormals": 1.0, "doubleSided": true}}"#,
            "",
        ))
        .unwrap();

        let face = config.model.material_style("Face");
        assert_eq!(face.sphere_normals, 1.0);
        assert!(face.double_sided);
        assert_eq!(face.shade_color, MaterialStyle::default().shade_color);
    }

    #[test]
    fn face_patch_falls_back_to_default_cell() {
        let patch = FacePatch {
            rect: [0.0, 0.0, 0.25, 0.125],
            cells: BTreeMap::from([("open".to_string(), [0, 0]), ("closed".to_string(), [2, 0])]),
            default: "open".to_string(),
        };

        assert_eq!(patch.cell("closed"), [2, 0]);
        assert_eq!(patch.cell("no-such-drawing"), [0, 0]);
        assert!(patch.contains(0.1, 0.1));
        assert!(!patch.contains(0.3, 0.1));
    }

    #[test]
    fn rejects_unknown_fields_and_missing_default_cell() {
        let unknown = CharacterConfig::from_json(&friend_file(r#", "colour": 1"#, "")).unwrap_err();
        assert!(format!("{unknown:#}").contains("unknown field `colour`"));

        let missing = CharacterConfig::from_json(
            &friend_file(&face(""), "").replace(r#""default": "open""#, r#""default": "wide""#),
        )
        .unwrap_err();
        assert_eq!(
            missing.to_string(),
            "face eyes default cell \"wide\" is not defined"
        );
    }

    #[test]
    fn emotions_are_the_characters_own_and_numbered_in_name_order() {
        let config = CharacterConfig::from_json(&friend_file(
            &face(""),
            r#", "emotions": {
                "smug": {"eyes": "shut", "strong": {"mouth": "open"}, "speed": 0.1},
                "bored": {}
            }"#,
        ))
        .unwrap();

        assert_eq!(
            config.motion.emotion_names().collect::<Vec<_>>(),
            ["bored", "smug"]
        );
        let smug = config.motion.emotion("smug").unwrap();
        assert_eq!(
            config.motion.emotion_config(smug).unwrap().eyes.as_deref(),
            Some("shut")
        );
        assert_eq!(config.motion.emotion("happy"), None);
    }

    #[test]
    fn every_drawing_a_file_names_must_be_one_the_face_has() {
        let error = |model: &str, motion: &str| {
            CharacterConfig::from_json(&friend_file(model, motion))
                .unwrap_err()
                .to_string()
        };

        assert_eq!(
            error(&face(""), r#", "emotions": {"smug": {"eyes": "smirk"}}"#),
            "emotion smug wears eyes \"smirk\", which the face does not define"
        );
        assert_eq!(
            error(
                &face(""),
                r#", "situations": {"success": {"mouth": "grin"}}"#
            ),
            "situation success wears mouth \"grin\", which the face does not define"
        );
        assert_eq!(
            error("", r#", "emotions": {"smug": {"eyes": "shut"}}"#),
            "emotion smug wears eyes \"shut\", which the face does not define"
        );
        assert_eq!(
            error(&face(r#", "blink": {"closed": "closed"}"#), ""),
            "blink names eyes \"closed\", which the face does not define"
        );
        assert_eq!(
            error(&face(r#", "speech": [[0.5, "open"], [0.2, "open"]]"#), ""),
            "speech mouths must go from quietest to loudest"
        );
    }

    #[test]
    fn a_situation_that_is_not_one_is_refused() {
        let unknown = CharacterConfig::from_json(&friend_file(
            "",
            r#", "situations": {"dancing": {"action": "dance"}}"#,
        ))
        .unwrap_err();

        assert!(
            format!("{unknown:#}").contains("unknown variant `dancing`"),
            "{unknown:#}"
        );
    }

    #[test]
    fn skin_shading_needs_a_sample_of_skin() {
        let skin =
            r#", "skin": {"shadeColor": [1, 0.8, 0.8], "shadeSaturation": 1.2, "tolerance": 0.1}"#;

        let without = CharacterConfig::from_json(&friend_file(&format!("{}{skin}", face("")), ""))
            .unwrap_err();
        assert_eq!(
            without.to_string(),
            "skin shading needs face.skinSample to say what colour skin is"
        );
        let with_sample = format!("{}{skin}", face(r#", "skinSample": [0.01, 0.06]"#));
        assert!(CharacterConfig::from_json(&friend_file(&with_sample, "")).is_ok());
    }
}
