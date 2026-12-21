use pretty_assertions::assert_eq;
use serde_json::json;

use super::*;
use crate::glb::test_support::GlbBuilder;
use crate::glb::test_support::skinned_strip_glb;
use crate::glb::test_support::textured_quad_glb;

/// A friend file whose `model` holds `model` besides a file name and a
/// two-unit square view of the origin.
fn friend(model: &str) -> CharacterConfig {
    CharacterConfig::from_json(&format!(
        r#"{{
            "model": {{
                "file": "model.glb",
                "framing": {{"center": [0, 0, 0], "height": 2.0, "aspect": 1.0}}
                {model}
            }},
            "motion": {{"actions": "actions.json"}}
        }}"#
    ))
    .unwrap()
}

fn quad_character() -> Character {
    let model = Model::from_glb_bytes(&textured_quad_glb()).unwrap();
    Character::from_parts(model, friend("")).unwrap()
}

fn pixel(frame: &Frame, x: usize, y: usize) -> [u8; 4] {
    let at = (y * frame.width + x) * 4;
    [
        frame.rgba[at],
        frame.rgba[at + 1],
        frame.rgba[at + 2],
        frame.rgba[at + 3],
    ]
}

fn alpha_rows(frame: &Frame) -> Vec<String> {
    (0..frame.height)
        .map(|y| {
            (0..frame.width)
                .map(|x| {
                    if pixel(frame, x, y)[3] >= 128 {
                        '#'
                    } else {
                        '.'
                    }
                })
                .collect()
        })
        .collect()
}

#[test]
fn quad_fills_the_middle_of_the_frame_with_its_texture() {
    let character = quad_character();
    let camera = Camera::from_framing(&character.framing());
    let mut renderer = Renderer::new(16, 16);

    let frame = renderer
        .render(
            &character,
            &character.rest_pose(),
            &FaceState::default(),
            &camera,
        )
        .clone();

    // A 1x1 quad in a frame 2 units tall covers the central 8x8 pixels.
    let mut expected = vec!["................".to_string(); 16];
    for row in expected.iter_mut().take(12).skip(4) {
        *row = "....########....".to_string();
    }
    assert_eq!(alpha_rows(&frame), expected);

    // The texture is red, green / blue, white. Its top-left texel lands on the
    // quad's top-left quarter, and so on. A 2x2 texture stretched this far
    // blends between texels, so check which channel dominates.
    let [r, g, b, _] = pixel(&frame, 6, 6);
    assert!(
        r > 200 && r > g + 60 && r > b + 60,
        "top-left should be red: {r} {g} {b}"
    );
    let [r, g, b, _] = pixel(&frame, 9, 6);
    assert!(
        g > 200 && g > r + 60 && g > b + 60,
        "top-right should be green: {r} {g} {b}"
    );
    let [r, g, b, _] = pixel(&frame, 6, 9);
    assert!(
        b > 200 && b > r + 60 && b > g + 60,
        "bottom-left should be blue: {r} {g} {b}"
    );
    let [r, g, b, _] = pixel(&frame, 9, 9);
    assert!(
        r > 180 && g > 180 && b > 180,
        "bottom-right should be white: {r} {g} {b}"
    );
}

#[test]
fn frame_indices_and_sixel_agree_with_the_pixels() {
    let character = quad_character();
    let camera = Camera::from_framing(&character.framing());
    let mut renderer = Renderer::new(16, 16);

    let frame = renderer
        .render(
            &character,
            &character.rest_pose(),
            &FaceState::default(),
            &camera,
        )
        .clone();

    assert_eq!(frame.indices.len(), 16 * 16);
    assert_eq!(frame.indices[0], TRANSPARENT);
    assert_ne!(frame.indices[6 * 16 + 6], TRANSPARENT);
    let quantized = frame.quantized_rgba(&character.palette);
    assert_eq!(&quantized[0..4], &[0, 0, 0, 0]);
    assert_eq!(quantized[(6 * 16 + 6) * 4 + 3], 255);
    let sixel = frame.to_sixel(&character.palette);
    assert!(sixel.starts_with(b"\x1bP0;1;0q\"1;1;16;16#"));
    assert!(sixel.ends_with(b"\x1b\\"));
}

#[test]
fn turning_the_camera_behind_a_single_sided_quad_hides_it() {
    let model = Model::from_glb_bytes(&textured_quad_glb()).unwrap();
    let config = friend(r#", "defaultMaterial": {"doubleSided": false, "outlineWidth": 0.0}"#);
    let character = Character::from_parts(model, config).unwrap();
    let mut camera = Camera::from_framing(&character.framing());
    camera.yaw = std::f32::consts::PI;
    let mut renderer = Renderer::new(16, 16);

    let frame = renderer.render(
        &character,
        &character.rest_pose(),
        &FaceState::default(),
        &camera,
    );

    assert!(
        frame
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| pixel[3] == 0)
    );
}

#[test]
fn rest_pose_from_the_friend_file_moves_skinned_vertices() {
    let model = Model::from_glb_bytes(&skinned_strip_glb()).unwrap();
    let mut config =
        friend(r#", "restPose": [{"joint": "tip", "axis": [0, 0, 1], "degrees": 90}]"#);
    config.model.framing.center = [0.0, 1.0, 0.0];
    config.model.framing.height = 4.0;
    let character = Character::from_parts(model, config).unwrap();
    let camera = Camera::from_framing(&character.framing());
    let mut renderer = Renderer::new(16, 16);

    let bind = renderer
        .render(
            &character,
            &Pose::bind(&character.model),
            &FaceState::default(),
            &camera,
        )
        .clone();
    let bent = renderer
        .render(
            &character,
            &character.rest_pose(),
            &FaceState::default(),
            &camera,
        )
        .clone();

    // Unbent, the strip is a 1x2 column: 4 pixels wide, 8 tall, above the frame centre.
    assert_eq!(alpha_rows(&bind)[5], "......####......");
    // Bent a quarter turn about the forward axis, the upper half points toward -X:
    // nothing is left up top, and the row below the pivot now reaches out to x = -1
    // (pixel column 4), where the unbent strip had nothing.
    let bent_rows = alpha_rows(&bent);
    assert_eq!(bent_rows[5], "................");
    assert!(bent_rows[9].starts_with("....#"), "row 9: {}", bent_rows[9]);
    assert!(alpha_rows(&bind)[9].starts_with("......#"));
}

/// A quad whose texture coordinates sit inside the first cell of a four-cell strip.
fn face_patch_glb() -> Vec<u8> {
    let mut builder = GlbBuilder::default();
    let positions = builder.floats(
        "VEC3",
        3,
        &[
            -0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5, 0.0, -0.5, 0.5, 0.0,
        ],
    );
    let normals = builder.floats("VEC3", 3, &[0.0, 0.0, 1.0].repeat(4));
    let uvs = builder.floats("VEC2", 2, &[0.05, 0.8, 0.20, 0.8, 0.20, 0.2, 0.05, 0.2]);
    let indices = builder.u16s("SCALAR", 1, &[0, 1, 2, 0, 2, 3]);
    // Four cells: red, green, blue, white.
    let image = builder.png(4, 1, &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
    builder.finish(json!({
        "nodes": [{"name": "face", "mesh": 0}],
        "meshes": [{"name": "Face", "primitives": [{
            "attributes": {"POSITION": positions, "NORMAL": normals, "TEXCOORD_0": uvs},
            "indices": indices,
            "material": 0,
        }]}],
        "materials": [{"name": "Face", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"bufferView": image, "mimeType": "image/png"}],
    }))
}

const FACE: &str = r#", "face": {
    "material": "Face",
    "cell": [0.25, 1.0],
    "eyes": {
        "rect": [0.0, 0.0, 0.25, 1.0],
        "cells": {"red": [0, 0], "green": [1, 0], "blue": [2, 0]},
        "default": "red"
    },
    "mouth": {"rect": [0.9, 0.9, 0.95, 0.95], "cells": {"closed": [0, 0]}, "default": "closed"}
}"#;

#[test]
fn face_state_selects_which_drawing_the_eye_patch_shows() {
    let model = Model::from_glb_bytes(&face_patch_glb()).unwrap();
    let character = Character::from_parts(model, friend(FACE)).unwrap();
    let camera = Camera::from_framing(&character.framing());
    let mut renderer = Renderer::new(16, 16);
    let mut center = |eyes: &str| {
        let face = FaceState {
            eyes: eyes.to_string(),
            mouth: String::new(),
        };
        let frame = renderer.render(&character, &character.rest_pose(), &face, &camera);
        pixel(frame, 8, 8)
    };

    // Neighbouring cells bleed in slightly through texture filtering, so the
    // other channels are low rather than zero.
    let [r, g, b, _] = center("red");
    assert!(r > 220 && g < 90 && b < 90, "red cell: {r} {g} {b}");
    let [r, g, b, _] = center("green");
    assert!(g > 220 && r < 90 && b < 90, "green cell: {r} {g} {b}");
    let [r, g, b, _] = center("blue");
    assert!(b > 220 && r < 90 && g < 90, "blue cell: {r} {g} {b}");
    // Unknown names fall back to the default drawing.
    let [r, g, b, _] = center("no-such-drawing");
    assert!(r > 220 && g < 90 && b < 90, "fallback cell: {r} {g} {b}");
}

#[test]
fn a_friend_file_naming_a_missing_material_or_joint_is_rejected() {
    let material = Character::from_parts(
        Model::from_glb_bytes(&textured_quad_glb()).unwrap(),
        friend(r#", "materials": {"Hair": {}}"#),
    )
    .err()
    .unwrap();
    assert_eq!(
        material.to_string(),
        "materials styles \"Hair\", which the model does not have"
    );

    let joint = Character::from_parts(
        Model::from_glb_bytes(&skinned_strip_glb()).unwrap(),
        friend(r#", "restPose": [{"joint": "elbow", "axis": [0, 0, 1], "degrees": 10}]"#),
    )
    .err()
    .unwrap();
    assert_eq!(
        joint.to_string(),
        "rest pose joint \"elbow\" does not exist"
    );
}
