# Friends

A friend is an animated 3D character who keeps you company in the terminal while Codex works. The friend stands at the right edge above the composer, moves with what Codex is doing (idle, thinking, working, waiting on you), and says short lines in character about the work. The lines are written by the same model that does the work, shown above the friend, and spoken aloud when a voice is set up.

Codex itself does not change. Its messages stay plain and professional; everything with personality goes through the friend.

A friend is drawn with sixel, so it needs a terminal that draws sixel images, such as Windows Terminal 1.22 or newer.

## Install a friend

A friend is a folder: a `friend.json` with the model and actions it names beside it. Copy the folder into the `friends` folder of your Codex home:

```shell
cp -r my-friend ~/.codex/friends/
```

Then start Codex and type `/friends`.

To use friends from where they are kept instead of copying them, point `CODEX_FRIENDS_DIR` at a folder of friends. It is looked in before the Codex home.

## Choosing a friend

- `/friends` opens the list of installed friends.
- `/friends <id>` chooses one by the name of its folder.
- `/friends off` goes back to working alone.

The choice is kept in `config.toml`:

```toml
[tui]
friend = "my-friend"
```

A friend takes effect in the session it is chosen in. Its lines start with the next thread, because the tool the model speaks through is given to a thread when the thread starts.

A friend stands where a terminal pet would: on the composer, or at the bottom of the screen with `pet_anchor = "screen-bottom"`. While a friend is on screen, the pet waits.

## How much a friend talks

There are three settings:

- `quiet`: one line with the final answer of a turn, and when you are needed.
- `normal`: a reaction first, a line with each message Codex writes, and a remark now and then during the work.
- `chatty`: all of that, and a running commentary every few steps.

Set it with `/friends quiet`, `/friends normal` or `/friends chatty`, or pick from a list with `/friends talk`. A change holds from your next message. The setting is kept in `config.toml`:

```toml
[tui]
friend_talk = "chatty"
```

A friend file can name its own default with `"talk"`. Your setting wins over it.

## Voice

A friend with a `voice` in its friend file is spoken aloud by a speech service. Two are supported:

- [ElevenLabs](https://elevenlabs.io) (`"provider": "elevenlabs"`, the default).
- [MOSS](https://platform.moss.cn) (`"provider": "moss"`).

Either way the line is streamed: it starts playing as soon as the first of it arrives.

The voice belongs to the friend; the key to the service is yours. Put it in a file in your Codex home, beside `auth.json`: `auth-elevenlabs.json` for ElevenLabs, `auth-moss.json` for MOSS.

```json
{
  "ELEVENLABS_API_KEY": "..."
}
```

```json
{
  "MOSS_API_KEY": "..."
}
```

The environment variable of the same name is used instead when it is set. Without a voice or without a key the friend's lines are shown and not spoken, and everything else works the same. Sound is played on macOS and Windows.

## Making a friend

A friend is a folder whose name is the friend's id. It holds three files:

- `friend.json`: everything about the character.
- a model, as a `.glb` file.
- an actions file: the character's motions, as keyframes.

The id may not be one of the words `/friends` takes as commands: `off`, `none`, `alone`, `hide`, `talk`, `quiet`, `normal`, `chatty`.

Nothing about a character lives in Codex. The renderer and the instructions the model is given are built from the friend file alone, so a new character needs no change to the code.

### friend.json

```json
{
  "displayName": "Robin",
  "description": "Shown under the name in the list of friends",
  "rows": 18,
  "talk": "normal",
  "persona": "Who Robin is and how Robin talks, for the model.",
  "speech": {
    "language": "Japanese",
    "subtitles": "English"
  },
  "voice": {
    "provider": "elevenlabs",
    "voiceId": "a voice of that service"
  },
  "model": {
    "file": "model.glb",
    "framing": {
      "center": [0, 0.95, 0],
      "height": 2.0,
      "aspect": 0.5,
      "pitch": 8
    }
  },
  "motion": {
    "actions": "actions.json"
  }
}
```

Only `model` and `motion` are required, with the keys shown in them. Paths are relative to the friend file.

- `displayName`: the name the friend goes by, in the list and in the model's instructions. By default, the folder's name.
- `rows`: height in terminal rows when the window has room, from 8 to 40. By default 18.
- `talk`: how much the friend talks unless you have said otherwise.
- `persona`: who the friend is. This is the prompt: character, way of speaking, attitude to the user and to the work, and a few sample lines. The instructions around it are the same for every friend and say nothing about any one of them.
- `speech.language`: the language the friend's lines are in. Left out, the friend speaks the language you write in.
- `speech.subtitles`: a second language. When set, every line comes with a faithful translation into it, and the translation is what is shown above the friend while the line is spoken.
- `voice`: the voice the friend speaks in. `provider` is `elevenlabs` (the default) or `moss`, `voiceId` a voice of that service, `model` the speech model if it is not to be the service's usual one, and `language` the language the voice pronounces lines in, as the service names it, for a service that is told (MOSS).

### model

`model` says which mesh to load and how it is drawn.

- `file`: the `.glb` file.
- `framing`: the view the friend is drawn in. `center` is the point the camera looks at, `height` the height of model space in view, `aspect` the picture's width over its height, and `pitch` how far the camera looks down, in degrees.
- `light`: `direction`, `intensity` and `ambient` of the key light. The direction is relative to the camera.
- `defaultMaterial`, `materials`: toon shading, for every material and by material name. The settings follow the [MToon](https://github.com/vrm-c/vrm-specification/tree/master/specification/VRMC_materials_mtoon-1.0) shading model: `shadeColor`, `shadeSaturation`, `shadingShift`, `shadingToony`, `shade2Color`, `shade2Step`, `minLight`, `rimColor`, `rimWidth`, `rimLightingMix`, `outlineWidth`, `outlineColor`, `outlineLightingMix`, `outlineSaturation`, `outlineZOffset`, `doubleSided`, `sphereNormals`. Colours are sRGB. A setting left out of an entry in `materials` takes the built-in default, not the one in `defaultMaterial`.
- `skin`: the shade colour of bare skin wherever it shows.
- `head`: the head `joint` and the head's `center`, which rounds the shading of faces and hair.
- `face`: a face made of eye and mouth drawings in a texture. `eyes` and `mouth` each give the rectangle the patch occupies and the named drawings (`cells`) it can show. `blink`, `shutEyes` and `speech` say which of those drawings are a blink, count as shut, and open the mouth at each loudness of speech. `skinSample` is a point of the texture that is plain skin.
- `castShadow`, `selfShadow`: the shadow one material drops on another (hair on the face), and shadows parts drop on parts behind them.
- `restPose`: rotations from the pose the model was built in to the pose it rests in.
- `rig`: which joint plays each part of the body. The roles are `hips`, `spine`, `chest`, `upper_chest`, `neck`, `head`, and for each side (`_l`, `_r`) `shoulder`, `upper_arm`, `lower_arm`, `hand`, `upper_leg`, `lower_leg`, `foot`, `toes`, the fingers `thumb`, `index`, `middle`, `ring`, `pinky` with `_0` to `_2`, and the twist helpers `upper_arm_twist`, `lower_arm_twist`, `upper_leg_twist`. A rig may leave roles out.

### motion

`motion` says what the friend does.

- `actions`: the actions file.
- `situations`: what each of `idle`, `thinking`, `working`, `waiting`, `success`, `failure` and `greeting` plays. Each may name an `action`, an action to play `whileSpeaking`, and the `eyes` and `mouth` worn when no emotion is shown. A situation left out plays the action of its own name if there is one, and otherwise what `idle` plays, so a friend with one action still works.
- `emotions`: the feelings the friend can show, by names of your choosing. Each gives `eyes` and `mouth`, a `strong` pair worn at high intensity, and how much faster (`speed`) and broader (`amplitude`) the friend moves when feeling it. These names are the ones the model is offered.
- `eyeContact`: how much the head turns to the viewer, from 0 to 1.
- `springs`: chains of joints that swing by themselves, such as hair.
- `cloth`: garments simulated as fabric, such as a skirt or a cape.

```json
{
  "situations": {
    "idle": {
      "action": "idle",
      "whileSpeaking": "talking"
    },
    "success": {
      "action": "cheer",
      "mouth": "smile"
    }
  },
  "emotions": {
    "pleased": {
      "eyes": "soft",
      "mouth": "smile",
      "amplitude": 0.1
    }
  }
}
```

### The model file

The renderer reads binary glTF (`.glb`) with one skin, PNG textures embedded in the file, triangles, and normals and texture coordinates on every mesh. It does not read morph targets or texture transparency.

The model stands upright along +Y, faces +Z, and has its left toward +X. Its joints are not scaled. Any unit will do: every length the renderer brings of its own is a share of the model's height. Lengths written in the friend file are in the model's units.

### Actions

The actions file holds each action as rotations per rig role, keyed in time. It is built from motion-capture recordings by a tool in this repository:

```shell
cargo run -p codex-friend-model3d --example import_motion -- \
  friend.json motions.json
```

`motions.json` lists, for each action, the recording to use (BVH, or Collada as exported by Mixamo), the part of it to keep, and corrections made by hand. The tool fits the recording to the friend's own body, keeps the hands out of it and plants the feet. The format is described at the top of [`import_motion.rs`](../codex-rs/friend-model3d/examples/import_motion.rs).

Actions that loop are played for as long as their situation lasts. Actions marked `"loop": false` are gestures: they play once and hand over to the action named in `then`, or to what `idle` plays.

### Looking at a friend

```shell
cargo run -p codex-friend-model3d --example preview -- friend.json --demo
```

`preview` draws a friend in the terminal: a still picture, one action, a change from one action to another, or a walk through every situation. It can also save frames as PNG. Its options are listed at the top of [`preview.rs`](../codex-rs/friend-model3d/examples/preview.rs).
