# Codex Friends

A fork of [Codex CLI](https://github.com/openai/codex) that adds **friends**: an animated 3D character who stands in your terminal while the agent works, moves with what it is doing, and talks to you in character, out loud.

Everything else is Codex 0.179.0, unchanged. For Codex itself, see the [upstream README](https://github.com/openai/codex#readme) and the [Codex documentation](https://developers.openai.com/codex).

## What is added

- **A live 3D character in the terminal.** A glTF model is drawn above the composer, in the terminal itself, as sixel. It is toon shaded: shade bands, rim light, outlines, and the shadow hair drops on a face.
- **Motion that follows the work.** The friend idles, thinks, works and waits on you as Codex does. The agent can cue a gesture for success, for failure, or to get your attention. Actions blend into each other, hair swings on springs, and skirts and capes are simulated as cloth.
- **A face.** The friend blinks, looks at you, wears the eyes and mouth of the emotion the agent names, and moves its mouth with the loudness of its voice.
- **Lines written by the agent.** The same model that does the work also writes what the friend says, through a tool named `friend.say`. Codex's own messages stay plain and professional; everything with personality goes through the friend.
- **Subtitles.** A friend can speak one language and be subtitled in another. The subtitle is shown above the friend's head while the line is spoken.
- **A voice.** Lines are spoken aloud, streamed from [ElevenLabs](https://elevenlabs.io) or [MOSS](https://platform.moss.cn), whichever the friend names.
- **`/friends`.** Choose who keeps you company and how much they talk: `quiet`, `normal` or `chatty`.
- **One file per character.** Persona, language, voice, shading, rig, actions and emotions all live in a `friend.json`. No character is built into the code, so a new one needs no code change.
- **Tools for making a friend.** `preview` draws a friend in the terminal or to PNG. `import_motion` fits motion-capture recordings (BVH, or Collada) to a friend's own body.

## What you need

- A terminal that draws sixel images, such as Windows Terminal 1.22 or newer.
- The regular Codex CLI, installed and signed in. A build from this repository uses its background server, login and settings.
- A Rust toolchain, to build.

This fork has been built and run on Windows only. Spoken lines are played on macOS and Windows.

## Build

```shell
git clone https://github.com/CloudTronUSA/codex-friends.git
cd codex-friends/codex-rs
cargo build -p codex-cli --bin codex
```

The result is `target/debug/codex`. Run it in place of your installed `codex`.

## Add a friend

This repository does not ship a character yet. A friend is a folder with a `friend.json`, a model and an actions file; [docs/friends.md](./docs/friends.md) describes how to make one.

Put the folder in the `friends` folder of your Codex home, start Codex, and choose it:

```shell
cp -r my-friend ~/.codex/friends/
```

```text
/friends            list the friends you have
/friends my-friend  choose one
/friends chatty     more commentary (or quiet, normal)
/friends off        work alone
```

To hear a friend, put your own key for its speech service beside `auth.json` in your Codex home: `auth-elevenlabs.json` holding `ELEVENLABS_API_KEY`, or `auth-moss.json` holding `MOSS_API_KEY`. Without a key the lines are shown and not spoken.

## Where the code is

- [`codex-rs/friend-model3d`](./codex-rs/friend-model3d): the renderer. Model loading, toon shading, animation, springs and cloth, and sixel output.
- [`codex-rs/tui/src/friends`](./codex-rs/tui/src/friends): the friend in the terminal UI. The friend file, the instructions and tool the agent is given, the voice, and the picker.
- [`docs/friends.md`](./docs/friends.md): using friends, and everything a `friend.json` can say.

## License

This repository is licensed under the [Apache-2.0 License](LICENSE), as Codex is.
