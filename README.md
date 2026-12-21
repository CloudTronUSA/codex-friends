# Codex Friends

A fork of [Codex CLI](https://github.com/openai/codex) that adds **friends**: an animated 3D character who stands in your terminal while the agent works and provide commentary / insights.

Built for Codex 0.179.0, might or might not be compatible with other versions. For Codex itself, see the [upstream README](https://github.com/openai/codex#readme) and the [Codex documentation](https://developers.openai.com/codex).

## What is added

- **3D rendering in the terminal.** A 3D model is drawn in the terminal in place of Codex's pets, as sixel. It is toon shaded (anime style).
- **Motion that follows the work.** The friend idles, thinks, works and waits on you as Codex does. The agent can cue a gesture for success, for failure, or to get your attention.
- **Speech directed by the agent.** Leverage the same model that does the work (which is hopefully very intelligent) to writes what the friend says. We intentionally made it so that Codex's own messages stay professional and everything with personality goes through the friend.
- **Voice-overed.** Lines are spoken aloud, streamed from [ElevenLabs](https://elevenlabs.io) or [MOSS](https://platform.moss.cn).
- **Customizable characters.** Persona, language, voice, shading, rig, actions and emotions all live in a `friend.json`, easily customizable.

## What you need

- A terminal that draws sixel images, such as Windows Terminal 1.22 or newer.
- The regular Codex CLI. This repository will reuse its background server, login and settings.
- Rust toolchains.

This fork has been built and run on Windows only.

## Build

```shell
git clone https://github.com/CloudTronUSA/codex-friends.git
cd codex-friends/codex-rs
cargo build -p codex-cli --bin codex
```

The result is `target/debug/codex`.

## Add a friend

A friend is defined by a `friend.json`, a model and an actions file; [docs/friends.md](./docs/friends.md) describes how to make your own.

[`examples/friends`](./examples/friends) contains two example friends, however you do need to download additional copyrighted assets that we cannot ship here. To use them, put the folder in the `friends` folder of your Codex home:

```shell
cp -r examples/friends/misaka ~/.codex/friends/
```

And activate it in Codex:

```text
/friends            list the friends you have
/friends misaka     choose one
/friends chatty     more commentary (or quiet, normal)
/friends off        work alone
```

To use the text to speech feature, put your own key for its speech service in your Codex home.
If you are using ElevensLabs, create a file `auth-elevenlabs.json` with the following content:

```json
{
  "ELEVENLABS_API_KEY": "your_api_key_here"
}
```

Similarly, if you are using MOSS, create a file `auth-moss.json` with the following content:

```json
{
  "MOSS_API_KEY": "your_api_key_here"
}
```

## Modified files

- [`codex-rs/friend-model3d`](./codex-rs/friend-model3d): renderer. Model loading, toon shading, animation, springs and cloth, and sixel output.
- [`codex-rs/tui/src/friends`](./codex-rs/tui/src/friends): terminal UI components.

## License

This repository is licensed under the [Apache-2.0 License](LICENSE), as Codex is.
