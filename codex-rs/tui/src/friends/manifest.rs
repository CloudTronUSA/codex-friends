//! Which friends are installed, and what each one is made of.
//!
//! A friend is a folder under `$CODEX_HOME/friends/<id>/` holding a
//! `friend.json`. That one file says everything there is to say about the
//! character: its name, who it is, the language it speaks, its voice, its
//! model and how it moves. The folder's name is the friend's id: it is what
//! `[tui] friend` in `config.toml` holds and what `/friends <id>` takes.
//!
//! The TUI reads the parts of the file that are about talking and placing
//! the friend; the `model` and `motion` parts are the renderer's, which
//! reads them from the same file when the friend is loaded.
//!
//! `CODEX_FRIENDS_DIR`, when set, names one more folder of friends, looked
//! in first. It lets a friend be used from where its files are kept, without
//! copying anything into the Codex home.

use std::path::Path;
use std::path::PathBuf;

use anyhow::Context;
use anyhow::Result;
use codex_config::types::TuiFriendTalk;
use codex_friend_model3d::config::ModelConfig;
use codex_friend_model3d::config::MotionConfig;
use serde::Deserialize;

pub(super) const FRIEND_MANIFEST: &str = "friend.json";
const FRIENDS_FOLDER: &str = "friends";
const FRIENDS_DIR_ENV: &str = "CODEX_FRIENDS_DIR";

/// The folders friends are looked for in, first match winning.
pub(crate) fn friend_folders(codex_home: &Path) -> Vec<PathBuf> {
    let extra = std::env::var_os(FRIENDS_DIR_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    extra
        .into_iter()
        .chain([codex_home.join(FRIENDS_FOLDER)])
        .collect()
}

/// Height of a friend in terminal rows when the manifest does not say and
/// the window has room.
const DEFAULT_ROWS: u16 = 18;
const MAX_ROWS: u16 = 40;
/// A terminal cell is about this many times as tall as it is wide.
const CELL_HEIGHT_OVER_WIDTH: f32 = 2.0;
/// Longest display name and language name taken from a friend file. Both
/// are written into the instructions the model is given.
const MAX_NAME_CHARS: usize = 60;

/// The `friend.json` of a friend's folder.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct ManifestFile {
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    /// Height in terminal rows when the window has room for it.
    #[serde(default)]
    rows: Option<u16>,
    /// Who the friend is and how the friend talks, for the model that
    /// speaks the friend's lines.
    #[serde(default)]
    persona: Option<String>,
    #[serde(default)]
    speech: FriendSpeech,
    /// The voice the friend's lines are spoken in.
    #[serde(default)]
    voice: Option<FriendVoice>,
    /// How often the friend speaks up, unless the user has said otherwise.
    #[serde(default)]
    talk: Option<TuiFriendTalk>,
    /// The character itself, which the renderer reads from this same file.
    model: ModelConfig,
    motion: MotionConfig,
}

/// The language a friend speaks in, and the one the lines are subtitled in
/// when the user is not expected to understand the first.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct FriendSpeech {
    /// What the friend's lines are written and spoken in, such as
    /// `"Japanese"`. Left out, the friend speaks the user's language.
    pub(crate) language: Option<String>,
    /// The language of the subtitle shown with each line. Left out, the line
    /// itself is what is shown.
    pub(crate) subtitles: Option<String>,
}

/// A service that turns a friend's lines into speech.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum VoiceProvider {
    #[default]
    ElevenLabs,
    Moss,
}

/// The voice a friend speaks in: a voice of one speech service, used with
/// the key the user has stored for that service.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub(crate) struct FriendVoice {
    #[serde(default)]
    pub(crate) provider: VoiceProvider,
    pub(crate) voice_id: String,
    /// The speech model, when it is not to be the service's usual one.
    #[serde(default)]
    pub(crate) model: Option<String>,
    /// The language the voice is to pronounce lines in, as the service
    /// names it, for a service that is told.
    #[serde(default)]
    pub(crate) language: Option<String>,
}

impl FriendVoice {
    /// The voice as written, if it names one. A voice and a model are short
    /// plain names, and a language plain words: all of them are sent to the
    /// voice service, the model as part of the address it is asked at.
    fn checked(self) -> Option<Self> {
        let short = |name: &str| !name.is_empty() && name.len() <= 64;
        let plain = |name: &str| {
            short(name)
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        };
        let words = |name: &str| {
            short(name)
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '(' | ')'))
        };
        let voice_id = self.voice_id.trim().to_string();
        let model = self.model.map(|model| model.trim().to_string());
        let language = self.language.map(|language| language.trim().to_string());
        (plain(&voice_id)
            && model.as_deref().is_none_or(plain)
            && language.as_deref().is_none_or(words))
        .then_some(Self {
            provider: self.provider,
            voice_id,
            model,
            language,
        })
    }
}

/// A friend found in one of the folders of friends.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FriendManifest {
    pub(crate) id: String,
    pub(crate) display_name: String,
    pub(crate) description: String,
    /// The friend file, which the renderer loads the character from.
    pub(crate) file: PathBuf,
    pub(crate) rows: u16,
    pub(crate) persona: Option<String>,
    pub(crate) speech: FriendSpeech,
    pub(crate) voice: Option<FriendVoice>,
    pub(crate) talk: Option<TuiFriendTalk>,
    /// The feelings the friend can show, as the friend file names them.
    pub(crate) emotions: Vec<String>,
    /// Width of the friend's picture over its height.
    pub(crate) aspect: f32,
}

/// A name as it may be written into the model's instructions: one line, of
/// modest length.
fn one_line(name: &str) -> Option<String> {
    let name: String = name
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_NAME_CHARS)
        .collect();
    (!name.is_empty()).then_some(name)
}

impl FriendManifest {
    /// The friend with this id, or `None` if no such friend is installed.
    pub(crate) fn find(id: &str, codex_home: &Path) -> Result<Option<Self>> {
        Self::find_in(id, &friend_folders(codex_home))
    }

    /// Every installed friend whose manifest reads, by display name.
    pub(crate) fn all(codex_home: &Path) -> Vec<Self> {
        Self::all_in(&friend_folders(codex_home))
    }

    pub(super) fn find_in(id: &str, folders: &[PathBuf]) -> Result<Option<Self>> {
        // An id is one folder name; it is never a path out of a friends folder.
        if id.is_empty() || id.contains(['/', '\\', ':']) || id == "." || id == ".." {
            return Ok(None);
        }
        let Some(path) = folders
            .iter()
            .map(|folder| folder.join(id).join(FRIEND_MANIFEST))
            .find(|path| path.is_file())
        else {
            return Ok(None);
        };
        let text =
            std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let file: ManifestFile =
            serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        Ok(Some(Self {
            id: id.to_string(),
            display_name: file
                .display_name
                .as_deref()
                .and_then(one_line)
                .unwrap_or_else(|| id.to_string()),
            description: file.description.unwrap_or_default(),
            file: path,
            rows: file
                .rows
                .unwrap_or(DEFAULT_ROWS)
                .clamp(super::live::MIN_ROWS, MAX_ROWS),
            persona: file.persona.filter(|persona| !persona.trim().is_empty()),
            speech: FriendSpeech {
                language: file.speech.language.as_deref().and_then(one_line),
                subtitles: file.speech.subtitles.as_deref().and_then(one_line),
            },
            voice: file.voice.and_then(FriendVoice::checked),
            talk: file.talk,
            emotions: file.motion.emotion_names().map(str::to_string).collect(),
            aspect: file.model.framing.aspect,
        }))
    }

    fn all_in(folders: &[PathBuf]) -> Vec<Self> {
        let mut ids: Vec<String> = folders
            .iter()
            .filter_map(|folder| std::fs::read_dir(folder).ok())
            .flat_map(Iterator::flatten)
            .filter_map(|child| child.file_name().to_str().map(str::to_owned))
            .collect();
        ids.sort();
        ids.dedup();
        let mut friends: Vec<Self> = ids
            .iter()
            .filter_map(|id| Self::find_in(id, folders).ok().flatten())
            .collect();
        friends.sort_by(|left, right| {
            (&left.display_name, &left.id).cmp(&(&right.display_name, &right.id))
        });
        friends
    }

    /// How many columns the friend's picture takes at full height.
    pub(crate) fn columns(&self) -> u16 {
        (f32::from(self.rows) * CELL_HEIGHT_OVER_WIDTH * self.aspect).round() as u16
    }
}

/// A friend file with the least a character needs, and `extra` (a run of
/// `"key": value,` pairs) before it.
#[cfg(test)]
pub(super) fn minimal_friend_json(extra: &str) -> String {
    format!(
        r#"{{
            {extra}
            "model": {{
                "file": "model.glb",
                "framing": {{"center": [0, 1, 0], "height": 2.0, "aspect": 0.5}}
            }},
            "motion": {{"actions": "actions.json"}}
        }}"#
    )
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    fn write_manifest(codex_home: &Path, id: &str, extra: &str) {
        let folder = codex_home.join(FRIENDS_FOLDER).join(id);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(FRIEND_MANIFEST), minimal_friend_json(extra)).unwrap();
    }

    fn found(codex_home: &Path, id: &str) -> FriendManifest {
        FriendManifest::find(id, codex_home).unwrap().unwrap()
    }

    #[test]
    fn a_folder_with_a_friend_file_is_a_friend() {
        let home = tempfile::tempdir().unwrap();
        write_manifest(
            home.path(),
            "robin",
            r#""displayName": "Robin", "rows": 20,"#,
        );

        assert_eq!(
            FriendManifest::find("robin", home.path()).unwrap(),
            Some(FriendManifest {
                id: "robin".to_string(),
                display_name: "Robin".to_string(),
                description: String::new(),
                file: home
                    .path()
                    .join("friends")
                    .join("robin")
                    .join("friend.json"),
                rows: 20,
                persona: None,
                speech: FriendSpeech::default(),
                voice: None,
                talk: None,
                emotions: Vec::new(),
                aspect: 0.5,
            })
        );
    }

    #[test]
    fn the_character_is_described_in_the_same_file() {
        let home = tempfile::tempdir().unwrap();
        let folder = home.path().join(FRIENDS_FOLDER).join("robin");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(
            folder.join(FRIEND_MANIFEST),
            r#"{
                "speech": {"language": "Japanese", "subtitles": "English"},
                "model": {
                    "file": "model.glb",
                    "framing": {"center": [0, 1, 0], "height": 2.0, "aspect": 0.75}
                },
                "motion": {
                    "actions": "actions.json",
                    "emotions": {"smug": {"speed": 0.1}, "bored": {}}
                }
            }"#,
        )
        .unwrap();

        let friend = found(home.path(), "robin");

        assert_eq!(friend.emotions, ["bored", "smug"]);
        assert_eq!(friend.aspect, 0.75);
        // Eighteen rows of cells twice as tall as wide, three quarters as wide as tall.
        assert_eq!(friend.columns(), 27);
        assert_eq!(
            friend.speech,
            FriendSpeech {
                language: Some("Japanese".to_string()),
                subtitles: Some("English".to_string()),
            }
        );
    }

    #[test]
    fn names_that_reach_the_model_are_kept_to_one_modest_line() {
        let home = tempfile::tempdir().unwrap();
        write_manifest(
            home.path(),
            "robin",
            r#""displayName": "  Robin\nof the\tWood  ", "speech": {"language": "   "},"#,
        );
        write_manifest(
            home.path(),
            "long",
            &format!(r#""displayName": "{}","#, "n".repeat(500)),
        );

        assert_eq!(
            found(home.path(), "robin").display_name,
            "Robin of the Wood"
        );
        assert_eq!(found(home.path(), "robin").speech.language, None);
        assert_eq!(
            found(home.path(), "long").display_name.chars().count(),
            MAX_NAME_CHARS
        );
    }

    #[test]
    fn a_friend_can_say_how_talkative_it_is() {
        let home = tempfile::tempdir().unwrap();
        write_manifest(home.path(), "chatty", r#""talk": "chatty","#);
        write_manifest(home.path(), "loud", r#""talk": "loud","#);

        assert_eq!(
            found(home.path(), "chatty").talk,
            Some(TuiFriendTalk::Chatty)
        );
        assert!(FriendManifest::find("loud", home.path()).is_err());
    }

    #[test]
    fn a_friend_names_the_voice_it_speaks_in() {
        let home = tempfile::tempdir().unwrap();
        write_manifest(home.path(), "named", r#""voice": {"voiceId": " abc123 "},"#);
        write_manifest(
            home.path(),
            "with-model",
            r#""voice": {"voiceId": "abc123", "model": "eleven_v3"},"#,
        );
        write_manifest(home.path(), "silent", "");
        // None of these names something a voice service could be asked for.
        write_manifest(home.path(), "blank", r#""voice": {"voiceId": ""},"#);
        write_manifest(
            home.path(),
            "odd-model",
            r#""voice": {"voiceId": "abc123", "model": "x&y=z"},"#,
        );
        write_manifest(
            home.path(),
            "odd-language",
            r#""voice": {"voiceId": "abc123", "language": "ja\",\"x\":\"y"},"#,
        );

        let voice = |id| found(home.path(), id).voice;
        // With no service named, the voice is one of ElevenLabs.
        let elevenlabs = |model: Option<&str>| FriendVoice {
            provider: VoiceProvider::ElevenLabs,
            voice_id: "abc123".to_string(),
            model: model.map(str::to_string),
            language: None,
        };

        assert_eq!(voice("named"), Some(elevenlabs(None)));
        assert_eq!(voice("with-model"), Some(elevenlabs(Some("eleven_v3"))));
        for id in ["silent", "blank", "odd-model", "odd-language"] {
            assert_eq!(voice(id), None, "{id}");
        }
    }

    #[test]
    fn a_friend_names_the_service_its_voice_is_with() {
        let home = tempfile::tempdir().unwrap();
        write_manifest(
            home.path(),
            "robin",
            r#""voice": {"provider": "moss", "voiceId": "m-1", "language": "Japanese"},"#,
        );
        write_manifest(
            home.path(),
            "unknown-service",
            r#""voice": {"provider": "gramophone", "voiceId": "g-1"},"#,
        );

        assert_eq!(
            found(home.path(), "robin").voice,
            Some(FriendVoice {
                provider: VoiceProvider::Moss,
                voice_id: "m-1".to_string(),
                model: None,
                language: Some("Japanese".to_string()),
            })
        );
        assert!(FriendManifest::find("unknown-service", home.path()).is_err());
    }

    #[test]
    fn an_id_that_names_no_friend_finds_none() {
        let home = tempfile::tempdir().unwrap();
        write_manifest(home.path(), "robin", "");

        for id in ["wren", "../robin", "friends/robin", "c:robin", "", ".."] {
            assert_eq!(FriendManifest::find(id, home.path()).unwrap(), None);
        }
    }

    #[test]
    fn a_manifest_that_does_not_parse_is_an_error() {
        let home = tempfile::tempdir().unwrap();
        // A key that is not one of a friend file's.
        write_manifest(home.path(), "misspelt", r#""persna": "Quiet.","#);
        // No character to draw.
        let folder = home.path().join(FRIENDS_FOLDER).join("bodiless");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(FRIEND_MANIFEST), r#"{"displayName": "Nobody"}"#).unwrap();

        assert!(FriendManifest::find("misspelt", home.path()).is_err());
        assert!(FriendManifest::find("bodiless", home.path()).is_err());
    }

    #[test]
    fn friends_are_listed_by_name_and_broken_ones_left_out() {
        let home = tempfile::tempdir().unwrap();
        write_manifest(home.path(), "b", r#""displayName": "Robin (winter)","#);
        write_manifest(home.path(), "a", r#""displayName": "Robin","#);
        let broken = home.path().join(FRIENDS_FOLDER).join("broken");
        std::fs::create_dir_all(&broken).unwrap();
        std::fs::write(broken.join(FRIEND_MANIFEST), "not json").unwrap();

        let names: Vec<String> = FriendManifest::all(home.path())
            .into_iter()
            .map(|friend| friend.display_name)
            .collect();

        assert_eq!(names, ["Robin", "Robin (winter)"]);
    }

    #[test]
    fn an_extra_folder_of_friends_is_looked_in_first() {
        let home = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        write_manifest(home.path(), "robin", r#""displayName": "From home","#);
        write_manifest(home.path(), "wren", r#""displayName": "Wren","#);
        let extra = elsewhere.path().join("robin");
        std::fs::create_dir_all(&extra).unwrap();
        std::fs::write(
            extra.join(FRIEND_MANIFEST),
            minimal_friend_json(r#""displayName": "From elsewhere","#),
        )
        .unwrap();
        let folders = [
            elsewhere.path().to_path_buf(),
            home.path().join(FRIENDS_FOLDER),
        ];

        let names: Vec<String> = FriendManifest::all_in(&folders)
            .into_iter()
            .map(|friend| friend.display_name)
            .collect();

        // Each id once, the extra folder's version of it winning.
        assert_eq!(names, ["From elsewhere", "Wren"]);
        let found = FriendManifest::find_in("robin", &folders).unwrap().unwrap();
        assert_eq!(found.file, extra.join(FRIEND_MANIFEST));
    }

    #[test]
    fn a_height_out_of_range_is_brought_into_it() {
        let home = tempfile::tempdir().unwrap();
        write_manifest(home.path(), "tiny", r#""rows": 2,"#);
        write_manifest(home.path(), "huge", r#""rows": 200,"#);

        let rows = |id| found(home.path(), id).rows;

        assert_eq!(rows("tiny"), crate::friends::live::MIN_ROWS);
        assert_eq!(rows("huge"), MAX_ROWS);
    }
}
