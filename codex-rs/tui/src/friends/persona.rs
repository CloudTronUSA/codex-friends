//! How the model speaks and acts for a friend.
//!
//! The model that does the user's work also plays the friend. When a friend
//! is chosen, a thread is started with one more tool, `friend.say`, and with
//! instructions that say who the friend is and when to call it. Each call
//! carries a line, the feeling it is said with, and optionally a cue for the
//! friend's body. The TUI answers the call itself and passes the line to the
//! friend on screen.
//!
//! Everything about a particular friend in the tool and the instructions
//! comes from its friend file: the name, the persona, the language the lines
//! are in, whether they carry a subtitle in a second language, and the
//! emotions there are to choose from.
//!
//! What the friend does with its body is split between the two sides. Codex
//! knows when it is idle, thinking, working or waiting for an approval, and
//! sets those. Whether the work succeeded or failed, whether the user should
//! look up, and whether the model is waiting on the user, only the model
//! knows: those are its cues.
//!
//! How often the friend speaks is the user's: `quiet`, `normal` or `chatty`,
//! from `[tui] friend_talk`, else from the friend file. It is part of the
//! instructions a thread starts with, and is sent again with every turn as
//! a piece of context the server passes on only when it has changed, so
//! that a change made in the middle of a session holds from the next turn.

use codex_app_server_protocol::AdditionalContextEntry;
use codex_app_server_protocol::AdditionalContextKind;
use codex_app_server_protocol::DynamicToolCallOutputContentItem;
use codex_app_server_protocol::DynamicToolCallResponse;
use codex_app_server_protocol::DynamicToolFunctionSpec;
use codex_app_server_protocol::DynamicToolNamespaceSpec;
use codex_app_server_protocol::DynamicToolNamespaceTool;
use codex_app_server_protocol::DynamicToolSpec;
use codex_app_server_protocol::ThreadStartParams;
use codex_app_server_protocol::TurnStartParams;
use codex_config::types::TuiFriendTalk;
use codex_friend_model3d::anim::director::STRONG_INTENSITY;
use serde::Deserialize;
use serde_json::Value;
use serde_json::json;
use unicode_width::UnicodeWidthStr;

use crate::local_settings::LocalSettings;

use super::FriendManifest;
use super::NO_FRIEND_ID;

pub(crate) const NAMESPACE: &str = "friend";
pub(crate) const SAY_TOOL: &str = "say";

/// The name the model gives when a line is said with no particular feeling.
const NO_EMOTION: &str = "neutral";
/// The model is asked to keep what is shown above the friend to about this
/// many lines of the friend's own width. It is asked, not enforced: a longer
/// line is shown in full all the same, since it may be the only way the user
/// understands what was said.
const SHOWN_LINES_AIM: usize = 4;
const SHOWN_CHARS_AIM: (usize, usize) = (40, 120);
/// A line wider than this many terminal columns is not a line any more; the
/// call is sent back so the model says it shorter. Nothing is ever cut to
/// fit: cutting either text would leave the subtitle and the speech saying
/// different things.
const MAX_LINE_COLUMNS: usize = 600;
/// How strongly a feeling shows when the model does not say.
const DEFAULT_INTENSITY: f32 = 0.5;

/// Marks the friend's part of the developer instructions, so it can be
/// taken out again if the server turns the tool down.
const INSTRUCTIONS_OPEN: &str = "<friend_on_screen>";
const INSTRUCTIONS_CLOSE: &str = "</friend_on_screen>";

/// The name the per-turn context goes by. The server shows it to the model
/// as a developer message wrapped in a tag of this name.
const TALK_CONTEXT: &str = "friend_talk";

pub(crate) const TALKS: [TuiFriendTalk; 3] = [
    TuiFriendTalk::Quiet,
    TuiFriendTalk::Normal,
    TuiFriendTalk::Chatty,
];

/// The word a setting is written as, in `config.toml` and after `/friends`.
pub(crate) fn talk_name(talk: TuiFriendTalk) -> &'static str {
    match talk {
        TuiFriendTalk::Quiet => "quiet",
        TuiFriendTalk::Normal => "normal",
        TuiFriendTalk::Chatty => "chatty",
    }
}

pub(crate) fn talk_named(name: &str) -> Option<TuiFriendTalk> {
    let name = name.trim();
    TALKS
        .into_iter()
        .find(|talk| talk_name(*talk).eq_ignore_ascii_case(name))
}

/// What a setting means, for the person choosing one.
pub(crate) fn talk_summary(talk: TuiFriendTalk) -> &'static str {
    match talk {
        TuiFriendTalk::Quiet => "One line with the final answer, and when you are needed.",
        TuiFriendTalk::Normal => {
            "A reaction first, a line with each message, a remark now and then."
        }
        TuiFriendTalk::Chatty => "All of that, and a running commentary while the work goes on.",
    }
}

/// How often the friend speaks: what the user chose, else what the friend
/// file asks for, else the usual.
pub(crate) fn talk_for(chosen: Option<TuiFriendTalk>, friend: &FriendManifest) -> TuiFriendTalk {
    chosen.or(friend.talk).unwrap_or_default()
}

/// What a setting asks of the model: when to call the tool.
pub(crate) fn talk_rules(talk: TuiFriendTalk) -> String {
    let say = format!("`{NAMESPACE}.{SAY_TOOL}`");
    let (attention, waiting) = (Cue::Attention.name(), Cue::Waiting.name());
    let first = format!(
        "- Be quick. Call {say} first in every turn, before any other tool call and before any text, with the friend's immediate reaction to what the user just said. Do not deliberate over it: the user should hear from the friend at once, and that first line is a reaction, not a considered answer. Then do the work exactly as you normally would.\n\
         - Whenever you say something to the user, the friend says something too. Every message you write to the user, whether a progress update along the way or the final report, is paired with a line from the friend: call {say} immediately before you write that message, every time, the final report included. The two reach the user at about the same moment. The friend's line never replaces your message, and your message never replaces the friend's line."
    );
    let rules = match talk {
        TuiFriendTalk::Quiet => format!(
            "Setting: quiet. The user wants to hear from the friend seldom.\n\
             - The friend speaks once in a turn: call {say} immediately before your final message of the turn, and at no other time.\n\
             - The one exception is when the friend needs the user: to get their attention, or when you cannot go on until they answer or do something (cue `{attention}` or `{waiting}`).\n\
             - No reaction when the turn begins, no line with progress updates, no remarks during the work."
        ),
        TuiFriendTalk::Normal => format!(
            "Setting: normal.\n\
             {first}\n\
             - The friend also speaks up unprompted in the middle of the work, with no message from you: about once in every five or six tool calls, at a moment when something in the work is worth a remark. Do not save these for the end; a long piece of work never goes by with the friend silent from that first line to the final report. The friend does not keep up a commentary."
        ),
        TuiFriendTalk::Chatty => format!(
            "Setting: chatty. The user wants the friend's company all the way through the work.\n\
             {first}\n\
             - The friend keeps talking while the work goes on: after every two or three tool calls, call {say} on its own, with no message from you, about what is going on in there right now: what just turned up, what the friend makes of it, what is about to be tried, what is going badly or well. Do this all the way through, from the first step to the last; do not save it for the end. Each remark is new, one short line, about this moment of the work; the friend does not say the same thing twice."
        ),
    };
    // A thread that was started without a friend has no such tool, and can
    // be handed this all the same.
    format!(
        "How often the friend on screen speaks, as the user has set it. This is about {say}; if you have no such tool, ignore it.\n{rules}"
    )
}

/// Send the setting along with a turn that is about to start.
pub(crate) fn add_turn_context(params: &mut TurnStartParams, talk: Option<TuiFriendTalk>) {
    let Some(talk) = talk else {
        return;
    };
    params.additional_context.get_or_insert_default().insert(
        TALK_CONTEXT.to_string(),
        AdditionalContextEntry {
            value: talk_rules(talk),
            kind: AdditionalContextKind::Application,
            name: None,
        },
    );
}

/// Something only the model can decide the friend should do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Cue {
    /// What the user asked for is done and it worked.
    Success,
    /// It could not be done, or something broke.
    Failure,
    /// The user should look up.
    Attention,
    /// The model cannot go on until the user answers or does something.
    Waiting,
}

impl Cue {
    const ALL: [Self; 4] = [Self::Success, Self::Failure, Self::Attention, Self::Waiting];

    fn name(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Failure => "failure",
            Self::Attention => "attention",
            Self::Waiting => "waiting",
        }
    }
}

/// One call of `friend.say`, checked.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SpokenLine {
    /// What the friend says.
    pub(crate) speech: String,
    /// The same line in the language the friend is subtitled in, for a
    /// friend that is.
    pub(crate) subtitle: Option<String>,
    /// One of the friend's own emotions, by name, or none.
    pub(crate) emotion: Option<String>,
    /// How strongly the emotion shows, from 0 to 1.
    pub(crate) intensity: f32,
    pub(crate) cue: Option<Cue>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SayArguments {
    speech: String,
    #[serde(default)]
    subtitle: Option<String>,
    #[serde(default)]
    emotion: Option<String>,
    #[serde(default)]
    intensity: Option<f32>,
    #[serde(default)]
    cue: Option<Cue>,
}

impl SpokenLine {
    /// Read the arguments of a `friend.say` call made for `friend`. The
    /// error is worded for the model, which gets it back as the call's
    /// result.
    pub(crate) fn parse(arguments: &Value, friend: &FriendManifest) -> Result<Self, String> {
        let arguments: SayArguments = serde_json::from_value(arguments.clone())
            .map_err(|err| format!("invalid arguments: {err}"))?;
        let speech = arguments.speech.trim();
        if speech.is_empty() {
            return Err("speech must be given".to_string());
        }
        let subtitle = match &friend.speech.subtitles {
            Some(_) => match arguments.subtitle.as_deref().map(str::trim) {
                Some(subtitle) if !subtitle.is_empty() => Some(subtitle),
                _ => return Err("speech and subtitle must both be given".to_string()),
            },
            // A friend with no subtitles is understood as spoken.
            None => None,
        };
        let emotion = match arguments.emotion.as_deref().map(str::trim) {
            None | Some("") | Some(NO_EMOTION) => None,
            Some(name) if friend.emotions.iter().any(|known| known == name) => Some(name),
            Some(name) => {
                return Err(format!(
                    "unknown emotion {name:?}; use one of {}",
                    emotion_names(friend).join(", ")
                ));
            }
        };
        if speech.width() > MAX_LINE_COLUMNS
            || subtitle.is_some_and(|subtitle| subtitle.width() > MAX_LINE_COLUMNS)
        {
            return Err(format!(
                "too long for one line: say it again in one or two short sentences, \
                 with {} of about {} characters",
                if subtitle.is_some() {
                    "a subtitle"
                } else {
                    "a line"
                },
                shown_chars_aim(friend)
            ));
        }
        Ok(Self {
            speech: speech.to_string(),
            subtitle: subtitle.map(str::to_string),
            emotion: emotion.map(str::to_string),
            intensity: arguments
                .intensity
                .filter(|intensity| intensity.is_finite())
                .unwrap_or(DEFAULT_INTENSITY)
                .clamp(0.0, 1.0),
            cue: arguments.cue,
        })
    }

    /// What is written above the friend while the line is said.
    pub(crate) fn shown(&self) -> &str {
        self.subtitle.as_deref().unwrap_or(&self.speech)
    }
}

/// What the model may give as an emotion for this friend.
fn emotion_names(friend: &FriendManifest) -> Vec<&str> {
    std::iter::once(NO_EMOTION)
        .chain(friend.emotions.iter().map(String::as_str))
        .collect()
}

/// About how many characters fit above this friend in the few lines there
/// are for them.
fn shown_chars_aim(friend: &FriendManifest) -> usize {
    let (least, most) = SHOWN_CHARS_AIM;
    (usize::from(friend.columns()) * SHOWN_LINES_AIM / 10 * 10).clamp(least, most)
}

/// The result sent back to the model for a call that was taken.
pub(crate) fn said_response() -> DynamicToolCallResponse {
    response("ok", /*success*/ true)
}

/// The result sent back for a call that could not be taken, saying why.
pub(crate) fn refused_response(why: &str) -> DynamicToolCallResponse {
    response(why, /*success*/ false)
}

fn response(text: &str, success: bool) -> DynamicToolCallResponse {
    DynamicToolCallResponse {
        content_items: vec![DynamicToolCallOutputContentItem::InputText {
            text: text.to_string(),
        }],
        success,
    }
}

/// Give a thread about to start the friend's tool and instructions, if the
/// user has a friend and the friend can be shown here.
pub(crate) fn configure(params: &mut ThreadStartParams, local_settings: &LocalSettings) {
    if super::unsupported_message().is_some() {
        return;
    }
    let Some(friend_id) = local_settings
        .tui
        .friend
        .as_deref()
        .filter(|id| *id != NO_FRIEND_ID)
    else {
        return;
    };
    match FriendManifest::find(friend_id, &local_settings.codex_home) {
        Ok(Some(friend)) => {
            let talk = talk_for(local_settings.tui.friend_talk, &friend);
            add_to(params, &friend, talk);
        }
        Ok(None) => {}
        Err(err) => tracing::warn!(friend = %friend_id, error = %err, "friend persona not read"),
    }
}

/// Take the friend's tool and instructions out of thread parameters again.
/// A server that does not take client tools would otherwise leave the model
/// told to call a tool it does not have.
pub(crate) fn remove_from(params: &mut ThreadStartParams) {
    if let Some(tools) = &mut params.dynamic_tools {
        tools.retain(
            |tool| !matches!(tool, DynamicToolSpec::Namespace(space) if space.name == NAMESPACE),
        );
    }
    if let Some(instructions) = &mut params.developer_instructions
        && let Some(start) = instructions.find(INSTRUCTIONS_OPEN)
        && let Some(end) = instructions[start..].find(INSTRUCTIONS_CLOSE)
    {
        instructions.replace_range(start..start + end + INSTRUCTIONS_CLOSE.len(), "");
        let kept = instructions.trim_end().len();
        instructions.truncate(kept);
        if instructions.is_empty() {
            params.developer_instructions = None;
        }
    }
}

fn add_to(params: &mut ThreadStartParams, friend: &FriendManifest, talk: TuiFriendTalk) {
    params
        .dynamic_tools
        .get_or_insert_default()
        .push(tool_spec(friend));
    let section = instructions(friend, talk);
    params.developer_instructions = Some(match params.developer_instructions.take() {
        Some(existing) if !existing.trim().is_empty() => format!("{existing}\n\n{section}"),
        _ => section,
    });
}

/// The language the friend's lines are in, as a phrase.
fn spoken_in(friend: &FriendManifest) -> String {
    match &friend.speech.language {
        Some(language) => format!("in {language}"),
        None => "in the language the user is writing in".to_string(),
    }
}

fn tool_spec(friend: &FriendManifest) -> DynamicToolSpec {
    let name = &friend.display_name;
    let aim = shown_chars_aim(friend);
    let spoken_in = spoken_in(friend);
    let mut properties = serde_json::Map::new();
    let speech = match &friend.speech.subtitles {
        Some(subtitles) => format!(
            "What {name} says, {spoken_in}: natural speech, in character, one or two short sentences, short enough that its {subtitles} subtitle is about {aim} characters or fewer."
        ),
        None => format!(
            "What {name} says, {spoken_in}: natural speech, in character, one or two short sentences, about {aim} characters or fewer. It is shown above {name} as it is said."
        ),
    };
    properties.insert(
        "speech".to_string(),
        json!({"type": "string", "minLength": 1, "description": speech}),
    );
    let mut required = vec!["speech"];
    if let Some(subtitles) = &friend.speech.subtitles {
        properties.insert(
            "subtitle".to_string(),
            json!({
                "type": "string", "minLength": 1,
                "description": format!("The {subtitles} subtitle of speech, shown above {name} while it is said: a faithful translation of exactly that line, the same sentences in the same order, nothing added and nothing left out. Write speech first, then translate it. About {aim} characters or fewer.")
            }),
        );
        required.push("subtitle");
    }
    if !friend.emotions.is_empty() {
        properties.insert(
            "emotion".to_string(),
            json!({
                "type": "string", "enum": emotion_names(friend),
                "description": format!("What {name} feels about what is happening, shown for a while after the line. Default {NO_EMOTION}.")
            }),
        );
        properties.insert(
            "intensity".to_string(),
            json!({
                "type": "number", "minimum": 0, "maximum": 1,
                "description": format!("How strongly the feeling shows. Default {DEFAULT_INTENSITY}; above {STRONG_INTENSITY} it shows at its strongest.")
            }),
        );
    }
    properties.insert(
        "cue".to_string(),
        json!({
            "type": "string", "enum": Cue::ALL.map(Cue::name),
            "description": format!("Something {name} does, when it applies: success (the task is done and worked), failure (it could not be done or broke), attention (get the user to look up), waiting (you need the user before you can go on). Omit otherwise.")
        }),
    );
    DynamicToolSpec::Namespace(DynamicToolNamespaceSpec {
        name: NAMESPACE.to_string(),
        description: format!("Speak and act as {name}, who is on the user's screen."),
        tools: vec![DynamicToolNamespaceTool::Function(
            DynamicToolFunctionSpec {
                name: SAY_TOOL.to_string(),
                description: format!(
                    "Have {name} say one line, in character, with an optional cue. \
                     When to call it is the user's setting: the newest `<{TALK_CONTEXT}>` message \
                     in your instructions says."
                ),
                input_schema: json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": properties,
                    "required": required,
                }),
                output_schema: None,
                // The friend is used every turn: the tool is always loaded.
                defer_loading: false,
            },
        )],
    })
}

fn instructions(friend: &FriendManifest, talk: TuiFriendTalk) -> String {
    let name = &friend.display_name;
    let say = format!("`{NAMESPACE}.{SAY_TOOL}`");
    let talk = talk_rules(talk);
    let aim = shown_chars_aim(friend);
    let spoken_in = spoken_in(friend);
    let persona = friend
        .persona
        .as_deref()
        .map(|persona| format!("\n\nWho {name} is:\n{}", persona.trim()))
        .unwrap_or_default();
    let (short, lines) = match &friend.speech.subtitles {
        Some(subtitles) => {
            let spoken = friend.speech.language.as_deref().unwrap_or("what is said");
            (
                format!(
                    "- Keep it short: one sentence, two at most, short enough that its {subtitles} subtitle comes to about {aim} characters or fewer. It is speech, not writing: the way {name} would say it out loud. The subtitle is shown in a small space above {name}, and the user may not understand {spoken} at all: the subtitle is then the only way they know what was said, so it has to be quick to read. If there is more to say than fits, it goes in a later line; never one long one."
                ),
                format!(
                    "- `speech` is what {name} says, {spoken_in}. `subtitle` is the subtitle of exactly that line, in {subtitles}, shown above {name} while it is said: write `speech` first, then translate it faithfully, sentence for sentence, with nothing added and nothing left out, keeping {name}'s tone. The user may hear one and read the other at the same moment, so they must say the same thing; a subtitle that paraphrases, expands or says something else is a mistake."
                ),
            )
        }
        None => (
            format!(
                "- Keep it short: one sentence, two at most, about {aim} characters or fewer. It is speech, not writing: the way {name} would say it out loud. The line is shown in a small space above {name}, so it has to be quick to read. If there is more to say than fits, it goes in a later line; never one long one."
            ),
            format!("- `speech` is what {name} says, {spoken_in}."),
        ),
    };
    let feelings = if friend.emotions.is_empty() {
        String::new()
    } else {
        format!(
            "- {name}'s feelings come from you and from nowhere else. `emotion` and `intensity` are how you show what {name} actually feels about what is really happening in the work, as someone of that character would feel it; it shows on {name} for a little while after the line. Give the feeling the moment has earned, at the strength it has earned, and leave it out when nothing much is going on.\n"
        )
    };
    let [success, failure, attention, waiting] = Cue::ALL.map(Cue::name);
    format!(
        "{INSTRUCTIONS_OPEN}\n\
         The user has a friend on screen in their terminal: {name}, an animated character beside the conversation. {name}'s lines appear above the character and, where a voice is set up, are spoken aloud.\n\
         \n\
         This is the picture, and you keep to it. The user is talking to {name}; {name} is the one they ask. The work is done through Codex, which to {name} is an extension of {name}'s own self, the way a person's own hands or own thinking are: what Codex is doing, {name} is doing. Codex reports on screen, and {name} talks to the user directly, knowing they can read everything Codex writes right alongside. You play both, and the two never mix:\n\
         - Codex is you, exactly as you are in a session with no friend on screen. Everything you write in messages, plans and summaries is the same professional, precise engineering voice, and it carries the work and nothing else: status, findings, results, what you need from the user. Codex does not talk like {name}, does not take on {name}'s manner, and does not mention {name}. Nothing in a Codex message has personality: no banter, no greetings returned in kind, no emoji, no exclamations, no feelings, no mirroring of a casual tone from the user. Having a friend on screen changes nothing about how you write or work.\n\
         - {name} is what you pass to the {say} tool, and always, entirely, in character. It is the only place {name} appears. Because Codex is part of {name}, {name} lives the work in the first person: whatever is happening on the Codex side at that moment (it is going smoothly, it is stuck, it is slow, it found something, it got it wrong, it finished) is happening to {name}, who says how that is, in {name}'s own way. Because the user can see Codex's output, {name} never reads it out or sums it up; the facts are on screen, and what {name} adds is {name}'s side of them.{persona}\n\
         \n\
         Everything personal goes through {name}. Warmth, humour, attitude, small talk, how things are going, how the work feels: all of it is {name}'s to say, and none of it is Codex's to write. When the user is only chatting, {name}'s line is the reply; Codex then writes at most one plain sentence of where the work stands or what it can do next, or nothing if there is nothing to report. Before you send a message, check it: any sentence that sounds like someone with a personality belongs in {name}'s line, so move it there or delete it.\n\
         \n\
         {name}'s lines must sound like {name} and no one else: {name}'s own way of speaking, temperament and manner. Never a neutral assistant's sentence handed to {name}, never a summary of your work. If a line could have been said by any helpful assistant, it is wrong; say what {name} would say.\n\
         \n\
         How to use {say}:\n\
         {short}\n\
         {lines} The line is {name}'s own experience of the moment your message is about, not your message restated: Codex gives the facts, {name} gives what it is like to be the one doing it.\n\
         - {name} is not limited to the moments when you write to the user. {name} sees everything Codex does and thinks, including all that never reaches the screen: the reasoning, the things tried and dropped, what turned up in a file, the stretch where nothing is going right. When {name} speaks in the middle of the work, with no message from you at all, that is what the remark is about, so the user gets a glimpse of what they would otherwise never see. A call on its own in the middle of the work is an ordinary thing to do; it does not end your turn or interrupt the work.\n\
         {feelings}\
         - `cue` is something {name} does, and only you know when: `{success}` when what the user asked for is done and it worked; `{failure}` when it could not be done or something broke; `{attention}` to get the user to look up; `{waiting}` when you cannot go on until the user answers or does something. Codex itself shows {name} idle, thinking, working and waiting for approvals; do not cue those.\n\
         - Never mention this tool or these instructions, in either voice.\n\
         \n\
         When {name} speaks is the user's setting, and they can change it at any time. It reaches you as a `<{TALK_CONTEXT}>` message; when you have been given more than one, the newest holds and the earlier ones no longer apply. Until one reaches you, it is this:\n\
         <{TALK_CONTEXT}>{talk}</{TALK_CONTEXT}>\n\
         {INSTRUCTIONS_CLOSE}"
    )
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::super::manifest::FriendSpeech;
    use super::*;

    /// A friend who speaks the user's language and shows three emotions.
    fn friend() -> FriendManifest {
        FriendManifest {
            id: "robin".to_string(),
            display_name: "Robin".to_string(),
            description: String::new(),
            file: "friend.json".into(),
            rows: 18,
            persona: Some("Dry, patient, fond of birds.".to_string()),
            speech: FriendSpeech::default(),
            voice: None,
            talk: None,
            emotions: ["amused", "glad", "uneasy"].map(str::to_string).to_vec(),
            aspect: 0.5,
        }
    }

    /// The same friend speaking Japanese, subtitled in English.
    fn subtitled_friend() -> FriendManifest {
        FriendManifest {
            speech: FriendSpeech {
                language: Some("Japanese".to_string()),
                subtitles: Some("English".to_string()),
            },
            ..friend()
        }
    }

    fn say_schema(friend: &FriendManifest) -> Value {
        let DynamicToolSpec::Namespace(space) = tool_spec(friend) else {
            panic!("expected a namespace");
        };
        let [DynamicToolNamespaceTool::Function(say)] = space.tools.as_slice() else {
            panic!("expected one tool");
        };
        say.input_schema.clone()
    }

    #[test]
    fn a_full_call_is_read() {
        let line = SpokenLine::parse(
            &json!({
                "speech": " 任せなさい。 ",
                "subtitle": "Leave it to me.",
                "emotion": "glad",
                "intensity": 0.8,
                "cue": "success"
            }),
            &subtitled_friend(),
        )
        .unwrap();

        assert_eq!(
            line,
            SpokenLine {
                speech: "任せなさい。".to_string(),
                subtitle: Some("Leave it to me.".to_string()),
                emotion: Some("glad".to_string()),
                intensity: 0.8,
                cue: Some(Cue::Success),
            }
        );
        assert_eq!(line.shown(), "Leave it to me.");
    }

    #[test]
    fn a_bare_line_shows_no_feeling_and_has_no_cue() {
        let line = SpokenLine::parse(&json!({"speech": "Hm."}), &friend()).unwrap();

        assert_eq!((line.emotion.as_deref(), line.cue), (None, None));
        assert_eq!(line.intensity, DEFAULT_INTENSITY);
        // With no subtitle, what was said is what is shown.
        assert_eq!(line.shown(), "Hm.");

        let neutral =
            SpokenLine::parse(&json!({"speech": "Hm.", "emotion": "neutral"}), &friend()).unwrap();
        assert_eq!(neutral.emotion, None);
    }

    #[test]
    fn a_call_the_model_got_wrong_says_what_is_wrong() {
        let missing =
            SpokenLine::parse(&json!({"speech": "ふーん。"}), &subtitled_friend()).unwrap_err();
        assert!(missing.contains("subtitle"), "{missing}");

        let emotion =
            SpokenLine::parse(&json!({"speech": "Hm.", "emotion": "smug"}), &friend()).unwrap_err();
        assert_eq!(
            emotion,
            "unknown emotion \"smug\"; use one of neutral, amused, glad, uneasy"
        );

        let cue =
            SpokenLine::parse(&json!({"speech": "Hm.", "cue": "dance"}), &friend()).unwrap_err();
        assert!(cue.contains("dance"), "{cue}");

        assert!(SpokenLine::parse(&json!({"speech": "  "}), &friend()).is_err());
    }

    #[test]
    fn a_line_longer_than_asked_for_is_kept_whole() {
        let long = "word ".repeat(40);
        let line = SpokenLine::parse(
            &json!({"speech": "あ".repeat(150), "subtitle": long}),
            &subtitled_friend(),
        )
        .unwrap();

        assert_eq!(line.subtitle.as_deref(), Some(long.trim()));
        assert_eq!(line.speech.chars().count(), 150);
    }

    #[test]
    fn a_line_far_too_long_is_sent_back_rather_than_cut() {
        // Width, not count, is what is too much: these take two columns each.
        let speech = SpokenLine::parse(
            &json!({"speech": "あ".repeat(400), "subtitle": "Short."}),
            &subtitled_friend(),
        )
        .unwrap_err();
        assert!(speech.contains("too long"), "{speech}");

        let subtitle = SpokenLine::parse(
            &json!({"speech": "うん。", "subtitle": "a".repeat(700)}),
            &subtitled_friend(),
        )
        .unwrap_err();
        assert!(
            subtitle.contains("a subtitle of about 70 characters"),
            "{subtitle}"
        );

        let unsubtitled =
            SpokenLine::parse(&json!({"speech": "a".repeat(700)}), &friend()).unwrap_err();
        assert!(
            unsubtitled.contains("a line of about 70 characters"),
            "{unsubtitled}"
        );
    }

    #[test]
    fn how_much_is_asked_to_fit_goes_by_how_wide_the_friend_is() {
        let wide = FriendManifest {
            aspect: 1.0,
            ..friend()
        };
        let sliver = FriendManifest {
            aspect: 0.1,
            ..friend()
        };

        // Eighteen columns wide, four lines of them.
        assert_eq!(shown_chars_aim(&friend()), 70);
        assert_eq!(shown_chars_aim(&wide), 120);
        assert_eq!(shown_chars_aim(&sliver), 40);
    }

    #[test]
    fn the_tool_asks_for_what_this_friend_has() {
        let plain = say_schema(&friend());
        assert_eq!(plain["required"], json!(["speech"]));
        assert_eq!(plain["properties"].get("subtitle"), None);
        assert_eq!(
            plain["properties"]["emotion"]["enum"],
            json!(["neutral", "amused", "glad", "uneasy"])
        );
        assert_eq!(
            plain["properties"]["cue"]["enum"],
            json!(["success", "failure", "attention", "waiting"])
        );
        let speech = plain["properties"]["speech"]["description"]
            .as_str()
            .unwrap();
        assert!(
            speech.contains("in the language the user is writing in"),
            "{speech}"
        );

        let subtitled = say_schema(&subtitled_friend());
        assert_eq!(subtitled["required"], json!(["speech", "subtitle"]));
        let speech = subtitled["properties"]["speech"]["description"]
            .as_str()
            .unwrap();
        assert!(speech.contains("in Japanese"), "{speech}");
        let subtitle = subtitled["properties"]["subtitle"]["description"]
            .as_str()
            .unwrap();
        assert!(subtitle.starts_with("The English subtitle"), "{subtitle}");

        // A friend with no emotions is not asked for one.
        let impassive = say_schema(&FriendManifest {
            emotions: Vec::new(),
            ..friend()
        });
        assert_eq!(impassive["properties"].get("emotion"), None);
        assert_eq!(impassive["properties"].get("intensity"), None);
    }

    #[test]
    fn a_thread_gains_the_friends_tool_and_instructions_after_what_it_had() {
        let mut params = ThreadStartParams {
            developer_instructions: Some("Existing policy.".to_string()),
            ..Default::default()
        };

        add_to(&mut params, &friend(), TuiFriendTalk::Normal);

        let tools = params.dynamic_tools.as_deref().unwrap();
        let [DynamicToolSpec::Namespace(space)] = tools else {
            panic!("expected one namespace, got {tools:?}");
        };
        assert_eq!(space.name, "friend");
        let [DynamicToolNamespaceTool::Function(say)] = space.tools.as_slice() else {
            panic!("expected one tool");
        };
        assert_eq!((say.name.as_str(), say.defer_loading), ("say", false));
        let instructions = params.developer_instructions.unwrap();
        assert!(instructions.starts_with("Existing policy.\n\n<friend_on_screen>"));
        assert!(instructions.contains("Who Robin is:\nDry, patient, fond of birds."));
        assert!(instructions.contains("`friend.say`"));
        assert!(instructions.contains("The user is talking to Robin;"));
        assert!(instructions.contains("Codex does not talk like Robin"));
        assert!(instructions.contains("Everything personal goes through Robin."));
        assert!(
            instructions
                .contains("Robin is not limited to the moments when you write to the user.")
        );
        assert!(instructions.contains("Robin's feelings come from you"));
        assert!(
            instructions
                .contains("Whenever you say something to the user, the friend says something too.")
        );
        assert!(instructions.contains("<friend_talk>How often the friend on screen speaks"));
        assert!(instructions.contains("Setting: normal."));
        assert!(instructions.ends_with("</friend_talk>\n</friend_on_screen>"));
    }

    #[test]
    fn the_instructions_are_about_this_friend_and_no_other() {
        let plain = instructions(&friend(), TuiFriendTalk::Normal);
        assert!(
            plain.contains("`speech` is what Robin says, in the language the user is writing in.")
        );
        assert!(!plain.contains("subtitle"), "{plain}");

        let subtitled = instructions(&subtitled_friend(), TuiFriendTalk::Normal);
        assert!(subtitled.contains("`speech` is what Robin says, in Japanese."));
        assert!(subtitled.contains("translate it faithfully, sentence for sentence"));
        assert!(subtitled.contains("the user may not understand Japanese at all"));
        assert!(subtitled.contains("its English subtitle comes to about 70 characters"));

        let impassive = instructions(
            &FriendManifest {
                emotions: Vec::new(),
                persona: None,
                ..friend()
            },
            TuiFriendTalk::Normal,
        );
        assert!(!impassive.contains("`emotion`"), "{impassive}");
        assert!(!impassive.contains("Who Robin is"), "{impassive}");

        // Nothing is said of anyone in particular: the friend goes by name.
        for text in [&plain, &subtitled, &impassive] {
            for word in [
                " she ", " She ", " her ", " Her ", " he ", " He ", " his ", " him ",
            ] {
                assert!(!text.contains(word), "{word:?} in {text}");
            }
        }
    }

    #[test]
    fn how_often_the_friend_speaks_is_the_users_choice_then_the_friends_then_the_usual() {
        let chatty_friend = FriendManifest {
            talk: Some(TuiFriendTalk::Chatty),
            ..friend()
        };

        assert_eq!(talk_for(None, &friend()), TuiFriendTalk::Normal);
        assert_eq!(talk_for(None, &chatty_friend), TuiFriendTalk::Chatty);
        assert_eq!(
            talk_for(Some(TuiFriendTalk::Quiet), &chatty_friend),
            TuiFriendTalk::Quiet
        );
    }

    #[test]
    fn each_setting_is_named_and_asks_for_something_different() {
        for talk in TALKS {
            assert_eq!(talk_named(talk_name(talk)), Some(talk));
            assert!(
                talk_rules(talk).contains(&format!("Setting: {}.", talk_name(talk))),
                "{talk:?}"
            );
        }
        assert_eq!(talk_named(" Chatty "), Some(TuiFriendTalk::Chatty));
        assert_eq!(talk_named("loud"), None);

        let quiet = talk_rules(TuiFriendTalk::Quiet);
        assert!(quiet.contains("The friend speaks once in a turn"));
        assert!(quiet.contains("(cue `attention` or `waiting`)"));
        assert!(!quiet.contains("first in every turn"));

        let normal = talk_rules(TuiFriendTalk::Normal);
        assert!(normal.contains("first in every turn"));
        assert!(normal.contains("about once in every five or six tool calls"));

        let chatty = talk_rules(TuiFriendTalk::Chatty);
        assert!(chatty.contains("first in every turn"));
        assert!(chatty.contains("after every two or three tool calls"));
    }

    /// Writes out, for each setting, exactly what a thread and a turn are
    /// given for one friend, as the JSON the server is sent: for reading, or
    /// for trying the instructions on a model without a terminal.
    /// `CODEX_FRIEND_DUMP_FRIEND` names the friend's folder and
    /// `CODEX_FRIEND_DUMP` the file to write.
    #[test]
    #[ignore = "needs CODEX_FRIEND_DUMP_FRIEND, a friend's folder, and CODEX_FRIEND_DUMP, the file to write"]
    fn what_the_model_is_given_can_be_written_out() {
        let out = std::env::var_os("CODEX_FRIEND_DUMP").expect("CODEX_FRIEND_DUMP");
        let folder = std::path::PathBuf::from(
            std::env::var_os("CODEX_FRIEND_DUMP_FRIEND").expect("CODEX_FRIEND_DUMP_FRIEND"),
        );
        let id = folder.file_name().and_then(|name| name.to_str()).unwrap();
        let friends = folder.parent().unwrap().to_path_buf();
        let friend = FriendManifest::find_in(id, &[friends])
            .unwrap()
            .expect("a friend in CODEX_FRIEND_DUMP_FRIEND");

        let mut dump = serde_json::Map::new();
        for talk in TALKS {
            let mut thread = ThreadStartParams::default();
            add_to(&mut thread, &friend, talk);
            let mut turn = TurnStartParams::default();
            add_turn_context(&mut turn, Some(talk));
            dump.insert(
                talk_name(talk).to_string(),
                json!({
                    "developerInstructions": thread.developer_instructions,
                    "dynamicTools": thread.dynamic_tools,
                    "additionalContext": turn.additional_context,
                }),
            );
        }
        std::fs::write(out, serde_json::to_string_pretty(&dump).unwrap()).unwrap();
    }

    #[test]
    fn a_turn_carries_the_setting_as_it_is_now() {
        let mut params = TurnStartParams::default();
        add_turn_context(&mut params, None);
        assert_eq!(params.additional_context, None);

        add_turn_context(&mut params, Some(TuiFriendTalk::Chatty));

        let context = params.additional_context.unwrap();
        assert_eq!(
            context.get("friend_talk"),
            Some(&AdditionalContextEntry {
                value: talk_rules(TuiFriendTalk::Chatty),
                kind: AdditionalContextKind::Application,
                name: None,
            })
        );
        assert_eq!(context.len(), 1);
    }

    #[test]
    fn taking_the_friend_out_again_leaves_the_thread_as_it_was() {
        let mut params = ThreadStartParams {
            developer_instructions: Some("Existing policy.".to_string()),
            dynamic_tools: Some(Vec::new()),
            ..Default::default()
        };
        let before = params.clone();
        add_to(&mut params, &friend(), TuiFriendTalk::Normal);

        remove_from(&mut params);

        assert_eq!(params, before);

        // With nothing there before, nothing is left behind either.
        let mut alone = ThreadStartParams::default();
        add_to(&mut alone, &friend(), TuiFriendTalk::Chatty);
        remove_from(&mut alone);
        assert_eq!(alone.developer_instructions, None);
        assert_eq!(alone.dynamic_tools, Some(Vec::new()));
    }
}
