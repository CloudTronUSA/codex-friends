//! Chooses what the character does from what is going on.
//!
//! A director turns a situation and a mood into a [`Directive`]: which action
//! to play, how fast and how broadly, and which face to wear. What it chooses
//! from is the character's own: the friend file says which action each
//! situation plays, which emotions the character has and how each looks. The
//! director only selects and adjusts; the body of the work is in the actions.

use std::collections::BTreeMap;

use anyhow::Result;
use anyhow::bail;
use serde::Deserialize;

use crate::config::CharacterConfig;
use crate::config::EmotionId;

/// Intensity above which an emotion is shown with its strong face.
pub const STRONG_INTENSITY: f32 = 0.6;

/// What the assistant is currently doing, as far as the character is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Situation {
    Idle,
    Thinking,
    Working,
    /// Blocked until the user answers something.
    Waiting,
    Success,
    Failure,
    Greeting,
}

impl Situation {
    pub const ALL: [Self; 7] = [
        Self::Idle,
        Self::Thinking,
        Self::Working,
        Self::Waiting,
        Self::Success,
        Self::Failure,
        Self::Greeting,
    ];

    /// The situation's name in a friend file, which is also the name of the
    /// action it plays when the file says nothing else.
    pub fn name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Thinking => "thinking",
            Self::Working => "working",
            Self::Waiting => "waiting",
            Self::Success => "success",
            Self::Failure => "failure",
            Self::Greeting => "greeting",
        }
    }
}

/// What the character feels, and how strongly it shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mood {
    /// One of the character's own emotions, or none.
    pub emotion: Option<EmotionId>,
    /// From 0 to 1.
    pub intensity: f32,
}

impl Mood {
    pub const NEUTRAL: Self = Self {
        emotion: None,
        intensity: 0.0,
    };
}

/// What the animator should do next.
#[derive(Clone, Debug, PartialEq)]
pub struct Directive {
    pub action: String,
    /// Playback rate; 1 is as authored.
    pub speed: f32,
    /// Scale on the action's motion; 1 is as authored.
    pub amplitude: f32,
    pub eyes: String,
    pub mouth: String,
}

/// What one situation plays, worked out against the actions there are.
#[derive(Clone, Debug)]
struct Scene {
    action: String,
    while_speaking: Option<String>,
    eyes: String,
    mouth: String,
    /// Whether the situation has an action of its own, rather than standing
    /// in what `idle` plays.
    own: bool,
}

/// The situation picks the action, the mood picks the face and nudges the
/// speed and breadth of motion, all as the character's friend file has them.
#[derive(Clone, Debug)]
pub struct Director {
    config: CharacterConfig,
    scenes: BTreeMap<Situation, Scene>,
}

impl Director {
    /// A director for a character, given the names of the actions it has.
    ///
    /// A situation the friend file leaves out plays the action of its own
    /// name if there is one and otherwise what `idle` plays, so a character
    /// with few actions still has something to do in every situation. An
    /// action the file does name has to exist.
    pub fn new<'a>(
        config: &CharacterConfig,
        actions: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self> {
        let actions: Vec<&str> = actions.into_iter().collect();
        let (default_eyes, default_mouth) = match &config.model.face {
            Some(face) => (face.eyes.default.clone(), face.mouth.default.clone()),
            None => (String::new(), String::new()),
        };
        let named = |situation: Situation, action: &Option<String>| -> Result<Option<String>> {
            match action {
                Some(action) if actions.contains(&action.as_str()) => Ok(Some(action.clone())),
                Some(action) => bail!(
                    "situation {} plays {action:?}, which is not among the actions: {}",
                    situation.name(),
                    actions.join(", ")
                ),
                None => Ok(None),
            }
        };
        let own_name = |situation: Situation| {
            actions
                .contains(&situation.name())
                .then(|| situation.name().to_string())
        };
        let staged = |situation: Situation| config.motion.situations.get(&situation);

        let idle = Situation::Idle;
        let Some(idle_action) =
            named(idle, &staged(idle).and_then(|s| s.action.clone()))?.or_else(|| own_name(idle))
        else {
            bail!(
                "there is no action for the idle situation: name one in motion.situations.idle, \
                 or call one \"idle\""
            );
        };
        let mut scenes = BTreeMap::new();
        for situation in Situation::ALL {
            let staging = staged(situation);
            let action = named(situation, &staging.and_then(|s| s.action.clone()))?
                .or_else(|| own_name(situation));
            let while_speaking = named(situation, &staging.and_then(|s| s.while_speaking.clone()))?;
            scenes.insert(
                situation,
                Scene {
                    own: action.is_some(),
                    action: action.unwrap_or_else(|| idle_action.clone()),
                    while_speaking,
                    eyes: staging
                        .and_then(|s| s.eyes.clone())
                        .unwrap_or_else(|| default_eyes.clone()),
                    mouth: staging
                        .and_then(|s| s.mouth.clone())
                        .unwrap_or_else(|| default_mouth.clone()),
                },
            );
        }
        Ok(Self {
            config: config.clone(),
            scenes,
        })
    }

    /// Whether a situation has an action of its own. One that has not is
    /// not worth interrupting anything for.
    pub fn plays(&self, situation: Situation) -> bool {
        self.scenes.get(&situation).is_some_and(|scene| scene.own)
    }

    pub fn direct(&self, situation: Situation, mood: Mood, speaking: bool) -> Directive {
        let intensity = mood.intensity.clamp(0.0, 1.0);
        let emotion = mood
            .emotion
            .and_then(|id| self.config.motion.emotion_config(id));
        let Some(scene) = self.scenes.get(&situation) else {
            // Every situation was given a scene when the director was made.
            return Directive {
                action: String::new(),
                speed: 1.0,
                amplitude: 1.0,
                eyes: String::new(),
                mouth: String::new(),
            };
        };
        let action = scene
            .while_speaking
            .as_ref()
            .filter(|_| speaking)
            .unwrap_or(&scene.action);
        // With no emotion to show, the situation sets its own mild face and
        // nothing more. A situation is a fact about the work, not a feeling
        // about it: feelings are shown only when a mood says so.
        let (mut eyes, mut mouth) = (&scene.eyes, &scene.mouth);
        if let Some(emotion) = emotion {
            eyes = emotion.eyes.as_ref().unwrap_or(eyes);
            mouth = emotion.mouth.as_ref().unwrap_or(mouth);
            if let Some(strong) = emotion
                .strong
                .as_ref()
                .filter(|_| intensity > STRONG_INTENSITY)
            {
                eyes = strong.eyes.as_ref().unwrap_or(eyes);
                mouth = strong.mouth.as_ref().unwrap_or(mouth);
            }
        }
        let (speed, amplitude) = emotion.map_or((0.0, 0.0), |e| (e.speed, e.amplitude));
        Directive {
            action: action.clone(),
            speed: 1.0 + speed * intensity,
            amplitude: 1.0 + amplitude * intensity,
            eyes: eyes.clone(),
            mouth: mouth.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    const ACTIONS: [&str; 8] = [
        "idle", "thinking", "working", "waiting", "success", "failure", "greeting", "talking",
    ];

    /// A character with a small face and two emotions.
    fn config(motion: &str) -> CharacterConfig {
        CharacterConfig::from_json(&format!(
            r#"{{
                "model": {{
                    "file": "model.glb",
                    "framing": {{"center": [0, 1, 0], "height": 2.0, "aspect": 0.5}},
                    "face": {{
                        "material": "Face",
                        "cell": [0.25, 0.125],
                        "eyes": {{"rect": [0, 0, 0.25, 0.125], "default": "open",
                                  "cells": {{"open": [0, 0], "soft": [1, 0], "cross": [2, 0], "furious": [3, 0]}}}},
                        "mouth": {{"rect": [0, 0.5, 0.25, 0.625], "default": "closed",
                                   "cells": {{"closed": [0, 0], "smile": [1, 0], "frown": [2, 0], "teeth": [3, 0]}}}}
                    }}
                }},
                "motion": {{
                    "actions": "actions.json",
                    "emotions": {{
                        "annoyed": {{"eyes": "cross", "mouth": "frown", "speed": 0.2, "amplitude": 0.15,
                                     "strong": {{"eyes": "furious", "mouth": "teeth"}}}},
                        "worried": {{"eyes": "soft", "speed": -0.15, "amplitude": -0.2}}
                    }}
                    {motion}
                }}
            }}"#
        ))
        .unwrap()
    }

    fn mood(config: &CharacterConfig, emotion: &str, intensity: f32) -> Mood {
        Mood {
            emotion: Some(config.motion.emotion(emotion).unwrap()),
            intensity,
        }
    }

    fn face(directive: &Directive) -> (&str, &str) {
        (directive.eyes.as_str(), directive.mouth.as_str())
    }

    #[test]
    fn a_situation_plays_the_action_of_its_own_name_unless_told_another() {
        let config = config(r#", "situations": {"working": {"action": "thinking"}}"#);
        let director = Director::new(&config, ACTIONS).unwrap();

        for situation in Situation::ALL {
            let directive = director.direct(situation, Mood::NEUTRAL, false);
            let expected = if situation == Situation::Working {
                "thinking"
            } else {
                situation.name()
            };
            assert_eq!(directive.action, expected);
            assert_eq!((directive.speed, directive.amplitude), (1.0, 1.0));
            assert!(director.plays(situation));
        }
    }

    #[test]
    fn a_situation_with_no_action_stands_in_what_idle_plays() {
        let config = config(r#", "situations": {"idle": {"action": "stand"}}"#);
        let director = Director::new(&config, ["stand", "thinking"]).unwrap();

        assert_eq!(
            director
                .direct(Situation::Thinking, Mood::NEUTRAL, false)
                .action,
            "thinking"
        );
        assert_eq!(
            director
                .direct(Situation::Waiting, Mood::NEUTRAL, false)
                .action,
            "stand"
        );
        assert!(director.plays(Situation::Thinking));
        assert!(!director.plays(Situation::Greeting));
    }

    #[test]
    fn an_action_the_file_names_has_to_exist_and_idle_has_to_have_one() {
        let named = config(r#", "situations": {"success": {"action": "cheer"}}"#);
        assert_eq!(
            Director::new(&named, ["idle"]).unwrap_err().to_string(),
            "situation success plays \"cheer\", which is not among the actions: idle"
        );

        let error = Director::new(&config(""), ["stand"]).unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("there is no action for the idle situation"),
            "{error}"
        );
    }

    #[test]
    fn speaking_plays_the_action_a_situation_names_for_it_and_only_there() {
        let config = config(r#", "situations": {"idle": {"whileSpeaking": "talking"}}"#);
        let director = Director::new(&config, ACTIONS).unwrap();

        assert_eq!(
            director.direct(Situation::Idle, Mood::NEUTRAL, true).action,
            "talking"
        );
        assert_eq!(
            director
                .direct(Situation::Idle, Mood::NEUTRAL, false)
                .action,
            "idle"
        );
        assert_eq!(
            director
                .direct(Situation::Working, Mood::NEUTRAL, true)
                .action,
            "working"
        );
    }

    #[test]
    fn mood_sets_the_face_and_scales_motion_with_intensity() {
        let config = config("");
        let director = Director::new(&config, ACTIONS).unwrap();

        let mild = director.direct(Situation::Idle, mood(&config, "annoyed", 0.5), false);
        assert_eq!(face(&mild), ("cross", "frown"));
        assert!((mild.speed - 1.1).abs() < 1e-6);
        assert!((mild.amplitude - 1.075).abs() < 1e-6);

        let strong = director.direct(Situation::Idle, mood(&config, "annoyed", 1.0), false);
        assert_eq!(face(&strong), ("furious", "teeth"));
        assert!((strong.speed - 1.2).abs() < 1e-6);

        let worried = director.direct(Situation::Working, mood(&config, "worried", 1.0), false);
        assert!(worried.speed < 1.0 && worried.amplitude < 1.0);
    }

    #[test]
    fn what_an_emotion_leaves_unsaid_stays_as_the_situation_has_it() {
        let config = config(r#", "situations": {"success": {"mouth": "smile"}}"#);
        let director = Director::new(&config, ACTIONS).unwrap();

        // Worried sets the eyes only: the mouth is the situation's.
        let directive = director.direct(Situation::Success, mood(&config, "worried", 1.0), false);
        assert_eq!(face(&directive), ("soft", "smile"));
    }

    #[test]
    fn with_no_mood_the_face_is_the_situations_or_the_faces_own() {
        let config = config(r#", "situations": {"failure": {"eyes": "soft", "mouth": "frown"}}"#);
        let director = Director::new(&config, ACTIONS).unwrap();

        let failure = director.direct(Situation::Failure, Mood::NEUTRAL, false);
        assert_eq!(face(&failure), ("soft", "frown"));
        let idle = director.direct(Situation::Idle, Mood::NEUTRAL, false);
        assert_eq!(face(&idle), ("open", "closed"));
    }

    #[test]
    fn intensity_is_clamped() {
        let config = config("");
        let director = Director::new(&config, ACTIONS).unwrap();

        let over = director.direct(Situation::Idle, mood(&config, "annoyed", 5.0), false);
        let full = director.direct(Situation::Idle, mood(&config, "annoyed", 1.0), false);

        assert_eq!(over, full);
    }
}
