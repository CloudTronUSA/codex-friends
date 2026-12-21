//! Chat widget helpers for the friend who keeps the user company.

use super::*;
use codex_config::types::TuiFriendTalk;
use codex_config::types::TuiPetAnchor;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

// A friend can finish loading after its ChatWidget is replaced, so load ids
// stay unique across widgets.
static NEXT_FRIEND_LOAD_ID: AtomicU64 = AtomicU64::new(/*v*/ 1);

/// Identifies one load of a friend, so a late result for an earlier choice
/// is not mistaken for the current one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FriendLoadGeneration(u64);

impl ChatWidget {
    fn configured_friend_id(&self) -> Option<&str> {
        self.local_settings
            .tui
            .friend
            .as_deref()
            .filter(|id| *id != crate::friends::NO_FRIEND_ID)
    }

    /// Bring in the friend named in the settings, if not here yet.
    pub(super) fn start_configured_friend_load_if_needed(&mut self) {
        if self.friend.is_some() {
            return;
        }
        let Some(friend_id) = self.configured_friend_id() else {
            return;
        };
        if let Some(message) = crate::friends::unsupported_message() {
            tracing::info!(friend = %friend_id, message, "configured friend not loaded");
            return;
        }
        {
            let friend_id = friend_id.to_owned();
            tracing::info!(friend = %friend_id, "loading configured friend");
            self.start_friend_load(friend_id, /*chosen_now*/ false);
        }
    }

    /// Load a friend off the TUI thread; the result comes back as
    /// [`AppEvent::FriendLoaded`]. `chosen_now` marks a choice the user just
    /// made, which is remembered in `config.toml` once the friend has loaded.
    pub(crate) fn start_friend_load(&mut self, friend_id: String, chosen_now: bool) {
        let generation =
            FriendLoadGeneration(NEXT_FRIEND_LOAD_ID.fetch_add(/*val*/ 1, Ordering::Relaxed));
        self.friend_load_generation = Some(generation);
        let codex_home = self.local_settings.codex_home.clone();
        let animate = self.local_settings.tui.animations;
        let frame_requester = self.frame_requester.clone();
        let app_event_tx = self.app_event_tx.clone();
        let background = crate::terminal_palette::default_bg().map(|(r, g, b)| [r, g, b]);
        let http = self.config.http_client_factory();
        let spawned = std::thread::Builder::new()
            .name("codex-friend-load".to_string())
            .spawn(move || {
                let result = crate::friends::Friend::load(
                    &friend_id,
                    &codex_home,
                    frame_requester,
                    animate,
                    background,
                    http,
                )
                .map_err(|err| format!("{err:#}"));
                app_event_tx.send(AppEvent::FriendLoaded {
                    generation,
                    friend_id,
                    chosen_now,
                    result,
                });
            });
        if let Err(err) = spawned {
            self.friend_load_generation = None;
            self.add_error_message(format!("Failed to load friend: {err}"));
        }
    }

    /// Whether a finished load is the one this widget is still waiting for.
    pub(crate) fn is_current_friend_load(&self, generation: FriendLoadGeneration) -> bool {
        self.friend_load_generation == Some(generation)
    }

    /// Put a loaded friend on screen and record it as the chosen one.
    pub(crate) fn set_friend(&mut self, friend: crate::friends::Friend) {
        self.friend_load_generation = None;
        self.local_settings.tui.friend = Some(friend.id().to_string());
        self.friend = Some(friend);
        self.request_redraw();
    }

    /// Send the friend away and record that the user wants to be alone.
    pub(crate) fn dismiss_friend(&mut self) {
        self.friend_load_generation = None;
        self.local_settings.tui.friend = Some(crate::friends::NO_FRIEND_ID.to_string());
        self.friend = None;
        self.request_redraw();
    }

    /// Take the friend off screen for the rest of this session without
    /// changing who is chosen.
    pub(crate) fn hide_friend_for_session(&mut self) {
        self.friend_load_generation = None;
        self.friend = None;
        self.request_redraw();
    }

    /// How often the friend speaks up: the user's setting, else the friend's own.
    pub(crate) fn friend_talk(&self) -> TuiFriendTalk {
        let chosen = self.local_settings.tui.friend_talk;
        match &self.friend {
            Some(friend) => friend.talk(chosen),
            None => chosen.unwrap_or_default(),
        }
    }

    /// The setting to send along with a turn, when a friend is on screen
    /// to speak.
    pub(crate) fn friend_talk_for_turn(&self) -> Option<TuiFriendTalk> {
        self.friend.as_ref().map(|_| self.friend_talk())
    }

    /// Record how often the user wants to hear from the friend.
    pub(crate) fn set_friend_talk(&mut self, talk: TuiFriendTalk) {
        use crate::friends::persona;

        self.local_settings.tui.friend_talk = Some(talk);
        self.add_info_message(
            format!(
                "Friend talk set to {}: {}",
                persona::talk_name(talk),
                persona::talk_summary(talk)
            ),
            Some("Holds from your next message.".to_string()),
        );
    }

    /// Tell the friend what Codex is doing: idle, thinking, working or
    /// waiting on the user. Success, failure and the rest are the model's
    /// to cue, through `friend.say`.
    pub(super) fn tick_friend(&mut self) {
        use crate::friends::Activity;
        use crate::terminal_program_status::ProgramStatus;

        let Some(friend) = &self.friend else {
            return;
        };
        let activity = match self.desired_program_status() {
            ProgramStatus::Blocked(_) => Activity::Waiting,
            // A command or a tool in progress is work; the rest of a
            // running turn is the model thinking or writing.
            ProgramStatus::Working
                if !self.running_commands.is_empty()
                    || !self.transcript.dynamic_calls.is_empty() =>
            {
                Activity::Working
            }
            ProgramStatus::Working => Activity::Thinking,
            ProgramStatus::Idle | ProgramStatus::Done | ProgramStatus::Error => Activity::Idle,
        };
        friend.set_activity(activity);
    }

    /// Answer a `friend.*` tool call from the model: pass the line to the
    /// friend on screen and say whether it was taken.
    pub(crate) fn friend_tool_call(
        &mut self,
        tool: &str,
        arguments: &serde_json::Value,
    ) -> codex_app_server_protocol::DynamicToolCallResponse {
        use crate::friends::persona;

        if tool != persona::SAY_TOOL {
            return persona::refused_response(&format!("unknown tool {tool:?}"));
        }
        // With no friend on screen the line has nowhere to go, which is no
        // fault of the model's.
        let Some(friend) = &self.friend else {
            return persona::said_response();
        };
        match persona::SpokenLine::parse(arguments, friend.manifest()) {
            Ok(line) => {
                friend.say(&line);
                self.request_redraw();
                persona::said_response()
            }
            Err(err) => persona::refused_response(&err),
        }
    }

    /// Where to draw the friend this frame, if anywhere. A friend steps aside
    /// for popups and for anything else that needs that corner.
    pub(crate) fn friend_draw(
        &self,
        area: Rect,
        composer_bottom_y: u16,
        shortcut_hud_area: Option<Rect>,
    ) -> Option<crate::friends::FriendDraw> {
        let friend = self.friend.as_ref()?;
        if !self.bottom_pane.no_modal_or_popup_active() {
            return None;
        }
        let anchor_bottom_y = match self.local_settings.tui.pet_anchor {
            TuiPetAnchor::Composer => composer_bottom_y,
            TuiPetAnchor::ScreenBottom => area.bottom(),
        };
        let draw = friend.draw_request(area, anchor_bottom_y)?;
        if shortcut_hud_area.is_some_and(|hud| hud.intersects(draw.area())) {
            return None;
        }
        Some(draw)
    }

    /// Columns at the right edge kept clear of text for the friend, or
    /// `None` when no friend is on screen.
    pub(super) fn friend_wrap_reserved_cols(&self) -> Option<u16> {
        let columns = self.friend.as_ref()?.reserved_columns();
        (columns > 0).then(|| columns.saturating_add(AMBIENT_PET_WRAP_GAP_COLUMNS))
    }

    pub(crate) fn open_friends_picker(&mut self) {
        if self.warn_if_friends_unsupported() {
            return;
        }
        let params = crate::friends::build_friend_picker_params(
            self.local_settings.tui.friend.as_deref(),
            self.friend_talk(),
            &self.local_settings.codex_home,
        );
        self.bottom_pane.show_selection_view(params);
    }

    pub(crate) fn open_friend_talk_picker(&mut self) {
        if self.warn_if_friends_unsupported() {
            return;
        }
        let params = crate::friends::build_friend_talk_picker_params(self.friend_talk());
        self.bottom_pane.show_selection_view(params);
    }

    /// Carry out `/friends <argument>`: send the friend away, set how much
    /// a friend talks, or choose a friend by id.
    pub(super) fn friends_command(&mut self, argument: &str) {
        use crate::friends::persona;

        let word = argument.to_ascii_lowercase();
        if matches!(word.as_str(), "off" | "none" | "alone" | "hide") {
            self.app_event_tx.send(AppEvent::FriendDismissed);
        } else if word == "talk" {
            self.open_friend_talk_picker();
        } else if let Some(talk) = persona::talk_named(argument) {
            self.app_event_tx
                .send(AppEvent::FriendTalkSelected { talk });
        } else if !self.warn_if_friends_unsupported() {
            self.app_event_tx.send(AppEvent::FriendSelected {
                friend_id: argument.to_string(),
            });
        }
    }

    fn warn_if_friends_unsupported(&mut self) -> bool {
        let Some(message) = crate::friends::unsupported_message() else {
            return false;
        };
        self.add_warning_message(message.to_string());
        self.bottom_pane.show_selection_view(SelectionViewParams {
            title: Some("Friends unavailable".to_string()),
            subtitle: Some(message.to_string()),
            items: vec![SelectionItem {
                name: "Close".to_string(),
                dismiss_on_select: true,
                ..Default::default()
            }],
            ..SelectionViewParams::picker()
        });
        true
    }
}
