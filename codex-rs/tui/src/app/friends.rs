//! App-level handlers for the friend who keeps the user company.

use super::*;

impl App {
    /// Draw the friend's newest frame over the frame of text just drawn.
    pub(super) fn draw_friend_image(
        &mut self,
        tui: &mut tui::Tui,
        screen_size: Size,
        rendered_area: Rect,
    ) -> Result<()> {
        let area = self.conversation_area(screen_size.into());
        let request =
            self.chat_widget
                .friend_draw(area, rendered_area.bottom(), tui.shortcut_hud_area);
        tui.draw_friend_image(request)?;
        Ok(())
    }

    pub(super) fn handle_friend_selected(&mut self, friend_id: String) {
        self.chat_widget
            .start_friend_load(friend_id, /*chosen_now*/ true);
    }

    pub(super) async fn handle_friend_dismissed(&mut self, tui: &mut tui::Tui) {
        match self.save_friend_choice(crate::friends::NO_FRIEND_ID).await {
            Ok(()) => {
                self.local_settings.tui.friend = Some(crate::friends::NO_FRIEND_ID.to_string());
                self.chat_widget.dismiss_friend();
            }
            Err(err) => {
                self.chat_widget
                    .add_error_message(format!("Failed to save friend choice: {err}"));
            }
        }
        tui.frame_requester().schedule_frame();
    }

    pub(super) async fn handle_friend_loaded(
        &mut self,
        tui: &mut tui::Tui,
        generation: crate::chatwidget::FriendLoadGeneration,
        friend_id: String,
        chosen_now: bool,
        result: Result<crate::friends::Friend, String>,
    ) {
        if !self.chat_widget.is_current_friend_load(generation) {
            return;
        }
        match result {
            Ok(friend) => {
                tracing::info!(friend = %friend_id, chosen_now, "friend loaded");
                // A choice is remembered only once the friend has actually arrived.
                if chosen_now && let Err(err) = self.save_friend_choice(&friend_id).await {
                    self.chat_widget
                        .add_error_message(format!("Failed to save friend choice: {err}"));
                }
                self.local_settings.tui.friend = Some(friend_id);
                self.chat_widget.set_friend(friend);
            }
            Err(err) => {
                tracing::warn!(friend = %friend_id, error = %err, "friend failed to load");
                self.chat_widget
                    .add_error_message(format!("Failed to load friend {friend_id}: {err}"));
            }
        }
        tui.frame_requester().schedule_frame();
    }

    pub(super) async fn handle_friend_talk_selected(
        &mut self,
        tui: &mut tui::Tui,
        talk: codex_config::types::TuiFriendTalk,
    ) {
        let edit = crate::legacy_core::config::edit::tui_friend_talk_edit(
            crate::friends::persona::talk_name(talk),
        );
        let saved = ConfigEditsBuilder::new(&self.local_settings.codex_home)
            .with_edits([edit])
            .apply()
            .await;
        match saved {
            Ok(()) => {
                self.local_settings.tui.friend_talk = Some(talk);
                self.chat_widget.set_friend_talk(talk);
            }
            Err(err) => {
                self.chat_widget
                    .add_error_message(format!("Failed to save how much the friend talks: {err}"));
            }
        }
        tui.frame_requester().schedule_frame();
    }

    async fn save_friend_choice(&self, friend_id: &str) -> std::result::Result<(), String> {
        let edit = crate::legacy_core::config::edit::tui_friend_edit(friend_id);
        ConfigEditsBuilder::new(&self.local_settings.codex_home)
            .with_edits([edit])
            .apply()
            .await
            .map_err(|err| err.to_string())
    }

    /// Take the friend off the terminal before Codex leaves it.
    pub(super) fn hide_friend_before_shutdown(&mut self, tui: &mut tui::Tui) -> Result<()> {
        self.chat_widget.hide_friend_for_session();
        tui.clear_friend_image()?;
        Ok(())
    }
}
