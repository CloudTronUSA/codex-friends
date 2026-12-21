//! Builds the `/friends` dialog.

use std::path::Path;

use codex_config::types::TuiFriendTalk;

use crate::app_event::AppEvent;
use crate::bottom_pane::SelectionAction;
use crate::bottom_pane::SelectionItem;
use crate::bottom_pane::SelectionViewParams;
use crate::bottom_pane::popup_consts::standard_popup_hint_line;

use super::FriendManifest;
use super::NO_FRIEND_ID;
use super::persona;

const FRIEND_PICKER_VIEW_ID: &str = "friend-picker";
const FRIEND_TALK_PICKER_VIEW_ID: &str = "friend-talk-picker";

/// The dialog that lists the installed friends, with the one keeping the
/// user company marked, an entry to be alone, and last the way to how much
/// a friend talks. Choosing a friend sends the event that loads that friend
/// and remembers the choice. `talk` is how much the friend talks now.
pub(crate) fn build_friend_picker_params(
    current_friend: Option<&str>,
    talk: TuiFriendTalk,
    codex_home: &Path,
) -> SelectionViewParams {
    let friends = FriendManifest::all(codex_home);
    if friends.is_empty() {
        return SelectionViewParams {
            view_id: Some(FRIEND_PICKER_VIEW_ID),
            title: Some("No friends here yet".to_string()),
            subtitle: Some(format!(
                "A friend is a folder with a friend.json in {}.",
                super::manifest::friend_folders(codex_home)
                    .iter()
                    .map(|folder| folder.display().to_string())
                    .collect::<Vec<_>>()
                    .join(" or ")
            )),
            items: vec![SelectionItem {
                name: "Close".to_string(),
                dismiss_on_select: true,
                ..Default::default()
            }],
            ..SelectionViewParams::picker()
        };
    }

    let current = current_friend.filter(|id| *id != NO_FRIEND_ID);
    let mut initial_selected_idx = None;
    let mut items: Vec<SelectionItem> = friends
        .into_iter()
        .enumerate()
        .map(|(idx, friend)| {
            let is_current = current == Some(friend.id.as_str());
            if is_current {
                initial_selected_idx = Some(idx);
            }
            let friend_id = friend.id.clone();
            let actions: Vec<SelectionAction> = vec![Box::new(move |tx| {
                tx.send(AppEvent::FriendSelected {
                    friend_id: friend_id.clone(),
                });
            })];
            SelectionItem {
                name: friend.display_name,
                description: (!friend.description.is_empty()).then_some(friend.description),
                is_current,
                dismiss_on_select: true,
                search_value: Some(friend.id),
                actions,
                ..Default::default()
            }
        })
        .collect();
    let alone: Vec<SelectionAction> = vec![Box::new(|tx| {
        tx.send(AppEvent::FriendDismissed);
    })];
    items.push(SelectionItem {
        name: "No one".to_string(),
        description: Some("Work alone for now.".to_string()),
        is_current: current.is_none(),
        dismiss_on_select: true,
        search_value: Some("none off alone hide".to_string()),
        actions: alone,
        ..Default::default()
    });
    let how_much: Vec<SelectionAction> = vec![Box::new(|tx| {
        tx.send(AppEvent::OpenFriendTalkPicker);
    })];
    items.push(SelectionItem {
        name: "How much your friend talks...".to_string(),
        description: Some(format!(
            "Now {}. {}",
            persona::talk_name(talk),
            persona::talk_summary(talk)
        )),
        dismiss_on_select: true,
        search_value: Some("talk quiet normal chatty frequency".to_string()),
        actions: how_much,
        ..Default::default()
    });

    SelectionViewParams {
        view_id: Some(FRIEND_PICKER_VIEW_ID),
        title: Some("Friends".to_string()),
        subtitle: Some("Choose who keeps you company in the terminal.".to_string()),
        footer_hint: Some(standard_popup_hint_line()),
        items,
        initial_selected_idx,
        ..SelectionViewParams::picker()
    }
}

/// The dialog that sets how much the friend talks, with the setting in
/// force marked.
pub(crate) fn build_friend_talk_picker_params(current: TuiFriendTalk) -> SelectionViewParams {
    let items = persona::TALKS
        .into_iter()
        .map(|talk| {
            let actions: Vec<SelectionAction> = vec![Box::new(move |tx| {
                tx.send(AppEvent::FriendTalkSelected { talk });
            })];
            let name = persona::talk_name(talk);
            SelectionItem {
                name: name[..1].to_ascii_uppercase() + &name[1..],
                description: Some(persona::talk_summary(talk).to_string()),
                is_current: talk == current,
                dismiss_on_select: true,
                search_value: Some(name.to_string()),
                actions,
                ..Default::default()
            }
        })
        .collect();
    SelectionViewParams {
        view_id: Some(FRIEND_TALK_PICKER_VIEW_ID),
        title: Some("How much your friend talks".to_string()),
        subtitle: Some("Holds from your next message.".to_string()),
        footer_hint: Some(standard_popup_hint_line()),
        items,
        initial_selected_idx: persona::TALKS.iter().position(|talk| *talk == current),
        ..SelectionViewParams::picker()
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    fn install(codex_home: &Path, id: &str, name: &str) {
        let folder = codex_home.join("friends").join(id);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(
            folder.join("friend.json"),
            super::super::manifest::minimal_friend_json(&format!(r#""displayName": "{name}","#)),
        )
        .unwrap();
    }

    #[test]
    fn the_dialog_lists_friends_then_no_one_and_marks_the_current_friend() {
        let home = tempfile::tempdir().unwrap();
        install(home.path(), "robin", "Robin");
        install(home.path(), "robin-winter", "Robin (winter)");

        let params =
            build_friend_picker_params(Some("robin-winter"), TuiFriendTalk::Chatty, home.path());

        let listed: Vec<(&str, bool)> = params
            .items
            .iter()
            .map(|item| (item.name.as_str(), item.is_current))
            .collect();
        assert_eq!(
            listed,
            [
                ("Robin", false),
                ("Robin (winter)", true),
                ("No one", false),
                ("How much your friend talks...", false)
            ]
        );
        assert_eq!(params.initial_selected_idx, Some(1));
        let how_much = params.items[3].description.as_deref().unwrap();
        assert!(how_much.starts_with("Now chatty."), "{how_much}");
    }

    #[test]
    fn the_talk_dialog_lists_the_settings_and_marks_the_one_in_force() {
        let params = build_friend_talk_picker_params(TuiFriendTalk::Quiet);

        let listed: Vec<(&str, bool)> = params
            .items
            .iter()
            .map(|item| (item.name.as_str(), item.is_current))
            .collect();
        assert_eq!(
            listed,
            [("Quiet", true), ("Normal", false), ("Chatty", false)]
        );
        assert_eq!(params.initial_selected_idx, Some(0));
    }

    #[test]
    fn with_no_friend_chosen_no_one_is_current() {
        let home = tempfile::tempdir().unwrap();
        install(home.path(), "robin", "Robin");

        for current in [None, Some(NO_FRIEND_ID)] {
            let params = build_friend_picker_params(current, TuiFriendTalk::Normal, home.path());
            let current: Vec<&str> = params
                .items
                .iter()
                .filter(|item| item.is_current)
                .map(|item| item.name.as_str())
                .collect();
            assert_eq!(current, ["No one"]);
        }
    }

    #[test]
    fn with_no_friends_installed_the_dialog_says_where_they_go() {
        let home = tempfile::tempdir().unwrap();

        let params = build_friend_picker_params(None, TuiFriendTalk::Normal, home.path());

        assert_eq!(params.title.as_deref(), Some("No friends here yet"));
        assert_eq!(params.items.len(), 1);
    }
}
