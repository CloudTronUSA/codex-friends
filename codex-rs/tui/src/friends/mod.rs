//! Friends: a 3D character who keeps the user company in the terminal.
//!
//! A friend stands at the right edge above the composer and reacts to what
//! Codex is doing. One is chosen with `/friends`, remembered as `[tui]
//! friend` in `config.toml`, and installed as a folder under
//! `$CODEX_HOME/friends/` whose `friend.json` describes the character in
//! full. The key that lets a friend speak aloud is the user's and is kept
//! apart from any friend, in `$CODEX_HOME/auth-elevenlabs.json`.
//!
//! Friends are their own thing, not a kind of terminal pet: a pet is a strip
//! of pictures made ahead of time, a friend is animated and rendered while
//! Codex runs. This module owns everything about them. [`manifest`] finds
//! the installed friends, [`live`] keeps one moving on a worker thread,
//! [`persona`] lets the model speak and act for one, [`picker`] builds the
//! `/friends` dialog, and this file holds the TUI's handle on the friend on
//! screen, where it is drawn, and the terminal writes that put it there. A
//! friend is drawn as sixel, after the text frame, in cells the transcript
//! leaves free.

mod live;
mod manifest;
pub(crate) mod persona;
mod picker;
#[cfg(any(target_os = "macos", all(windows, target_env = "msvc")))]
mod voice;
#[cfg(not(any(target_os = "macos", all(windows, target_env = "msvc"))))]
mod voice {
    //! Targets without a supported sound device backend have no voice.
    use std::path::Path;
    use std::sync::Arc;

    use codex_http_client::HttpClientFactory;

    use super::manifest::FriendVoice;

    #[derive(Debug, Default)]
    pub(crate) struct SpeechMeter;

    impl SpeechMeter {
        pub(crate) fn level(&self) -> Option<f32> {
            None
        }
    }

    #[derive(Debug)]
    pub(crate) struct Voice;

    impl Voice {
        pub(crate) fn start(
            voice: &FriendVoice,
            _codex_home: &Path,
            _http: HttpClientFactory,
            _meter: Arc<SpeechMeter>,
        ) -> Option<Self> {
            tracing::info!(
                service = ?voice.provider,
                voice = %voice.voice_id,
                model = ?voice.model,
                language = ?voice.language,
                "no sound output on this platform; the friend's lines are shown only"
            );
            None
        }

        pub(crate) fn say(&self, _text: &str) -> u64 {
            0
        }

        pub(crate) fn saying(&self) -> u64 {
            0
        }
    }
}

use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use codex_friend_model3d::anim::director::Situation;
use ratatui::layout::Rect;

use crate::tui::FrameRequester;

use live::FriendFrame;
use live::LiveFriend;
pub(crate) use manifest::FriendManifest;
pub(crate) use picker::build_friend_picker_params;
pub(crate) use picker::build_friend_talk_picker_params;

/// What `[tui] friend` holds when the user has asked for no friend.
pub(crate) const NO_FRIEND_ID: &str = "none";

/// Rows left empty between a friend's feet and the composer.
const COMPOSER_GAP_ROWS: u16 = 1;
/// Columns of transcript that must remain beside a friend. In a window
/// narrower than this plus the friend's own width, the friend steps out
/// rather than squeeze the text.
const MIN_TEXT_COLUMNS: u16 = 48;

/// A change between thinking and working is passed on to a friend only once
/// it has held this long. A turn that runs many short commands flips between
/// the two several times a second; a friend should not.
const ACTIVITY_SETTLE: Duration = Duration::from_millis(1500);

/// Speech runs at about this many terminal columns of its written text a
/// second. Width evens out how scripts differ: a language written in wide
/// characters is spoken at fewer characters a second, each taking two
/// columns, than one written in narrow ones.
const SPOKEN_COLUMNS_PER_SECOND: f32 = 12.0;
const SHORTEST_LINE: Duration = Duration::from_millis(1200);
const LONGEST_LINE: Duration = Duration::from_secs(9);
/// How long the feeling a line was said with stays on a friend's face after
/// the line, and how long the words stay above the friend.
const MOOD_AFTER_LINE: Duration = Duration::from_secs(10);
const SUBTITLE_AFTER_LINE: Duration = Duration::from_secs(4);
/// The words stay up at least long enough to be read: this many columns a
/// second, and a moment more.
const READING_COLUMNS_PER_SECOND: f32 = 14.0;
const READING_MARGIN: Duration = Duration::from_secs(2);

/// What Codex itself knows a friend should be doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activity {
    /// Nothing is running.
    Idle,
    /// A turn is running and the model is thinking or writing.
    Thinking,
    /// A turn is running a command or a tool.
    Working,
    /// Codex is stopped on a question or an approval for the user.
    Waiting,
}

#[derive(Debug)]
struct Subtitle {
    text: String,
    since: Instant,
    until: Instant,
}

/// A line handed to a friend's voice, whose subtitle waits for the voice to
/// reach it.
#[derive(Debug)]
struct WaitingSubtitle {
    /// The number the voice gave the line.
    number: u64,
    text: String,
    shown_for: Duration,
}

/// What of a friend's behaviour the TUI side keeps between redraws.
#[derive(Debug)]
struct Manner {
    /// What the friend was last told to do, and what it may be told next
    /// once that has held for long enough.
    told: Activity,
    settling: Option<(Activity, Instant)>,
    /// The model has said it is waiting on the user. Holds until a turn runs.
    model_waiting: bool,
    subtitle: Option<Subtitle>,
    /// Subtitles of lines the voice has not started on yet, oldest first.
    waiting_subtitles: Vec<WaitingSubtitle>,
}

/// Why a friend cannot be shown in this terminal, if one cannot.
pub(crate) fn unsupported_message() -> Option<&'static str> {
    if sixel_available() {
        None
    } else {
        Some(
            "Friends need a terminal that draws sixel images, such as Windows Terminal 1.22 or newer.",
        )
    }
}

#[cfg(not(test))]
fn sixel_available() -> bool {
    use crate::terminal_capabilities::images::ImageProtocol;
    use crate::terminal_capabilities::images::detect_pet_image_support;

    detect_pet_image_support().protocol() == Some(ImageProtocol::Sixel)
}

/// Tests have no terminal to draw in and must not start render threads.
#[cfg(test)]
fn sixel_available() -> bool {
    false
}

/// The friend on screen.
#[derive(Debug)]
pub(crate) struct Friend {
    manifest: FriendManifest,
    live: LiveFriend,
    /// Whether the last draw had room for the friend. While it is out of
    /// sight the transcript takes its columns back.
    shown: AtomicBool,
    manner: Mutex<Manner>,
    /// Speaks the friend's lines aloud, when a voice is set up.
    voice: Option<voice::Voice>,
}

impl Friend {
    /// Load an installed friend and start it moving. This reads and decodes
    /// the model, so it is called off the TUI thread. `background` is the
    /// terminal's background colour, asked for on the TUI thread, which is
    /// the only one that may talk to the terminal. `http` is how requests to
    /// a voice service leave this machine.
    pub(crate) fn load(
        id: &str,
        codex_home: &Path,
        frame_requester: FrameRequester,
        animate: bool,
        background: Option<[u8; 3]>,
        http: codex_http_client::HttpClientFactory,
    ) -> Result<Self> {
        if let Some(message) = unsupported_message() {
            bail!(message);
        }
        let manifest = FriendManifest::find(id, codex_home)?.with_context(|| {
            format!(
                "no friend called {id:?} in {}",
                manifest::friend_folders(codex_home)
                    .iter()
                    .map(|folder| folder.display().to_string())
                    .collect::<Vec<_>>()
                    .join(" or ")
            )
        })?;
        let meter = Arc::new(voice::SpeechMeter::default());
        let live = LiveFriend::start(
            &manifest,
            frame_requester,
            animate,
            background,
            Arc::clone(&meter),
        )?;
        let voice = manifest
            .voice
            .as_ref()
            .and_then(|voice| voice::Voice::start(voice, codex_home, http, meter));
        Ok(Self {
            manifest,
            live,
            shown: AtomicBool::new(false),
            manner: Mutex::new(Manner {
                told: Activity::Idle,
                settling: None,
                model_waiting: false,
                subtitle: None,
                waiting_subtitles: Vec::new(),
            }),
            voice,
        })
    }

    /// How often the friend speaks: what the user chose, else what the
    /// friend file asks for.
    pub(crate) fn talk(
        &self,
        chosen: Option<codex_config::types::TuiFriendTalk>,
    ) -> codex_config::types::TuiFriendTalk {
        persona::talk_for(chosen, &self.manifest)
    }

    pub(crate) fn id(&self) -> &str {
        &self.manifest.id
    }

    /// Tell the friend what Codex is doing. Called on every redraw.
    pub(crate) fn set_activity(&self, activity: Activity) {
        let mut manner = self.manner();
        if let Some(situation) = manner.take_up(activity, Instant::now()) {
            self.live.set_situation(situation);
        }
    }

    /// The friend's settings, as its friend file has them.
    pub(crate) fn manifest(&self) -> &FriendManifest {
        &self.manifest
    }

    /// Have the friend say a line the model wrote, with the feeling and the
    /// cue it came with.
    pub(crate) fn say(&self, line: &persona::SpokenLine) {
        let speaking = spoken_time(&line.speech);
        self.live.speak(
            line.emotion.as_deref(),
            line.intensity,
            speaking,
            speaking + MOOD_AFTER_LINE,
        );
        let shown = line.shown();
        let mut manner = self.manner();
        match &self.voice {
            // With a voice, the words appear when the voice starts on the
            // line, which may be after it finishes another.
            Some(voice) => {
                let number = voice.say(&line.speech);
                manner.waiting_subtitles.push(WaitingSubtitle {
                    number,
                    text: shown.to_string(),
                    shown_for: subtitle_time(shown, speaking),
                });
            }
            None => {
                let now = Instant::now();
                manner.subtitle = Some(Subtitle {
                    text: shown.to_string(),
                    since: now,
                    until: now + subtitle_time(shown, speaking),
                });
            }
        }
        match line.cue {
            Some(persona::Cue::Success) => self.live.gesture(Situation::Success),
            Some(persona::Cue::Failure) => self.live.gesture(Situation::Failure),
            Some(persona::Cue::Attention) => self.live.gesture(Situation::Greeting),
            Some(persona::Cue::Waiting) => manner.model_waiting = true,
            None => {}
        }
    }

    fn manner(&self) -> std::sync::MutexGuard<'_, Manner> {
        self.manner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn set_animations_enabled(&self, enabled: bool) {
        self.live.set_animate(enabled);
    }

    /// Columns at the right edge that text should keep out of.
    pub(crate) fn reserved_columns(&self) -> u16 {
        if self.shown.load(Ordering::Relaxed) {
            self.live.columns()
        } else {
            0
        }
    }

    /// Where to draw the newest frame, standing on `anchor_bottom_y` at the
    /// right edge of `area`; `None` when there is no room or no frame yet.
    ///
    /// Asking is also what keeps the friend being rendered: while nothing
    /// asks, the worker rests.
    pub(crate) fn draw_request(&self, area: Rect, anchor_bottom_y: u16) -> Option<FriendDraw> {
        let request = self.place(area, anchor_bottom_y);
        self.shown.store(request.is_some(), Ordering::Relaxed);
        request
    }

    fn place(&self, area: Rect, anchor_bottom_y: u16) -> Option<FriendDraw> {
        let bottom = anchor_bottom_y
            .min(area.bottom())
            .saturating_sub(COMPOSER_GAP_ROWS);
        let rows_free = bottom.saturating_sub(area.y);
        let frame = self.live.frame_for(rows_free)?;
        if area.width < frame.columns.saturating_add(MIN_TEXT_COLUMNS) {
            return None;
        }
        let (x, y) = (area.right() - frame.columns, bottom - frame.rows);
        // What is being said goes in the rows above the friend, as many as
        // are free.
        let subtitle = {
            let mut manner = self.manner();
            let now = Instant::now();
            if let Some(voice) = &self.voice {
                manner.subtitle_for_line(voice.saying(), now);
            }
            if manner
                .subtitle
                .as_ref()
                .is_some_and(|subtitle| now >= subtitle.until)
            {
                manner.subtitle = None;
            }
            manner.subtitle.as_ref().map(|subtitle| {
                // All of it is shown, in every row there is above the friend;
                // and if even that is too few, a part at a time.
                let rows = usize::from(y.saturating_sub(area.y));
                let lines = subtitle_lines(&subtitle.text, frame.columns.into());
                let up_for = subtitle.until.saturating_duration_since(subtitle.since);
                let shown = now.saturating_duration_since(subtitle.since).as_secs_f32()
                    / up_for.as_secs_f32().max(f32::EPSILON);
                subtitle_page(lines, rows, shown)
            })
        };
        Some(FriendDraw {
            x,
            y,
            frame,
            subtitle: subtitle.unwrap_or_default(),
        })
    }
}

impl Manner {
    /// The voice has reached line `saying`: show its subtitle, and forget
    /// the subtitles of lines it passed over.
    fn subtitle_for_line(&mut self, saying: u64, now: Instant) {
        if let Some(reached) = self
            .waiting_subtitles
            .iter()
            .position(|waiting| waiting.number == saying)
        {
            let waiting = self.waiting_subtitles.remove(reached);
            self.waiting_subtitles.drain(..reached);
            self.subtitle = Some(Subtitle {
                text: waiting.text,
                since: now,
                until: now + waiting.shown_for,
            });
        }
    }

    /// Take in what Codex is doing now and give the situation to put the
    /// friend in, if that has changed.
    fn take_up(&mut self, activity: Activity, now: Instant) -> Option<Situation> {
        // The model's "I am waiting on you" lasts until work starts again.
        if matches!(activity, Activity::Thinking | Activity::Working) {
            self.model_waiting = false;
        }
        let activity = if self.model_waiting && activity == Activity::Idle {
            Activity::Waiting
        } else {
            activity
        };
        if activity == self.told {
            self.settling = None;
            return None;
        }
        let busy = |activity| matches!(activity, Activity::Thinking | Activity::Working);
        if busy(activity) && busy(self.told) {
            match self.settling {
                Some((settling, since)) if settling == activity => {
                    if now.saturating_duration_since(since) < ACTIVITY_SETTLE {
                        return None;
                    }
                }
                _ => {
                    self.settling = Some((activity, now));
                    return None;
                }
            }
        }
        self.settling = None;
        self.told = activity;
        Some(match activity {
            Activity::Idle => Situation::Idle,
            Activity::Thinking => Situation::Thinking,
            Activity::Working => Situation::Working,
            Activity::Waiting => Situation::Waiting,
        })
    }
}

/// How long a line takes to say.
fn spoken_time(speech: &str) -> Duration {
    let columns: usize = speech
        .split_whitespace()
        .map(unicode_width::UnicodeWidthStr::width)
        .sum();
    Duration::from_secs_f32(columns as f32 / SPOKEN_COLUMNS_PER_SECOND)
        .clamp(SHORTEST_LINE, LONGEST_LINE)
}

/// How long the words of a line stay up: while it is said and a little
/// after, and in any case long enough to read all of them.
fn subtitle_time(subtitle: &str, speaking: Duration) -> Duration {
    let columns = unicode_width::UnicodeWidthStr::width(subtitle);
    let reading =
        Duration::from_secs_f32(columns as f32 / READING_COLUMNS_PER_SECOND) + READING_MARGIN;
    (speaking + SUBTITLE_AFTER_LINE).max(reading)
}

/// A subtitle broken into lines no wider than `columns`. Every word of it
/// is kept: the user may understand the friend only through this.
fn subtitle_lines(text: &str, columns: usize) -> Vec<String> {
    textwrap::wrap(text, columns.max(1))
        .into_iter()
        .map(std::borrow::Cow::into_owned)
        .collect()
}

/// The lines of a subtitle to show now, when only `rows` rows are free.
/// A subtitle that fits is shown whole. One that does not is shown a part
/// at a time, each part for its share of the time the subtitle is up, so
/// that all of it is seen; `shown` is how far through that time it is,
/// from 0 to 1.
fn subtitle_page(lines: Vec<String>, rows: usize, shown: f32) -> Vec<String> {
    if rows == 0 {
        return Vec::new();
    }
    if lines.len() <= rows {
        return lines;
    }
    let parts = lines.len().div_ceil(rows);
    let part = ((shown.clamp(0.0, 1.0) * parts as f32) as usize).min(parts - 1);
    lines.into_iter().skip(part * rows).take(rows).collect()
}

/// One frame of a friend, the cell its top-left corner goes in, and the
/// subtitle lines to write above it.
#[derive(Debug, Clone)]
pub(crate) struct FriendDraw {
    frame: Arc<FriendFrame>,
    x: u16,
    y: u16,
    subtitle: Vec<String>,
}

impl FriendDraw {
    pub(crate) fn area(&self) -> Rect {
        Rect::new(self.x, self.y, self.frame.columns, self.frame.rows)
    }

    /// The rows above the friend that the subtitle is written in.
    fn subtitle_area(&self) -> Option<Rect> {
        let rows = self.subtitle.len() as u16;
        (rows > 0 && rows <= self.y)
            .then(|| Rect::new(self.x, self.y - rows, self.frame.columns, rows))
    }
}

/// What of a friend is on the terminal now, so it can be cleaned up.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct FriendImageState {
    drawn: Option<(Rect, Option<Rect>)>,
}

impl FriendImageState {
    pub(crate) fn has_image(&self) -> bool {
        self.drawn.is_some()
    }

    /// The screen was cleared by other means; there is nothing left to erase.
    pub(crate) fn forget_image(&mut self) {
        self.drawn = None;
    }
}

/// Write a friend's frame to the terminal, or erase the friend if `request`
/// is `None`. The cursor ends where it began.
///
/// Sixel pixels that a new frame leaves transparent keep what was there, so
/// the friend's cells are blanked before each frame; the caller wraps this
/// in one synchronized update so the blank is never seen.
pub(crate) fn render_friend_image(
    writer: &mut impl Write,
    state: &mut FriendImageState,
    request: Option<FriendDraw>,
) -> std::io::Result<()> {
    use crossterm::cursor::MoveTo;
    use crossterm::cursor::RestorePosition;
    use crossterm::cursor::SavePosition;
    use crossterm::queue;

    let previous = state.drawn.take();
    let Some(request) = request else {
        if let Some((image, subtitle)) = previous {
            queue!(writer, SavePosition)?;
            blank(writer, image)?;
            if let Some(subtitle) = subtitle {
                blank(writer, subtitle)?;
            }
            queue!(writer, RestorePosition)?;
            writer.flush()?;
        }
        return Ok(());
    };

    let area = request.area();
    let subtitle_area = request.subtitle_area();
    queue!(writer, SavePosition)?;
    if let Some((image, subtitle)) = previous {
        if image != area {
            blank(writer, image)?;
        }
        if let Some(subtitle) = subtitle
            && Some(subtitle) != subtitle_area
        {
            blank(writer, subtitle)?;
        }
    }
    blank(writer, area)?;
    queue!(writer, MoveTo(area.x, area.y))?;
    writer.write_all(&request.frame.sixel)?;
    if let Some(subtitle_area) = subtitle_area {
        blank(writer, subtitle_area)?;
        for (row, line) in (subtitle_area.top()..).zip(&request.subtitle) {
            // Each line is centred over the friend.
            let width = unicode_width::UnicodeWidthStr::width(line.as_str()) as u16;
            let indent = subtitle_area.width.saturating_sub(width) / 2;
            queue!(writer, MoveTo(subtitle_area.x + indent, row))?;
            write!(writer, "\x1b[1m{line}\x1b[22m")?;
        }
    }
    queue!(writer, RestorePosition)?;
    writer.flush()?;
    if previous.map(|(image, _)| image) != Some(area) {
        tracing::info!(
            x = area.x,
            y = area.y,
            columns = area.width,
            rows = area.height,
            sixel_bytes = request.frame.sixel.len(),
            "friend drawn at a new place"
        );
    }
    state.drawn = Some((area, subtitle_area));
    Ok(())
}

fn blank(writer: &mut impl Write, area: Rect) -> std::io::Result<()> {
    use crossterm::cursor::MoveTo;
    use crossterm::queue;

    let spaces = " ".repeat(area.width.into());
    for row in area.top()..area.bottom() {
        queue!(writer, MoveTo(area.x, row))?;
        writer.write_all(spaces.as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    fn draw(x: u16, y: u16) -> FriendDraw {
        FriendDraw {
            frame: Arc::new(FriendFrame {
                sixel: b"<sixel>".to_vec(),
                columns: 3,
                rows: 2,
            }),
            x,
            y,
            subtitle: Vec::new(),
        }
    }

    fn written(state: &mut FriendImageState, request: Option<FriendDraw>) -> String {
        let mut output = Vec::new();
        render_friend_image(&mut output, state, request).unwrap();
        String::from_utf8(output).unwrap()
    }

    #[test]
    fn a_frame_is_drawn_over_blanked_cells_and_the_cursor_put_back() {
        let mut state = FriendImageState::default();

        let output = written(&mut state, Some(draw(10, 4)));

        // Save, blank both rows, go to the corner, draw, restore.
        assert_eq!(
            output,
            "\x1b7\x1b[5;11H   \x1b[6;11H   \x1b[5;11H<sixel>\x1b8"
        );
        assert!(state.has_image());
    }

    #[test]
    fn moving_a_friend_erases_where_it_was() {
        let mut state = FriendImageState::default();
        written(&mut state, Some(draw(10, 4)));

        let output = written(&mut state, Some(draw(10, 7)));

        assert!(output.starts_with("\x1b7\x1b[5;11H   \x1b[6;11H   \x1b[8;11H   \x1b[9;11H   "));
        assert!(output.ends_with("\x1b[8;11H<sixel>\x1b8"));
    }

    #[test]
    fn taking_a_friend_away_erases_it_once() {
        let mut state = FriendImageState::default();
        written(&mut state, Some(draw(10, 4)));

        let output = written(&mut state, None);

        assert_eq!(output, "\x1b7\x1b[5;11H   \x1b[6;11H   \x1b8");
        assert!(!state.has_image());
        assert_eq!(written(&mut state, None), "");
    }

    #[test]
    fn a_subtitle_is_written_centred_above_a_friend_and_erased_when_it_goes() {
        let mut state = FriendImageState::default();
        let mut speaking = draw(10, 4);
        speaking.subtitle = vec!["Hi.".to_string()];

        let output = written(&mut state, Some(speaking));

        // After the picture: blank the row above, then the line, bold, centred
        // (three columns wide, three characters: no indent).
        assert!(output.ends_with("<sixel>\x1b[4;11H   \x1b[4;11H\x1b[1mHi.\x1b[22m\x1b8"));

        // The next frame has no subtitle: its row is blanked.
        let output = written(&mut state, Some(draw(10, 4)));
        assert!(output.starts_with("\x1b7\x1b[4;11H   \x1b[5;11H"));
    }

    #[test]
    fn a_long_subtitle_wraps_and_none_of_it_is_dropped() {
        let text = "Leave it to me, okay? I said I would handle it, so stop hovering.";

        let lines = subtitle_lines(text, 10);

        assert!(
            lines.iter().all(|line| line.chars().count() <= 10),
            "{lines:?}"
        );
        assert_eq!(lines.join(" "), text);
    }

    #[test]
    fn a_subtitle_with_more_lines_than_rows_is_shown_a_part_at_a_time_in_full() {
        let lines: Vec<String> = ["one", "two", "three", "four", "five"]
            .map(str::to_string)
            .to_vec();

        // Room for all of it: all of it, the whole time.
        assert_eq!(subtitle_page(lines.clone(), 5, 0.0), lines);
        assert_eq!(subtitle_page(lines.clone(), 9, 0.9), lines);

        // Room for two rows: three parts, one after another, missing nothing.
        let mut seen: Vec<Vec<String>> = Vec::new();
        for shown in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] {
            let page = subtitle_page(lines.clone(), 2, shown);
            assert!(page.len() <= 2);
            if seen.last() != Some(&page) {
                seen.push(page);
            }
        }
        assert_eq!(seen.concat(), lines);
        assert_eq!(seen.len(), 3);

        assert_eq!(subtitle_page(lines, 0, 0.5), Vec::<String>::new());
    }

    #[test]
    fn a_subtitle_stays_up_long_enough_to_read() {
        // A short one: as long as the line is spoken, and a little after.
        assert_eq!(
            subtitle_time("Hm.", Duration::from_secs(2)),
            Duration::from_secs(6)
        );
        // A long one under a short line: long enough to read it.
        assert_eq!(
            subtitle_time(&"a".repeat(140), Duration::from_secs(2)),
            Duration::from_secs(12)
        );
    }

    #[test]
    fn a_line_takes_as_long_as_it_takes_to_say() {
        assert_eq!(spoken_time("うん。"), SHORTEST_LINE);
        assert_eq!(spoken_time(&"あ".repeat(18)), Duration::from_secs_f32(3.0));
        assert_eq!(spoken_time(&"あ".repeat(500)), LONGEST_LINE);
        // A script half as wide: twice the characters in the same time,
        // spaces not counted.
        assert_eq!(
            spoken_time("leave it to me, I said I would handle it"),
            Duration::from_secs_f32(31.0 / 12.0)
        );
    }

    fn manner() -> Manner {
        Manner {
            told: Activity::Idle,
            settling: None,
            model_waiting: false,
            subtitle: None,
            waiting_subtitles: Vec::new(),
        }
    }

    #[test]
    fn a_voiced_lines_subtitle_waits_for_the_voice_and_skipped_lines_never_show() {
        let mut manner = manner();
        let now = Instant::now();
        for (number, text) in [(1, "One."), (2, "Two."), (3, "Three.")] {
            manner.waiting_subtitles.push(WaitingSubtitle {
                number,
                text: text.to_string(),
                shown_for: Duration::from_secs(5),
            });
        }

        // Nothing is being said yet: nothing is shown.
        manner.subtitle_for_line(0, now);
        assert!(manner.subtitle.is_none());

        // The voice says the first line, then skips to the third.
        manner.subtitle_for_line(1, now);
        assert_eq!(manner.subtitle.as_ref().unwrap().text, "One.");
        manner.subtitle_for_line(3, now);
        assert_eq!(manner.subtitle.as_ref().unwrap().text, "Three.");
        assert!(manner.waiting_subtitles.is_empty());

        // The same line still being said changes nothing.
        manner.subtitle_for_line(3, now + Duration::from_secs(1));
        assert_eq!(
            manner.subtitle.as_ref().unwrap().until,
            now + Duration::from_secs(5)
        );
    }

    #[test]
    fn idle_and_waiting_are_taken_up_at_once() {
        let mut manner = manner();
        let now = Instant::now();

        assert_eq!(
            manner.take_up(Activity::Thinking, now),
            Some(Situation::Thinking)
        );
        assert_eq!(manner.take_up(Activity::Thinking, now), None);
        assert_eq!(
            manner.take_up(Activity::Waiting, now),
            Some(Situation::Waiting)
        );
        assert_eq!(manner.take_up(Activity::Idle, now), Some(Situation::Idle));
    }

    #[test]
    fn thinking_and_working_change_only_once_the_change_has_held() {
        let mut manner = manner();
        let start = Instant::now();
        let at = |millis: u64| start + Duration::from_millis(millis);
        manner.take_up(Activity::Thinking, start);

        // A command that runs for half a second changes nothing.
        assert_eq!(manner.take_up(Activity::Working, at(100)), None);
        assert_eq!(manner.take_up(Activity::Working, at(500)), None);
        assert_eq!(manner.take_up(Activity::Thinking, at(600)), None);
        // One that keeps running does, once it has run long enough.
        assert_eq!(manner.take_up(Activity::Working, at(1000)), None);
        assert_eq!(manner.take_up(Activity::Working, at(2000)), None);
        assert_eq!(
            manner.take_up(Activity::Working, at(2600)),
            Some(Situation::Working)
        );
    }

    #[test]
    fn the_models_waiting_holds_while_idle_and_ends_when_work_starts() {
        let mut manner = manner();
        let now = Instant::now();
        manner.take_up(Activity::Thinking, now);
        manner.model_waiting = true;

        // The turn ends: the friend waits rather than idles.
        assert_eq!(
            manner.take_up(Activity::Idle, now),
            Some(Situation::Waiting)
        );
        assert_eq!(manner.take_up(Activity::Idle, now), None);
        // The user answers and a turn runs: back to thinking, and afterwards idle.
        assert_eq!(
            manner.take_up(Activity::Thinking, now),
            Some(Situation::Thinking)
        );
        assert_eq!(manner.take_up(Activity::Idle, now), Some(Situation::Idle));
    }
}
