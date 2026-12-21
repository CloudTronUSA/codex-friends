//! The worker that keeps a friend moving.
//!
//! A friend is a rigged 3D character that is animated and rendered while
//! Codex runs. Rendering one frame costs tens of milliseconds, so it never
//! happens on the TUI thread: a worker thread owns the character, steps its
//! animation in real time, renders, encodes the result as sixel and leaves
//! the finished frame where the TUI can pick it up. The TUI thread only ever
//! writes the newest finished frame.

use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use codex_friend_model3d::Camera;
use codex_friend_model3d::Character;
use codex_friend_model3d::Renderer;
use codex_friend_model3d::anim::Animator;
use codex_friend_model3d::anim::CHANGE_TIME;
use codex_friend_model3d::anim::director::Director;
use codex_friend_model3d::anim::director::Mood;
use codex_friend_model3d::anim::director::Situation;
use codex_friend_model3d::anim::unvoiced_speech_level;
use codex_friend_model3d::config::EmotionId;

use crate::tui::FrameRequester;

use super::manifest::FriendManifest;
use super::voice::SpeechMeter;

/// Below this many rows a friend is too small to read, and is hidden instead.
pub(super) const MIN_ROWS: u16 = 8;
/// Rows kept free above a friend for what the friend says.
const HEADROOM_ROWS: u16 = 2;
/// Sizes change in steps of this many rows, so that a window dragged by a
/// row at a time does not have the friend re-rendered at every size on the
/// way.
const ROW_STEP: u16 = 2;

/// Pixels per terminal cell that a sixel image is laid out against when the
/// terminal does not report its own. Windows Terminal lays sixel out on the
/// VT340's 10 by 20 cell whatever the font.
const SIXEL_CELL_PX: (u16, u16) = (10, 20);

const FRAMES_PER_SECOND: f32 = 15.0;
/// How long after the TUI last asked for a frame the worker goes on
/// rendering. Hidden behind a popup or in a window too small, a friend
/// costs nothing.
const UNWATCHED_AFTER: Duration = Duration::from_millis(1500);
/// Animation is advanced in steps no longer than this, so that whatever
/// swings or hangs stays stable however late a frame is.
const LONGEST_STEP: f32 = 0.05;
/// The most time a friend is moved on for one frame. Frames this late mean
/// the machine was busy elsewhere; beyond it the friend picks up from where
/// it is rather than leaping.
const LONGEST_CATCH_UP: f32 = 0.5;
/// A friend blinks only while frames come at least this often. A blink
/// lasts a fifth of a second; with frames further apart than this, one frame
/// of it would stay on screen long enough to look like eyes staying shut.
const BLINK_LONGEST_FRAME: f32 = 0.1;
/// How long after a line a feeling is still shown at the strength it was
/// said with, and the strength it eases to after that.
const FEELING_IN_FULL: Duration = Duration::from_millis(1500);
const EASED_INTENSITY: f32 = 0.4;

/// One finished picture of a friend, ready to write to the terminal.
#[derive(Debug)]
pub(crate) struct FriendFrame {
    pub(crate) sixel: Vec<u8>,
    pub(crate) columns: u16,
    pub(crate) rows: u16,
}

/// A line being said: the mood it is said in and how long the mouth and
/// that mood last.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Speaking {
    mood: Mood,
    since: Instant,
    mouth_until: Instant,
    mood_until: Instant,
}

/// What the TUI wants of the worker. Read by the worker once a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Wanted {
    /// What the friend does while nothing else is asked: a looping action.
    situation: Situation,
    /// Counts up whenever the situation changes.
    asked: u64,
    /// A gesture to play once over the situation, and a count that goes up
    /// each time one is asked for, so the same gesture can be asked twice.
    gesture: Situation,
    gestures_asked: u64,
    speaking: Option<Speaking>,
    rows: u16,
    animate: bool,
    watched_at: Instant,
    stop: bool,
}

#[derive(Debug)]
struct Shared {
    wanted: Mutex<Wanted>,
    changed: Condvar,
    frame: Mutex<Option<Arc<FriendFrame>>>,
}

/// A mutex here guards plain values that are valid whatever a panicking
/// holder was doing, so a poisoned lock is taken as it is.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The TUI's handle on a friend being rendered. Dropping it stops the worker.
#[derive(Debug)]
pub(crate) struct LiveFriend {
    shared: Arc<Shared>,
    max_rows: u16,
    aspect: f32,
    cell: (u16, u16),
    /// The friend's emotions, by the names its friend file gives them.
    emotions: Vec<(String, EmotionId)>,
}

impl LiveFriend {
    /// Load the character and start rendering it. Loading reads and decodes
    /// the model, so call this off the TUI thread.
    pub(crate) fn start(
        manifest: &FriendManifest,
        frame_requester: FrameRequester,
        animate: bool,
        background: Option<[u8; 3]>,
        meter: Arc<SpeechMeter>,
    ) -> Result<Self> {
        let character = Character::load(&manifest.file)?;
        let animator = Animator::load(&character, &character.actions_path())?;
        let director = Director::new(&character.config, animator.actions())?;
        let aspect = character.framing().aspect;
        let motion = &character.config.motion;
        let emotions = motion
            .emotion_names()
            .filter_map(|name| Some((name.to_string(), motion.emotion(name)?)))
            .collect();
        let cell = sixel_cell_px();
        let shared = Arc::new(Shared {
            wanted: Mutex::new(Wanted {
                situation: Situation::Idle,
                asked: 0,
                // A friend says hello on arriving.
                gesture: Situation::Greeting,
                gestures_asked: 1,
                speaking: None,
                rows: manifest.rows,
                animate,
                watched_at: Instant::now(),
                stop: false,
            }),
            changed: Condvar::new(),
            frame: Mutex::new(None),
        });
        let worker = Worker {
            shared: Arc::clone(&shared),
            character,
            animator,
            director,
            frame_requester,
            cell,
            background,
            meter,
        };
        std::thread::Builder::new()
            .name("codex-friend".to_string())
            .spawn(move || {
                if let Err(err) = worker.run() {
                    tracing::warn!(error = %err, "friend renderer stopped");
                }
            })
            .context("start friend renderer")?;
        Ok(Self {
            shared,
            max_rows: manifest.rows,
            aspect,
            cell,
            emotions,
        })
    }

    /// Play a gesture (success, failure, greeting) once, over whatever the
    /// friend is doing, which is gone back to afterwards.
    pub(crate) fn gesture(&self, gesture: Situation) {
        let mut wanted = lock(&self.shared.wanted);
        wanted.gesture = gesture;
        wanted.gestures_asked += 1;
        self.shared.changed.notify_all();
    }

    /// Have the friend say a line: the mouth moves for `mouth`, and
    /// `emotion` (one of the friend's own, by name) is worn at `intensity`
    /// for `mood_for`, both counted from now.
    pub(crate) fn speak(
        &self,
        emotion: Option<&str>,
        intensity: f32,
        mouth: Duration,
        mood_for: Duration,
    ) {
        let mood = Mood {
            emotion: emotion.and_then(|name| {
                let (_, id) = self.emotions.iter().find(|(known, _)| known == name)?;
                Some(*id)
            }),
            intensity,
        };
        let now = Instant::now();
        let mut wanted = lock(&self.shared.wanted);
        wanted.speaking = Some(Speaking {
            mood,
            since: now,
            mouth_until: now + mouth,
            mood_until: now + mood_for.max(mouth),
        });
        self.shared.changed.notify_all();
    }

    /// What the friend does while nothing else is asked. Asking for what is
    /// already being done changes nothing, so this can be called on every
    /// redraw.
    pub(crate) fn set_situation(&self, situation: Situation) {
        let mut wanted = lock(&self.shared.wanted);
        if wanted.situation != situation {
            wanted.situation = situation;
            wanted.asked += 1;
            self.shared.changed.notify_all();
        }
    }

    pub(crate) fn set_animate(&self, animate: bool) {
        let mut wanted = lock(&self.shared.wanted);
        if wanted.animate != animate {
            wanted.animate = animate;
            self.shared.changed.notify_all();
        }
    }

    /// Columns the friend takes at the size being rendered now.
    pub(crate) fn columns(&self) -> u16 {
        let rows = lock(&self.shared.wanted).rows;
        let (width, _) = frame_size_px(rows, self.aspect, self.cell);
        (width / usize::from(self.cell.0)) as u16
    }

    /// The newest finished frame that fits in `rows_free` rows, after telling
    /// the worker that the friend is on screen and how tall it can be.
    ///
    /// Asking for a frame is what keeps the worker rendering, so this is
    /// called on every draw that has a place for the friend.
    pub(crate) fn frame_for(&self, rows_free: u16) -> Option<Arc<FriendFrame>> {
        let fits = fitting_rows(rows_free, self.max_rows);
        {
            let mut wanted = lock(&self.shared.wanted);
            wanted.watched_at = Instant::now();
            if let Some(rows) = fits
                && wanted.rows != rows
            {
                wanted.rows = rows;
            }
            self.shared.changed.notify_all();
        }
        let fits = fits?;
        lock(&self.shared.frame)
            .clone()
            .filter(|frame| frame.rows <= fits)
    }
}

impl Drop for LiveFriend {
    fn drop(&mut self) {
        lock(&self.shared.wanted).stop = true;
        self.shared.changed.notify_all();
    }
}

/// The height a friend is drawn at when `rows_free` rows are free: as tall
/// as asked for if that fits, otherwise as tall as does fit, in steps;
/// `None` when what fits is too small to be worth drawing.
fn fitting_rows(rows_free: u16, max_rows: u16) -> Option<u16> {
    let room = rows_free.saturating_sub(HEADROOM_ROWS).min(max_rows);
    let rows = if room == max_rows {
        room
    } else {
        room / ROW_STEP * ROW_STEP
    };
    (rows >= MIN_ROWS).then_some(rows)
}

/// The size in pixels of a frame `rows` rows tall: a whole number of cells
/// each way, so the picture stays on the text grid.
fn frame_size_px(rows: u16, aspect: f32, cell: (u16, u16)) -> (usize, usize) {
    let height = usize::from(rows) * usize::from(cell.1);
    let width = (height as f32 * aspect).round() as usize;
    let cell_width = usize::from(cell.0.max(1));
    (width.div_ceil(cell_width).max(1) * cell_width, height)
}

/// Pixels per cell as the terminal reports them, or the sixel default.
fn sixel_cell_px() -> (u16, u16) {
    if std::env::var_os("WT_SESSION").is_some() {
        return SIXEL_CELL_PX;
    }
    match crossterm::terminal::window_size() {
        Ok(size) if size.width > 0 && size.height > 0 && size.columns > 0 && size.rows > 0 => (
            (size.width / size.columns).max(1),
            (size.height / size.rows).max(1),
        ),
        _ => SIXEL_CELL_PX,
    }
}

struct Worker {
    shared: Arc<Shared>,
    character: Character,
    animator: Animator,
    director: Director,
    frame_requester: FrameRequester,
    cell: (u16, u16),
    /// The terminal's background colour, which edges are blended toward.
    background: Option<[u8; 3]>,
    /// How loud the friend's voice is, while a line is being spoken aloud.
    meter: Arc<SpeechMeter>,
}

impl Worker {
    fn run(mut self) -> Result<()> {
        let framing = self.character.framing();
        let camera = Camera::from_framing(&framing);
        self.animator
            .set_attention(self.character.config.motion.eye_contact);
        self.animator.set_viewer(camera.eye());
        let director = &self.director;
        let mut renderer: Option<(u16, Renderer)> = None;
        // What of `Wanted` has been passed on to the animator.
        let mut acted_on: Option<(u64, Mood, bool)> = None;
        let mut gestures_played = 0u64;
        // The action of a gesture being played; the situation waits for it.
        let mut gesturing: Option<String> = None;
        let mut stepped_at = Instant::now();
        let mut drawn: Option<(u64, u64, u16)> = None;
        let interval = Duration::from_secs_f32(1.0 / FRAMES_PER_SECOND);
        let mut resting = false;
        tracing::info!(cell = ?self.cell, "friend renderer started");

        loop {
            let started = Instant::now();
            let wanted = {
                let mut wanted = lock(&self.shared.wanted);
                loop {
                    if wanted.stop {
                        return Ok(());
                    }
                    let unwatched = wanted.watched_at.elapsed() > UNWATCHED_AFTER;
                    // Without animation one picture per situation and size
                    // is all there is to draw.
                    let nothing_new = !wanted.animate
                        && drawn == Some((wanted.asked, wanted.gestures_asked, wanted.rows));
                    if !unwatched && !nothing_new {
                        if resting {
                            resting = false;
                            tracing::info!("friend renderer resumed");
                        }
                        break *wanted;
                    }
                    if !resting {
                        resting = true;
                        tracing::info!(unwatched, "friend renderer resting");
                    }
                    wanted = self
                        .shared
                        .changed
                        .wait_timeout(wanted, Duration::from_millis(500))
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .0;
                    // Time spent out of sight does not pass for the friend.
                    stepped_at = Instant::now();
                }
            };
            let started = started.max(stepped_at);

            // The mood of a line lasts a little past the line; the mouth
            // moves only while it is being said. A line with a voice moves
            // the mouth by how loud the voice is, for as long as it sounds;
            // one without moves it for the time the line would take.
            let voiced = self.meter.level();
            let speaking = wanted
                .speaking
                .filter(|line| voiced.is_some() || started < line.mood_until);
            let mouth = speaking.filter(|line| voiced.is_some() || started < line.mouth_until);
            // In full while the line is said and a moment after; eased to
            // its mild form for the rest of the time it stays on the face.
            let mood = speaking.map_or(Mood::NEUTRAL, |line| {
                let in_full = mouth.is_some() || started < line.mouth_until + FEELING_IN_FULL;
                Mood {
                    intensity: if in_full {
                        line.mood.intensity
                    } else {
                        line.mood.intensity.min(EASED_INTENSITY)
                    },
                    ..line.mood
                }
            });
            self.animator.set_speech_level(match (voiced, mouth) {
                (Some(level), _) => level,
                (None, Some(line)) => unvoiced_speech_level(
                    started.saturating_duration_since(line.since).as_secs_f32(),
                ),
                (None, None) => 0.0,
            });

            if wanted.gestures_asked != gestures_played {
                let first = gestures_played == 0;
                gestures_played = wanted.gestures_asked;
                // A gesture the friend has no action for is passed over.
                if director.plays(wanted.gesture) {
                    let directive = director.direct(wanted.gesture, mood, mouth.is_some());
                    // The first thing a friend ever does starts as it is,
                    // with nothing to change from.
                    let fade = if first { 0.0 } else { CHANGE_TIME };
                    self.animator.apply(&directive, fade)?;
                    gesturing = Some(directive.action);
                    acted_on = None;
                }
            }
            if let Some(action) = &gesturing
                && self.animator.current_action() != action
            {
                // The gesture has played out and handed over.
                gesturing = None;
                acted_on = None;
            }
            let now_wanted = (wanted.asked, mood, mouth.is_some());
            if gesturing.is_none() && acted_on != Some(now_wanted) {
                acted_on = Some(now_wanted);
                let directive = director.direct(wanted.situation, mood, mouth.is_some());
                self.animator.apply(&directive, CHANGE_TIME)?;
            }

            let renderer = match &mut renderer {
                Some((rows, renderer)) if *rows == wanted.rows => renderer,
                slot => {
                    let (width, height) = frame_size_px(wanted.rows, framing.aspect, self.cell);
                    let mut fresh = Renderer::new(width, height);
                    fresh.set_background(self.background);
                    &mut slot.insert((wanted.rows, fresh)).1
                }
            };
            // A friend keeps real time. When frames come late, because the
            // machine is busy, the friend is moved on by all the time that
            // passed, in short steps, rather than by one short step:
            // otherwise it would play in slow motion exactly when the user's
            // machine is working hardest.
            let mut step = if wanted.animate {
                started
                    .saturating_duration_since(stepped_at)
                    .as_secs_f32()
                    .min(LONGEST_CATCH_UP)
            } else {
                // Still pictures show each situation as it looks once
                // settled, not the first instant of the change into it.
                0.0
            };
            stepped_at = started;
            self.animator
                .set_blinking(wanted.animate && step <= BLINK_LONGEST_FRAME);
            if !wanted.animate {
                for _ in 0..90 {
                    self.animator.update(&self.character.model, 1.0 / 30.0);
                }
            }
            while step > LONGEST_STEP {
                self.animator.update(&self.character.model, LONGEST_STEP);
                step -= LONGEST_STEP;
            }
            let animation = self.animator.update(&self.character.model, step);
            let (width, _) = renderer.size();
            let frame = renderer.render(&self.character, animation.pose, &animation.face, &camera);
            let finished = FriendFrame {
                sixel: frame.to_sixel(&self.character.palette),
                columns: (width / usize::from(self.cell.0.max(1))) as u16,
                rows: wanted.rows,
            };
            *lock(&self.shared.frame) = Some(Arc::new(finished));
            drawn = Some((wanted.asked, wanted.gestures_asked, wanted.rows));
            self.frame_requester.schedule_frame();

            if let Some(rest) = interval.checked_sub(started.elapsed()) {
                std::thread::sleep(rest);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// Runs the real worker on a real friend, which takes seconds and a
    /// friend to run it on: `CODEX_FRIEND_TEST_FRIEND` names a friend's
    /// folder.
    /// `cargo test -p codex-tui friends::live -- --ignored`.
    #[test]
    #[ignore = "needs CODEX_FRIEND_TEST_FRIEND to name a friend's folder"]
    fn a_live_friend_renders_frames_at_the_size_there_is_room_for() {
        let folder = std::env::var_os("CODEX_FRIEND_TEST_FRIEND")
            .map(std::path::PathBuf::from)
            .expect("CODEX_FRIEND_TEST_FRIEND names a friend's folder");
        let id = folder.file_name().and_then(|name| name.to_str()).unwrap();
        let friends = folder.parent().unwrap().to_path_buf();
        let manifest = FriendManifest {
            rows: 18,
            ..FriendManifest::find_in(id, &[friends]).unwrap().unwrap()
        };
        let friend = LiveFriend::start(
            &manifest,
            FrameRequester::test_dummy(),
            /*animate*/ true,
            Some([12, 12, 12]),
            Arc::default(),
        )
        .unwrap();
        let frame_within = |rows_free: u16, wanted_rows: u16| {
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                if let Some(frame) = friend.frame_for(rows_free)
                    && frame.rows == wanted_rows
                {
                    return frame;
                }
                assert!(
                    Instant::now() < deadline,
                    "no {wanted_rows}-row frame arrived"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
        };

        // Room to spare: the friend is drawn at full height, as wide as
        // the friend file's framing makes that.
        let full = frame_within(40, 18);
        assert_eq!(full.columns, friend.columns());
        assert!(
            full.columns.abs_diff(manifest.columns()) <= 1,
            "{} columns",
            full.columns
        );
        // A sixel image: a device control string from start to finish.
        assert!(full.sixel.starts_with(b"\x1bP"));
        assert!(full.sixel.ends_with(b"\x1b\\"));

        // Frames keep coming while the friend is watched, and they differ:
        // the friend moves.
        let started = Instant::now();
        let mut distinct = 1;
        let mut last = full.clone();
        while started.elapsed() < Duration::from_secs(2) {
            let frame = frame_within(40, 18);
            if !Arc::ptr_eq(&frame, &last) {
                if frame.sixel != last.sixel {
                    distinct += 1;
                }
                last = frame;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(distinct >= 10, "only {distinct} different frames in 2 s");

        // Less room: the friend is drawn smaller, and narrower to match.
        let small = frame_within(14, 12);
        assert!(small.columns < full.columns);

        // A change of situation is taken up without the worker stopping.
        friend.set_situation(Situation::Thinking);
        let before = frame_within(14, 12);
        std::thread::sleep(Duration::from_millis(400));
        let after = frame_within(14, 12);
        assert!(!Arc::ptr_eq(&before, &after));
    }

    #[test]
    fn a_friends_height_follows_the_room_there_is() {
        // Room for the whole friend and the headroom above: full height.
        assert_eq!(fitting_rows(30, 18), Some(18));
        assert_eq!(fitting_rows(20, 18), Some(18));
        // Less room: as tall as fits, in whole steps.
        assert_eq!(fitting_rows(19, 18), Some(16));
        assert_eq!(fitting_rows(15, 18), Some(12));
        // Too little to be worth drawing.
        assert_eq!(fitting_rows(9, 18), None);
        assert_eq!(fitting_rows(0, 18), None);
    }

    #[test]
    fn a_frame_is_a_whole_number_of_cells_each_way() {
        assert_eq!(frame_size_px(18, 0.5, (10, 20)), (180, 360));
        assert_eq!(frame_size_px(18, 0.52, (10, 20)), (190, 360));
        assert_eq!(frame_size_px(10, 0.5, (8, 16)), (80, 160));
    }
}
