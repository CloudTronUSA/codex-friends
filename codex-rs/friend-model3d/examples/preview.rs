//! Draw a friend in the terminal as sixel, save it as PNG, or spin it in
//! place and report timings.
//!
//! ```text
//! cargo run -p codex-friend-model3d --example preview -- FRIEND.json [options]
//!
//!   --look-at X,Y,Z    point the camera looks at (default: the friend file's framing)
//!   --view-height H    height of model space in view (default: likewise)
//!   --rows N           height in terminal rows (default: 16)
//!   --cell-px WxH      pixels per terminal cell (default: 10x20)
//!   --size WxH         exact output size in pixels (overrides --rows)
//!   --yaw DEG          turn the camera around the character (default: 0)
//!   --pitch DEG        raise the camera (default: the framing's own pitch)
//!   --eyes NAME        eye drawing, by its name in the friend file
//!   --mouth NAME       mouth drawing, likewise
//!   --bind-pose        use the model's own pose instead of the rest pose
//!   --supersample N    buffer pixels per output pixel, 1-4 (default: 3)
//!   --background HEX   terminal background colour that sixel edges blend toward,
//!                      as RRGGBB, or "none" for hard edges (default: 0c0c0c)
//!   --png PATH         save the frame exactly as the sixel shows it, as PNG
//!   --raw-png PATH     save the full-colour frame with soft edges as PNG
//!   --debug-dir DIR    save depth, normal and material buffers as PNGs
//!   --no-sixel         do not write sixel to the terminal
//!   --spin SECONDS     turn the character in place for this long, then print timings
//!   --actions PATH     actions file (default: the one the friend file names)
//!   --from ACTION      with --strip: start in ACTION and show the change to
//!                      --animate ACTION, over --seconds (default: 1)
//!   --animate ACTION   play an action in the terminal (see --seconds)
//!   --demo             walk through every situation using the director
//!   --mood NAME[:0-1]  one of the friend's emotions, and its intensity, for
//!                      --animate and --demo
//!   --attention 0-1    how much the head turns to the viewer (default: the
//!                      friend file's eyeContact)
//!   --seconds N        how long --animate plays, or each --demo step (default: 8 / 4)
//!   --strip PATH       save evenly spaced frames of --animate ACTION side by side as PNG
//!   --frames N         number of frames in the strip (default: 8)
//!   --times A,B,...    with --strip: capture at these seconds instead
//! ```

use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use codex_friend_model3d::Camera;
use codex_friend_model3d::Character;
use codex_friend_model3d::FaceState;
use codex_friend_model3d::Frame;
use codex_friend_model3d::Pose;
use codex_friend_model3d::Renderer;
use codex_friend_model3d::anim::Animator;
use codex_friend_model3d::anim::director::Director;
use codex_friend_model3d::anim::director::Mood;
use codex_friend_model3d::anim::director::Situation;
use codex_friend_model3d::anim::unvoiced_speech_level;

struct Options {
    friend: PathBuf,
    look_at: Option<[f32; 3]>,
    view_height: Option<f32>,
    rows: usize,
    cell: (usize, usize),
    size: Option<(usize, usize)>,
    yaw: f32,
    pitch: Option<f32>,
    face: FaceState,
    bind_pose: bool,
    supersample: usize,
    background: Option<[u8; 3]>,
    png: Option<PathBuf>,
    raw_png: Option<PathBuf>,
    debug_dir: Option<PathBuf>,
    sixel: bool,
    spin: Option<f32>,
    actions: Option<PathBuf>,
    animate: Option<String>,
    demo: bool,
    /// An emotion of the friend's, by name, and its intensity.
    mood: Option<(String, f32)>,
    attention: Option<f32>,
    seconds: Option<f32>,
    strip: Option<PathBuf>,
    from: Option<String>,
    times: Vec<f32>,
    frames: usize,
}

fn main() -> Result<()> {
    let options = parse_args(std::env::args().skip(1).collect())?;

    let load_started = Instant::now();
    let character = Character::load(&options.friend)?;
    let load_time = load_started.elapsed();

    let mut framing = character.framing();
    if let Some(center) = options.look_at {
        framing.center = center;
    }
    if let Some(height) = options.view_height {
        framing.height = height;
    }
    let (width, height) = options.size.unwrap_or_else(|| {
        let height = options.rows * options.cell.1;
        let width = (height as f32 * framing.aspect).round() as usize;
        // Whole cells keep the image aligned with the text grid.
        (width.div_ceil(options.cell.0) * options.cell.0, height)
    });
    let mut camera = Camera::from_framing(&framing);
    camera.yaw = options.yaw.to_radians();
    if let Some(pitch) = options.pitch {
        camera.pitch = pitch.to_radians();
    }
    let pose = if options.bind_pose {
        Pose::bind(&character.model)
    } else {
        character.rest_pose()
    };
    let mut renderer = Renderer::with_supersample(width, height, options.supersample);
    renderer.set_background(options.background);

    eprintln!(
        "loaded {} triangles, {} joints, {} palette colours in {:.0} ms; frame {width}x{height} px",
        character.model.triangle_count(),
        character.model.joints.len(),
        character.palette.colors().len(),
        load_time.as_secs_f64() * 1000.0,
    );

    if options.animate.is_some() || options.demo {
        let actions_path = options
            .actions
            .clone()
            .unwrap_or_else(|| character.actions_path());
        let mut animator = Animator::load(&character, &actions_path)?;
        animator.set_attention(
            options
                .attention
                .unwrap_or(character.config.motion.eye_contact),
        );
        animator.set_viewer(camera.eye());
        let stage = Stage {
            director: Director::new(&character.config, animator.actions())?,
            mood: match &options.mood {
                Some((name, intensity)) => Mood {
                    emotion: Some(character.config.motion.emotion(name).with_context(|| {
                        let known: Vec<&str> = character.config.motion.emotion_names().collect();
                        format!(
                            "unknown emotion {name:?}; the friend has: {}",
                            known.join(", ")
                        )
                    })?),
                    intensity: *intensity,
                },
                None => Mood::NEUTRAL,
            },
        };
        if let Some(path) = &options.strip {
            return strip(
                &character,
                &mut renderer,
                &mut animator,
                &options,
                &stage,
                camera,
                path,
            );
        }
        return animate(
            &character,
            &mut renderer,
            &mut animator,
            &options,
            &stage,
            camera,
        );
    }

    if let Some(seconds) = options.spin {
        return spin(&character, &mut renderer, &pose, &options, camera, seconds);
    }

    let frame = renderer
        .render(&character, &pose, &options.face, &camera)
        .clone();
    if let Some(path) = &options.png {
        save_png(path, &frame, &frame.quantized_rgba(&character.palette))?;
    }
    if let Some(path) = &options.raw_png {
        save_png(path, &frame, &frame.rgba)?;
    }
    if let Some(dir) = &options.debug_dir {
        save_debug_buffers(dir, &renderer)?;
    }
    if options.sixel {
        enable_terminal_sequences();
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(&frame.to_sixel(&character.palette))?;
        stdout.write_all(b"\n")?;
        stdout.flush()?;
    }
    Ok(())
}

/// Who decides what the friend does, and the mood asked for.
struct Stage {
    director: Director,
    mood: Mood,
}

impl Stage {
    /// Put the mood asked for on an action that was started by name.
    fn wear_mood(&self, animator: &mut Animator) -> Result<()> {
        if self.mood.emotion.is_none() {
            return Ok(());
        }
        let mut directive =
            self.director
                .direct(Situation::Idle, self.mood, /*speaking*/ false);
        directive.action = animator.current_action().to_string();
        animator.apply(&directive, 0.0)
    }
}

/// Draws successive sixel frames over one another at a fixed spot in the terminal.
struct TerminalPlayer {
    stdout: std::io::Stdout,
    enabled: bool,
    rows: usize,
    blank_row: String,
    started: Instant,
    render_time: Duration,
    encode_time: Duration,
    write_time: Duration,
    bytes: usize,
    frames: usize,
}

impl TerminalPlayer {
    fn start(renderer: &Renderer, options: &Options) -> Result<Self> {
        let (width, height) = renderer.size();
        let columns = width.div_ceil(options.cell.0);
        let rows = height.div_ceil(options.cell.1);
        let mut stdout = std::io::stdout();
        if options.sixel {
            enable_terminal_sequences();
            // Reserve the rows first so the image never scrolls the screen,
            // then remember the top-left corner and hide the cursor.
            stdout.write_all("\n".repeat(rows + 2).as_bytes())?;
            write!(stdout, "\x1b[{}A\x1b7\x1b[?25l", rows + 2)?;
            stdout.flush()?;
        }
        Ok(Self {
            stdout,
            enabled: options.sixel,
            rows,
            blank_row: format!("{}\x1b[{columns}D\x1b[1B", " ".repeat(columns)),
            started: Instant::now(),
            render_time: Duration::ZERO,
            encode_time: Duration::ZERO,
            write_time: Duration::ZERO,
            bytes: 0,
            frames: 0,
        })
    }

    fn elapsed(&self) -> f32 {
        self.started.elapsed().as_secs_f32()
    }

    /// Encode and draw one frame, with an optional caption line under it.
    fn show(
        &mut self,
        character: &Character,
        frame: &Frame,
        render_time: Duration,
        caption: &str,
    ) -> Result<()> {
        self.render_time += render_time;
        let encode_started = Instant::now();
        let sixel = frame.to_sixel(&character.palette);
        self.encode_time += encode_started.elapsed();
        self.bytes += sixel.len();
        self.frames += 1;
        if !self.enabled {
            return Ok(());
        }

        let write_started = Instant::now();
        // Inside one synchronized update: erase the previous frame's cells
        // (transparent pixels would otherwise keep old content), then draw
        // the new frame from the same corner.
        self.stdout.write_all(b"\x1b[?2026h\x1b8")?;
        for _ in 0..self.rows {
            self.stdout.write_all(self.blank_row.as_bytes())?;
        }
        write!(self.stdout, "\x1b[2K{caption}")?;
        self.stdout.write_all(b"\x1b8")?;
        self.stdout.write_all(&sixel)?;
        self.stdout.write_all(b"\x1b[?2026l")?;
        self.stdout.flush()?;
        self.write_time += write_started.elapsed();
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        let total = self.started.elapsed();
        if self.enabled {
            writeln!(self.stdout, "\x1b8\x1b[{}B\x1b[?25h", self.rows + 1)?;
            self.stdout.flush()?;
        }
        let frames = self.frames.max(1) as f64;
        let per_frame = |time: Duration| time.as_secs_f64() * 1000.0 / frames;
        eprintln!(
            "{} frames in {:.1} s = {:.1} fps",
            self.frames,
            total.as_secs_f64(),
            self.frames as f64 / total.as_secs_f64()
        );
        eprintln!(
            "per frame: render {:.2} ms, sixel encode {:.2} ms, terminal write {:.2} ms, {:.1} KB",
            per_frame(self.render_time),
            per_frame(self.encode_time),
            per_frame(self.write_time),
            self.bytes as f64 / frames / 1024.0
        );
        Ok(())
    }
}

/// Turn the camera around the character in place and report how fast frames go out.
fn spin(
    character: &Character,
    renderer: &mut Renderer,
    pose: &Pose,
    options: &Options,
    mut camera: Camera,
    seconds: f32,
) -> Result<()> {
    let mut player = TerminalPlayer::start(renderer, options)?;
    while player.elapsed() < seconds.max(0.1) {
        camera.yaw = options.yaw.to_radians() + player.elapsed() / 4.0 * std::f32::consts::TAU;
        let render_started = Instant::now();
        let frame = renderer.render(character, pose, &options.face, &camera);
        let render_time = render_started.elapsed();
        player.show(character, frame, render_time, "")?;
    }
    player.finish()
}

/// Play one action, or walk through every situation, in the terminal.
fn animate(
    character: &Character,
    renderer: &mut Renderer,
    animator: &mut Animator,
    options: &Options,
    stage: &Stage,
    camera: Camera,
) -> Result<()> {
    let (director, mood) = (&stage.director, stage.mood);
    let mood_name = options.mood.as_ref().map_or("no mood", |(name, _)| name);
    // The action played while speaking at rest, if the friend has one.
    let speaking_action = director
        .direct(Situation::Idle, Mood::NEUTRAL, /*speaking*/ true)
        .action;
    let step_seconds = options
        .seconds
        .unwrap_or(if options.demo { 4.0 } else { 8.0 });
    // The demo walks through the situations. One whose action repeats is
    // held for the step time; one whose action plays through once is held
    // only until the gesture is done, and the next situation then takes over
    // from the gesture itself rather than from the rest it would return to.
    // After the last, the character is left to come to rest.
    let total = if options.demo {
        f32::INFINITY
    } else {
        step_seconds
    };
    if let Some(action) = &options.animate {
        animator.play(action, 0.0)?;
        stage.wear_mood(animator)?;
        if options.face != FaceState::default() {
            animator.set_face(&options.face.eyes, &options.face.mouth);
        }
    }

    let mut player = TerminalPlayer::start(renderer, options)?;
    let mut previous = 0.0f32;
    let mut step = usize::MAX;
    let mut step_started = 0.0f32;
    let mut step_action = String::new();
    let mut entered = false;
    let mut rest_from: Option<f32> = None;
    let mut settling_from: Option<f32> = None;
    while player.elapsed() < total {
        let now = player.elapsed();
        let dt = (now - previous).min(0.1);
        previous = now;

        let mut caption = String::new();
        if options.demo {
            let into = now - step_started;
            // Move on when this situation has had its time.
            if step != usize::MAX {
                let gesture = animator.action_loops(&step_action) == Some(false);
                // A gesture is left to finish and begin to settle; the next
                // situation comes in during the settling, not after a spell
                // of standing idle.
                if gesture && settling_from.is_none() && animator.current_action() != step_action {
                    settling_from = Some(now);
                }
                let over = if gesture {
                    settling_from.is_some_and(|from| now - from >= 0.9)
                } else {
                    into >= step_seconds
                };
                if over && step + 1 < Situation::ALL.len() {
                    step += 1;
                    step_started = now;
                    entered = false;
                    settling_from = None;
                } else if over && rest_from.is_none() {
                    rest_from = Some(now);
                }
            } else {
                step = 0;
                step_started = now;
            }
            if rest_from.is_some_and(|from| now - from > 3.5) {
                break;
            }
            let into = now - step_started;
            let situation = Situation::ALL[step];
            // Speak during the second half of the idle step, and for a while
            // in the middle of thinking: a line can be spoken in any pose.
            let speaking = match situation {
                Situation::Idle => into > step_seconds * 0.5,
                Situation::Thinking => into > step_seconds * 0.35 && into < step_seconds * 0.75,
                _ => false,
            };
            if rest_from.is_none() && (!entered || situation == Situation::Idle) {
                entered = true;
                let directive = director.direct(situation, mood, speaking);
                step_action.clone_from(&directive.action);
                animator.apply(&directive, codex_friend_model3d::anim::CHANGE_TIME)?;
            }
            animator.set_speech_level(if speaking {
                unvoiced_speech_level(now)
            } else {
                0.0
            });
            caption = format!(
                "{} ({mood_name}{})",
                situation.name(),
                if speaking { ", speaking" } else { "" }
            );
        } else if animator.current_action() == speaking_action
            && options.animate.as_deref() == Some(speaking_action.as_str())
        {
            animator.set_speech_level(unvoiced_speech_level(now));
        }

        let render_started = Instant::now();
        let animation = animator.update(&character.model, dt);
        let frame = renderer.render(character, animation.pose, &animation.face, &camera);
        let render_time = render_started.elapsed();
        player.show(character, frame, render_time, &caption)?;
    }
    player.finish()
}

/// Save evenly spaced frames of one action side by side.
fn strip(
    character: &Character,
    renderer: &mut Renderer,
    animator: &mut Animator,
    options: &Options,
    stage: &Stage,
    camera: Camera,
    path: &Path,
) -> Result<()> {
    let action = options
        .animate
        .as_deref()
        .context("--strip needs --animate ACTION")?;
    let duration = match &options.from {
        // A change of action: settle into the first, then switch the way a
        // change of situation does, and watch the handover.
        Some(from) => {
            animator.play(from, 0.0)?;
            let settle = animator.action_duration(from).unwrap_or(4.0) * 0.5;
            let mut time = 0.0;
            while time < settle {
                animator.update(&character.model, 1.0 / 30.0);
                time += 1.0 / 30.0;
            }
            animator.change_to(action)?;
            options.seconds.unwrap_or(1.0)
        }
        None => {
            animator.play(action, 0.0)?;
            options
                .seconds
                .or_else(|| animator.action_duration(action))
                .unwrap_or(4.0)
        }
    };
    stage.wear_mood(animator)?;
    if options.face != FaceState::default() {
        animator.set_face(&options.face.eyes, &options.face.mouth);
    }
    let count = if options.times.is_empty() {
        options.frames.max(1)
    } else {
        options.times.len()
    };
    let (width, height) = renderer.size();
    let background = options.background.unwrap_or([0x16, 0x16, 0x1e]);
    let mut sheet = image::RgbaImage::from_pixel(
        (width * count) as u32,
        height as u32,
        image::Rgba([background[0], background[1], background[2], 255]),
    );

    // Step the animation at a steady rate so springs and blinks behave as in
    // playback, and capture a frame at each evenly spaced time.
    let tick = 1.0 / 30.0;
    let mut time = 0.0f32;
    for index in 0..count {
        let capture_at = match options.times.get(index) {
            Some(time) => *time,
            None => duration * index as f32 / count as f32,
        };
        let mut animation = animator.update(&character.model, 0.0);
        while time + tick <= capture_at {
            time += tick;
            animation = animator.update(&character.model, tick);
        }
        let frame = renderer.render(character, animation.pose, &animation.face, &camera);
        for y in 0..height {
            for x in 0..width {
                let at = (y * width + x) * 4;
                let alpha = u32::from(frame.rgba[at + 3]);
                if alpha == 0 {
                    continue;
                }
                let mut pixel = [0u8, 0, 0, 255];
                for channel in 0..3 {
                    let over = u32::from(frame.rgba[at + channel]) * alpha;
                    let under = u32::from(background[channel]) * (255 - alpha);
                    pixel[channel] = ((over + under + 127) / 255) as u8;
                }
                sheet.put_pixel((index * width + x) as u32, y as u32, image::Rgba(pixel));
            }
        }
    }
    sheet
        .save_with_format(path, image::ImageFormat::Png)
        .with_context(|| format!("write {}", path.display()))?;
    eprintln!(
        "saved {count} frames of {action} ({duration:.1} s) to {}",
        path.display()
    );
    Ok(())
}

fn save_png(path: &Path, frame: &Frame, rgba: &[u8]) -> Result<()> {
    let image = image::RgbaImage::from_raw(frame.width as u32, frame.height as u32, rgba.to_vec())
        .context("frame buffer does not match its dimensions")?;
    image
        .save_with_format(path, image::ImageFormat::Png)
        .with_context(|| format!("write {}", path.display()))
}

fn save_debug_buffers(dir: &Path, renderer: &Renderer) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let buffer = renderer.buffers();
    let (width, height) = (buffer.width as u32, buffer.height as u32);
    let covered_depths = || buffer.depth.iter().copied().filter(|d| d.is_finite());
    let near = covered_depths().fold(f32::INFINITY, f32::min);
    let far = covered_depths().fold(f32::NEG_INFINITY, f32::max);
    let range = (far - near).max(1e-6);

    let mut depth = Vec::with_capacity(buffer.depth.len() * 4);
    let mut normal = Vec::with_capacity(buffer.depth.len() * 4);
    let mut material = Vec::with_capacity(buffer.depth.len() * 4);
    let mut albedo = Vec::with_capacity(buffer.depth.len() * 4);
    for index in 0..buffer.depth.len() {
        if !buffer.covered(index) {
            for out in [&mut depth, &mut normal, &mut material, &mut albedo] {
                out.extend_from_slice(&[0, 0, 0, 0]);
            }
            continue;
        }
        let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        let shade = byte(1.0 - (buffer.depth[index] - near) / range);
        depth.extend_from_slice(&[shade, shade, shade, 255]);
        let n = buffer.normal[index];
        normal.extend_from_slice(&[
            byte(n.x * 0.5 + 0.5),
            byte(n.y * 0.5 + 0.5),
            byte(n.z * 0.5 + 0.5),
            255,
        ]);
        let id = u32::from(buffer.material[index]) + 1;
        material.extend_from_slice(&[
            (id * 97 % 256) as u8,
            (id * 57 % 256) as u8,
            (id * 181 % 256) as u8,
            255,
        ]);
        let a = buffer.albedo[index];
        albedo.extend_from_slice(&[byte(a[0]), byte(a[1]), byte(a[2]), 255]);
    }
    for (name, pixels) in [
        ("depth.png", depth),
        ("normal.png", normal),
        ("material.png", material),
        ("albedo.png", albedo),
    ] {
        let path = dir.join(name);
        image::RgbaImage::from_raw(width, height, pixels)
            .context("debug buffer does not match its dimensions")?
            .save_with_format(&path, image::ImageFormat::Png)
            .with_context(|| format!("write {}", path.display()))?;
    }
    Ok(())
}

fn parse_args(args: Vec<String>) -> Result<Options> {
    let mut options = Options {
        friend: PathBuf::new(),
        look_at: None,
        view_height: None,
        rows: 16,
        cell: (10, 20),
        size: None,
        yaw: 0.0,
        pitch: None,
        face: FaceState::default(),
        bind_pose: false,
        supersample: 3,
        background: Some([0x0c, 0x0c, 0x0c]),
        png: None,
        raw_png: None,
        debug_dir: None,
        sixel: true,
        spin: None,
        actions: None,
        animate: None,
        demo: false,
        mood: None,
        attention: None,
        seconds: None,
        strip: None,
        from: None,
        times: Vec::new(),
        frames: 8,
    };
    let mut friend = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().with_context(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--look-at" => {
                let numbers = value("--look-at")?
                    .split(',')
                    .map(|number| parse_number(number.trim(), "--look-at"))
                    .collect::<Result<Vec<f32>>>()?;
                let [x, y, z] = numbers[..] else {
                    bail!("--look-at expects X,Y,Z");
                };
                options.look_at = Some([x, y, z]);
            }
            "--view-height" => {
                options.view_height =
                    Some(parse_number(&value("--view-height")?, "--view-height")?);
            }
            "--rows" => options.rows = parse_number(&value("--rows")?, "--rows")?,
            "--cell-px" => options.cell = parse_pair(&value("--cell-px")?, "--cell-px")?,
            "--size" => options.size = Some(parse_pair(&value("--size")?, "--size")?),
            "--yaw" => options.yaw = parse_number(&value("--yaw")?, "--yaw")?,
            "--pitch" => options.pitch = Some(parse_number(&value("--pitch")?, "--pitch")?),
            "--eyes" => options.face.eyes = value("--eyes")?,
            "--mouth" => options.face.mouth = value("--mouth")?,
            "--bind-pose" => options.bind_pose = true,
            "--supersample" => {
                options.supersample = parse_number(&value("--supersample")?, "--supersample")?;
            }
            "--background" => options.background = parse_background(&value("--background")?)?,
            "--png" => options.png = Some(PathBuf::from(value("--png")?)),
            "--raw-png" => options.raw_png = Some(PathBuf::from(value("--raw-png")?)),
            "--debug-dir" => options.debug_dir = Some(PathBuf::from(value("--debug-dir")?)),
            "--no-sixel" => options.sixel = false,
            "--spin" => options.spin = Some(parse_number(&value("--spin")?, "--spin")?),
            "--actions" => options.actions = Some(PathBuf::from(value("--actions")?)),
            "--animate" => options.animate = Some(value("--animate")?),
            "--demo" => options.demo = true,
            "--mood" => options.mood = Some(parse_mood(&value("--mood")?)?),
            "--attention" => {
                options.attention = Some(parse_number(&value("--attention")?, "--attention")?);
            }
            "--seconds" => {
                options.seconds = Some(parse_number(&value("--seconds")?, "--seconds")?);
            }
            "--strip" => options.strip = Some(PathBuf::from(value("--strip")?)),
            "--from" => options.from = Some(value("--from")?),
            "--times" => {
                options.times = value("--times")?
                    .split(',')
                    .map(|time| parse_number(time.trim(), "--times"))
                    .collect::<Result<_>>()?;
            }
            "--frames" => options.frames = parse_number(&value("--frames")?, "--frames")?,
            other if other.starts_with("--") => bail!("unknown option {other}"),
            other => {
                if friend.replace(PathBuf::from(other)).is_some() {
                    bail!("expected exactly one friend file");
                }
            }
        }
    }
    options.friend = friend.context("usage: preview FRIEND.json [options]")?;
    if options.rows == 0 || options.cell.0 == 0 || options.cell.1 == 0 {
        bail!("--rows and --cell-px must be greater than zero");
    }
    Ok(options)
}

fn parse_number<T: std::str::FromStr>(text: &str, name: &str) -> Result<T> {
    text.parse()
        .ok()
        .with_context(|| format!("{name} expects a number, got {text:?}"))
}

fn parse_mood(text: &str) -> Result<(String, f32)> {
    Ok(match text.split_once(':') {
        Some((name, intensity)) => (name.to_string(), parse_number(intensity, "--mood")?),
        None => (text.to_string(), 1.0),
    })
}

fn parse_background(text: &str) -> Result<Option<[u8; 3]>> {
    if text == "none" {
        return Ok(None);
    }
    let hex = text.trim_start_matches('#');
    let value = u32::from_str_radix(hex, 16)
        .ok()
        .filter(|_| hex.len() == 6)
        .with_context(|| format!("--background expects RRGGBB or none, got {text:?}"))?;
    Ok(Some([(value >> 16) as u8, (value >> 8) as u8, value as u8]))
}

fn parse_pair(text: &str, name: &str) -> Result<(usize, usize)> {
    let (width, height) = text
        .split_once(['x', 'X'])
        .with_context(|| format!("{name} expects WIDTHxHEIGHT, got {text:?}"))?;
    Ok((parse_number(width, name)?, parse_number(height, name)?))
}

/// Ask the Windows console to interpret escape sequences written to stdout.
///
/// Terminals on other systems always do. On Windows a console program must
/// opt in, otherwise the sixel data is printed as text.
#[cfg(windows)]
fn enable_terminal_sequences() {
    use std::ffi::c_void;

    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const ENABLE_PROCESSED_OUTPUT: u32 = 0x0001;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(handle: u32) -> *mut c_void;
        fn GetConsoleMode(handle: *mut c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(handle: *mut c_void, mode: u32) -> i32;
    }

    // SAFETY: these calls only read and update the mode flags of this
    // process's own standard output handle; failure (for example when output
    // is redirected to a file) is reported by return value and ignored.
    unsafe {
        let handle = GetStdHandle(STD_OUTPUT_HANDLE);
        let mut mode = 0u32;
        if GetConsoleMode(handle, &mut mode) != 0 {
            SetConsoleMode(
                handle,
                mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING,
            );
        }
    }
}

#[cfg(not(windows))]
fn enable_terminal_sequences() {}
