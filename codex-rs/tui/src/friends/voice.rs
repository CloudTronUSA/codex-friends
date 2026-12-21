//! A friend's voice: each line is spoken by a speech service and played as
//! it arrives, and how loud it is at each moment moves the friend's mouth.
//!
//! One thread owns the voice. For each line it asks the service for speech
//! as a stream of PCM and feeds what comes back to the sound card. Playback
//! and the request run together: sound starts as soon as a little is
//! buffered, well before the whole line has been generated. A line being
//! said is finished before the next; if several pile up behind it, only the
//! newest is said, so that the voice never falls behind what is happening.
//!
//! Two services are spoken to, each in its own way:
//!
//! - ElevenLabs, over its Text to Dialogue WebSocket. The key is sent as the
//!   first message, as that endpoint requires.
//! - MOSS, over an HTTP request whose response is the PCM itself. The format
//!   of the sound is given in the response's headers.
//!
//! Which voice a friend has is part of the friend: `voice` in `friend.json`
//! names a service and a voice of it. The key to a service is the user's,
//! and is kept the way the Codex sign-in is: in a file of its own in the
//! Codex home, `auth-elevenlabs.json` as `{"ELEVENLABS_API_KEY": "..."}` or
//! `auth-moss.json` as `{"MOSS_API_KEY": "..."}`. The environment variable
//! of the same name is used instead when it is set. Without a voice or
//! without a key a friend is silent and everything else works the same. A
//! key is read when a friend is loaded and held in memory, and is never
//! logged.

use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use base64::Engine as _;
use codex_http_client::ClientRouteClass;
use codex_http_client::HttpClientBuilder;
use codex_http_client::HttpClientFactory;
use codex_http_client::HttpResponse;
use cpal::FromSample;
use cpal::SampleFormat;
use cpal::SizedSample;
use cpal::traits::DeviceTrait;
use cpal::traits::HostTrait;
use cpal::traits::StreamTrait;
use futures::SinkExt;
use futures::StreamExt;
use serde_json::json;
use tokio_tungstenite::tungstenite::Message;

use super::manifest::FriendVoice;
use super::manifest::VoiceProvider;

const ELEVENLABS_ENDPOINT: &str = "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input";
/// What ElevenLabs is asked for and sends back: signed 16-bit mono.
const ELEVENLABS_PCM: PcmFormat = PcmFormat {
    rate: 24_000,
    channels: 1,
};
const MOSS_ENDPOINT: &str = "https://api.mosi.cn/v1/audio/speech";
/// The headers in which MOSS says what the PCM it streams is.
const MOSS_RATE_HEADER: &str = "x-sample-rate";
const MOSS_CHANNELS_HEADER: &str = "x-channels";
const MOSS_BIT_DEPTH_HEADER: &str = "x-bit-depth";
/// The most of a refusal's body that is read to find out why.
const MAX_REFUSAL_BYTES: usize = 4096;

/// Sound is held back until this much is buffered, so that a slow first
/// packet does not make the start of a line stutter.
const PREBUFFER: Duration = Duration::from_millis(120);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(8);
/// The longest the server may go quiet before or in the middle of a line.
const SILENCE_TIMEOUT: Duration = Duration::from_secs(15);

/// A voice at this loudness (root mean square of samples in -1..1) opens
/// the mouth all the way.
const FULL_MOUTH_LOUDNESS: f32 = 0.22;
/// How fast the mouth follows the voice down, per second. It follows it up
/// at once.
const MOUTH_RELEASE_PER_SECOND: f32 = 9.0;

impl VoiceProvider {
    /// What the service is called where the user reads it.
    fn name(self) -> &'static str {
        match self {
            Self::ElevenLabs => "ElevenLabs",
            Self::Moss => "MOSS",
        }
    }

    /// The environment variable, and the field of the key file, that holds
    /// the user's key to the service.
    fn key_name(self) -> &'static str {
        match self {
            Self::ElevenLabs => "ELEVENLABS_API_KEY",
            Self::Moss => "MOSS_API_KEY",
        }
    }

    /// The file in the Codex home that holds the key, beside `auth.json`.
    fn key_file(self) -> &'static str {
        match self {
            Self::ElevenLabs => "auth-elevenlabs.json",
            Self::Moss => "auth-moss.json",
        }
    }

    /// The speech model used when a friend does not name one.
    fn default_model(self) -> &'static str {
        match self {
            Self::ElevenLabs => "eleven_v4_turbo",
            Self::Moss => "moss-tts-2.0-flash-preview",
        }
    }
}

/// How loud the voice is right now, shared with whatever draws the mouth.
#[derive(Debug, Default)]
pub(crate) struct SpeechMeter {
    /// A line has been handed to the voice and has not finished playing.
    voiced: AtomicBool,
    /// Loudness from 0 to 1, as the bits of an `f32`.
    level: AtomicU32,
    /// The number of the line being said, or last said; 0 before any.
    saying: AtomicU64,
}

impl SpeechMeter {
    /// The loudness to open the mouth by while the voice is in charge of
    /// it, or `None` when no voiced line is under way.
    pub(crate) fn level(&self) -> Option<f32> {
        self.voiced
            .load(Ordering::Relaxed)
            .then(|| f32::from_bits(self.level.load(Ordering::Relaxed)))
    }

    /// The number, as [`Voice::say`] gave it, of the line being said.
    pub(crate) fn saying(&self) -> u64 {
        self.saying.load(Ordering::Relaxed)
    }

    fn set_level(&self, level: f32) {
        self.level.store(level.to_bits(), Ordering::Relaxed);
    }

    fn set_voiced(&self, voiced: bool) {
        if !voiced {
            self.set_level(0.0);
        }
        self.voiced.store(voiced, Ordering::Relaxed);
    }
}

/// A voice of a service, and the key that lets it be asked for.
struct Credentials {
    provider: VoiceProvider,
    api_key: String,
    voice_id: String,
    model: String,
    language: Option<String>,
}

/// The key to a service stored in the Codex home, or `None` if none is.
fn stored_key(provider: VoiceProvider, codex_home: &Path) -> Result<Option<String>> {
    let path = codex_home.join(provider.key_file());
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err).with_context(|| format!("read {}", path.display())),
    };
    // Only where it went wrong is passed on. What went wrong can quote the
    // file, and the file is the key.
    let mut file: BTreeMap<String, Option<String>> =
        serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|err| {
            anyhow!(
                "{} does not read as {{\"{}\": \"...\"}} (line {}, column {})",
                path.display(),
                provider.key_name(),
                err.line(),
                err.column()
            )
        })?;
    Ok(named(file.remove(provider.key_name()).flatten()))
}

/// A value somebody wrote down, if they wrote anything.
fn named(value: Option<String>) -> Option<String> {
    value
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// The key to use: the one in the environment, else the stored one.
fn api_key(
    provider: VoiceProvider,
    from_environment: Option<String>,
    codex_home: &Path,
) -> Option<String> {
    named(from_environment).or_else(|| {
        stored_key(provider, codex_home).unwrap_or_else(|err| {
            tracing::warn!(error = %format!("{err:#}"), "friend voice key not read");
            None
        })
    })
}

/// The TUI's handle on a friend's voice.
pub(crate) struct Voice {
    lines: mpsc::Sender<(u64, String)>,
    /// The number of the newest line handed over.
    newest: Arc<AtomicU64>,
    meter: Arc<SpeechMeter>,
}

impl std::fmt::Debug for Voice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Voice").finish_non_exhaustive()
    }
}

impl Voice {
    /// The voice a friend names, if the user has a key for its service.
    /// `http` is how requests leave this machine, as the user has set it.
    pub(crate) fn start(
        voice: &FriendVoice,
        codex_home: &Path,
        http: HttpClientFactory,
        meter: Arc<SpeechMeter>,
    ) -> Option<Self> {
        let provider = voice.provider;
        let in_environment = std::env::var(provider.key_name()).ok();
        let Some(api_key) = api_key(provider, in_environment, codex_home) else {
            tracing::info!(
                service = provider.name(),
                "friend has a voice but no key is stored for its service; lines are shown only"
            );
            return None;
        };
        let credentials = Credentials {
            provider,
            api_key,
            voice_id: voice.voice_id.clone(),
            model: voice
                .model
                .clone()
                .unwrap_or_else(|| provider.default_model().to_string()),
            language: voice.language.clone(),
        };
        let (lines, queued) = mpsc::channel::<(u64, String)>();
        let newest = Arc::new(AtomicU64::new(0));
        let speaker = Speaker {
            credentials,
            http,
            newest: Arc::clone(&newest),
            meter: Arc::clone(&meter),
        };
        std::thread::Builder::new()
            .name("codex-friend-voice".to_string())
            .spawn(move || speaker.run(&queued))
            .ok()?;
        tracing::info!(service = provider.name(), "friend voice ready");
        Some(Self {
            lines,
            newest,
            meter,
        })
    }

    /// Speak a line once the one being said is finished, and give the
    /// number it can be recognised by when its turn comes.
    pub(crate) fn say(&self, text: &str) -> u64 {
        let number = self.newest.fetch_add(1, Ordering::SeqCst) + 1;
        // The mouth waits for the sound from here on, rather than moving
        // to a guess at it.
        self.meter.set_voiced(true);
        if self.lines.send((number, text.to_string())).is_err() {
            self.meter.set_voiced(false);
        }
        number
    }

    /// The number of the line being said now, or said last.
    pub(crate) fn saying(&self) -> u64 {
        self.meter.saying()
    }
}

/// A line on its way in from a service.
enum Incoming {
    ElevenLabs(
        Box<
            tokio_tungstenite::WebSocketStream<
                tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
            >,
        >,
    ),
    Moss {
        response: Box<HttpResponse>,
        format: PcmFormat,
    },
}

impl Incoming {
    fn format(&self) -> PcmFormat {
        match self {
            Self::ElevenLabs(_) => ELEVENLABS_PCM,
            Self::Moss { format, .. } => *format,
        }
    }

    /// Read the line's audio to its end, handing each piece of PCM to
    /// `heard`.
    async fn receive(&mut self, mut heard: impl FnMut(&[u8])) -> Result<()> {
        match self {
            Self::ElevenLabs(socket) => loop {
                let next = tokio::time::timeout(SILENCE_TIMEOUT, socket.next())
                    .await
                    .context("the voice service went quiet")?;
                let Some(message) = next else {
                    return Ok(());
                };
                let message = match message.context("read from the voice service")? {
                    Message::Text(text) => text,
                    Message::Close(_) => return Ok(()),
                    _ => continue,
                };
                let message: serde_json::Value = serde_json::from_str(&message)
                    .context("voice service sent something unreadable")?;
                if let Some(error) = message.get("error").filter(|error| !error.is_null()) {
                    bail!("voice service refused the line: {error}");
                }
                if let Some(audio) = message.get("audio").and_then(serde_json::Value::as_str) {
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(audio)
                        .context("voice service sent audio that does not decode")?;
                    heard(&bytes);
                }
                if message.get("is_final").and_then(serde_json::Value::as_bool) == Some(true) {
                    return Ok(());
                }
            },
            Self::Moss { response, .. } => loop {
                let chunk = tokio::time::timeout(SILENCE_TIMEOUT, response.chunk())
                    .await
                    .context("the voice service went quiet")?
                    .context("read from the voice service")?;
                match chunk {
                    Some(bytes) => heard(&bytes),
                    None => return Ok(()),
                }
            },
        }
    }
}

struct Speaker {
    credentials: Credentials,
    http: HttpClientFactory,
    newest: Arc<AtomicU64>,
    meter: Arc<SpeechMeter>,
}

impl Speaker {
    fn run(self, queued: &mpsc::Receiver<(u64, String)>) {
        let runtime = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(runtime) => runtime,
            Err(err) => {
                tracing::warn!(error = %err, "friend voice has no runtime");
                self.meter.set_voiced(false);
                return;
            }
        };
        while let Ok(mut line) = queued.recv() {
            // Of the lines that piled up during the last one, only the
            // newest is still about what is happening.
            while let Ok(newer) = queued.try_recv() {
                line = newer;
            }
            let (number, text) = line;
            if let Err(err) = runtime.block_on(self.speak(number, &text)) {
                tracing::warn!(error = %format!("{err:#}"), "friend line not spoken");
                // It is still this line's turn, sound or no sound: what is
                // shown as being said must be this line and not an older one.
                self.meter.saying.store(number, Ordering::Relaxed);
            }
            if number == self.newest.load(Ordering::SeqCst) {
                self.meter.set_voiced(false);
            }
        }
    }

    /// Fetch and play one line. Returns when it has been heard to the end.
    async fn speak(&self, number: u64, text: &str) -> Result<()> {
        let mut incoming = self.request(text).await?;
        let playing = Arc::new(Mutex::new(Playing::new(incoming.format())));
        let output = Output::open(Arc::clone(&playing), Arc::clone(&self.meter))?;
        let mut announced = false;
        incoming
            .receive(|bytes| {
                if !std::mem::replace(&mut announced, true) {
                    // Sound is about to start: this is the line being said.
                    self.meter.saying.store(number, Ordering::Relaxed);
                }
                lock(&playing).push_pcm(bytes);
            })
            .await?;
        lock(&playing).complete = true;

        // The request is over; the sound is not. Wait for it to play out.
        while !lock(&playing).heard_out() && !output.failed() {
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        Ok(())
    }

    /// Ask the friend's service to speak one line.
    async fn request(&self, text: &str) -> Result<Incoming> {
        match self.credentials.provider {
            VoiceProvider::ElevenLabs => self.request_elevenlabs(text).await,
            VoiceProvider::Moss => self.request_moss(text).await,
        }
    }

    /// Open the socket and send one line to be spoken.
    async fn request_elevenlabs(&self, text: &str) -> Result<Incoming> {
        codex_utils_rustls_provider::ensure_rustls_crypto_provider();
        let url = format!(
            "{ELEVENLABS_ENDPOINT}?model_id={}&output_format=pcm_{}",
            self.credentials.model, ELEVENLABS_PCM.rate
        );
        let (mut socket, _) =
            tokio::time::timeout(CONNECT_TIMEOUT, tokio_tungstenite::connect_async(url))
                .await
                .context("connect to the voice service timed out")?
                .context("connect to the voice service")?;
        let voice = &self.credentials.voice_id;
        for message in [
            json!({"voices": [voice], "xi_api_key": self.credentials.api_key}),
            json!({"inputs": [{"text": text, "voice_id": voice, "new_turn": true}]}),
            // Speak what was sent, however short, and close when done.
            json!({"close_socket": true}),
        ] {
            socket
                .send(Message::Text(message.to_string().into()))
                .await
                .context("send to the voice service")?;
        }
        Ok(Incoming::ElevenLabs(Box::new(socket)))
    }

    /// Post one line to be spoken; the response is its sound.
    async fn request_moss(&self, text: &str) -> Result<Incoming> {
        let client = HttpClientBuilder::new()
            .connect_timeout(CONNECT_TIMEOUT)
            // The request carries the key.
            .without_request_logging()
            .build_respecting_outbound_proxy_policy(
                &self.http,
                MOSS_ENDPOINT,
                ClientRouteClass::Other,
            )
            .map_err(|err| anyhow!("no way out to the voice service: {err}"))?;
        let mut body = json!({
            "model": self.credentials.model,
            "input": text,
            "voice_id": self.credentials.voice_id,
            "stream": true,
            "response_format": "pcm",
        });
        if let Some(language) = &self.credentials.language {
            body["language"] = json!(language);
        }
        let request = client
            .post(MOSS_ENDPOINT)
            .bearer_auth(&self.credentials.api_key)
            .json(&body)
            .send();
        let mut response = tokio::time::timeout(SILENCE_TIMEOUT, request)
            .await
            .context("the voice service did not answer")?
            .map_err(|err| anyhow!("ask the voice service: {err}"))?;
        if !response.status().is_success() {
            let status = response.status();
            let mut refusal = Vec::new();
            while refusal.len() < MAX_REFUSAL_BYTES
                && let Ok(Ok(Some(chunk))) =
                    tokio::time::timeout(SILENCE_TIMEOUT, response.chunk()).await
            {
                refusal.extend_from_slice(&chunk);
            }
            bail!(
                "voice service refused the line ({status}): {}",
                refusal_reason(&refusal)
            );
        }
        let header = |name: &str| {
            response
                .headers()
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_string)
        };
        let format = PcmFormat::from_headers(
            header(MOSS_RATE_HEADER).as_deref(),
            header(MOSS_CHANNELS_HEADER).as_deref(),
            header(MOSS_BIT_DEPTH_HEADER).as_deref(),
        )?;
        Ok(Incoming::Moss {
            response: Box::new(response),
            format,
        })
    }
}

/// Why a service turned a line down, from the body it answered with.
fn refusal_reason(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let message = serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|body| {
            let error = body.get("error")?;
            let message = error.get("message")?.as_str()?;
            Some(
                match error.get("code").and_then(serde_json::Value::as_str) {
                    Some(code) => format!("{message} ({code})"),
                    None => message.to_string(),
                },
            )
        });
    message.unwrap_or_else(|| "no reason given".to_string())
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// What a stream of signed 16-bit PCM is: samples a second, and how many
/// channels they are interleaved over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PcmFormat {
    rate: u32,
    channels: u16,
}

impl PcmFormat {
    /// The format a service states in its response headers. The rate has to
    /// be stated; one channel and sixteen bits are taken when the rest is
    /// not, and nothing but sixteen bits can be played.
    fn from_headers(
        rate: Option<&str>,
        channels: Option<&str>,
        bit_depth: Option<&str>,
    ) -> Result<Self> {
        let rate: u32 = rate
            .and_then(|rate| rate.trim().parse().ok())
            .filter(|rate| *rate > 0)
            .context("voice service did not say what rate its sound is at")?;
        let channels: u16 = match channels {
            Some(channels) => channels
                .trim()
                .parse()
                .ok()
                .filter(|channels| *channels > 0)
                .context("voice service sent sound with no channels")?,
            None => 1,
        };
        if bit_depth.is_some_and(|depth| depth.trim() != "16") {
            bail!("voice service sent sound that is not 16-bit");
        }
        Ok(Self { rate, channels })
    }
}

/// A line on its way to the sound card: what has arrived and not yet been
/// played, mixed down to one channel.
struct Playing {
    format: PcmFormat,
    samples: VecDeque<f32>,
    /// An odd byte left over when a packet split a sample in two.
    half_sample: Option<u8>,
    /// The channels of a frame that have arrived so far, summed, and how
    /// many of them there are.
    part_frame: (f32, u16),
    /// Everything of the line has arrived.
    complete: bool,
    /// Playback has begun; it is held back until enough is buffered.
    started: bool,
    /// How far between `samples[0]` and `samples[1]` playback stands.
    fraction: f32,
}

impl Playing {
    fn new(format: PcmFormat) -> Self {
        Self {
            format,
            samples: VecDeque::new(),
            half_sample: None,
            part_frame: (0.0, 0),
            complete: false,
            started: false,
            fraction: 0.0,
        }
    }

    fn push_pcm(&mut self, bytes: &[u8]) {
        let mut bytes = bytes.iter().copied();
        if let Some(low) = self.half_sample.take() {
            match bytes.next() {
                Some(high) => self.push_sample(low, high),
                None => self.half_sample = Some(low),
            }
        }
        while let Some(low) = bytes.next() {
            match bytes.next() {
                Some(high) => self.push_sample(low, high),
                None => self.half_sample = Some(low),
            }
        }
    }

    /// Take in one channel's sample; a whole frame of them becomes one
    /// sample to play, their mean.
    fn push_sample(&mut self, low: u8, high: u8) {
        let (sum, count) = &mut self.part_frame;
        *sum += f32::from(i16::from_le_bytes([low, high])) / 32768.0;
        *count += 1;
        if *count >= self.format.channels {
            self.samples.push_back(*sum / f32::from(*count));
            self.part_frame = (0.0, 0);
        }
    }

    /// The next sample for a device running at `output_rate`, or silence
    /// while there is nothing to play.
    fn next(&mut self, output_rate: u32) -> f32 {
        if !self.started {
            let enough = (self.format.rate as f32 * PREBUFFER.as_secs_f32()) as usize;
            if self.samples.len() < enough && !self.complete {
                return 0.0;
            }
            self.started = true;
        }
        let Some(&first) = self.samples.front() else {
            return 0.0;
        };
        let second = self.samples.get(1).copied().unwrap_or(first);
        let sample = first + (second - first) * self.fraction;
        self.fraction += self.format.rate as f32 / output_rate.max(1) as f32;
        while self.fraction >= 1.0 {
            self.fraction -= 1.0;
            if self.samples.pop_front().is_none() {
                self.fraction = 0.0;
                break;
            }
        }
        sample
    }

    fn heard_out(&self) -> bool {
        self.complete && self.samples.is_empty()
    }
}

/// The open sound device, playing whatever is in a [`Playing`].
struct Output {
    _stream: cpal::Stream,
    failed: Arc<AtomicBool>,
}

impl Output {
    fn open(playing: Arc<Mutex<Playing>>, meter: Arc<SpeechMeter>) -> Result<Self> {
        let device = cpal::default_host()
            .default_output_device()
            .context("no sound output device")?;
        let supported = device
            .default_output_config()
            .context("sound output device has no default format")?;
        let config = supported.config();
        let failed = Arc::new(AtomicBool::new(false));
        let stream = match supported.sample_format() {
            SampleFormat::I16 => build::<i16>(&device, config, playing, meter, &failed),
            SampleFormat::I32 => build::<i32>(&device, config, playing, meter, &failed),
            SampleFormat::U16 => build::<u16>(&device, config, playing, meter, &failed),
            SampleFormat::F32 => build::<f32>(&device, config, playing, meter, &failed),
            other => bail!("sound output format {other:?} is not supported"),
        }
        .context("open sound output")?;
        stream.play().context("start sound output")?;
        Ok(Self {
            _stream: stream,
            failed,
        })
    }

    fn failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }
}

fn build<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    playing: Arc<Mutex<Playing>>,
    meter: Arc<SpeechMeter>,
    failed: &Arc<AtomicBool>,
) -> Result<cpal::Stream, cpal::Error>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = usize::from(config.channels).max(1);
    let rate = config.sample_rate;
    let failed = Arc::clone(failed);
    let mut mouth = 0.0f32;
    device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            let mut playing = lock(&playing);
            let mut energy = 0.0f32;
            let mut frames = 0usize;
            for frame in data.chunks_mut(channels) {
                let sample = playing.next(rate);
                energy += sample * sample;
                frames += 1;
                frame.fill(T::from_sample(sample));
            }
            drop(playing);
            if frames > 0 {
                let loudness = (energy / frames as f32).sqrt();
                let target = (loudness / FULL_MOUTH_LOUDNESS).min(1.0);
                let release = MOUTH_RELEASE_PER_SECOND * frames as f32 / rate.max(1) as f32;
                mouth = if target > mouth {
                    target
                } else {
                    (mouth - release).max(target)
                };
                meter.set_level(mouth);
            }
        },
        move |error| {
            if error.kind() != cpal::ErrorKind::Xrun {
                failed.store(true, Ordering::Relaxed);
            }
        },
        None,
    )
}

#[cfg(test)]
mod tests {
    use codex_http_client::OutboundProxyPolicy;
    use pretty_assertions::assert_eq;

    use super::super::manifest::FriendManifest;
    use super::*;

    const MONO: PcmFormat = PcmFormat {
        rate: 24_000,
        channels: 1,
    };

    fn pcm(samples: &[i16]) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect()
    }

    fn as_i16(playing: &Playing) -> Vec<i16> {
        playing
            .samples
            .iter()
            .map(|sample| (sample * 32768.0).round() as i16)
            .collect()
    }

    /// Asks the real service for a real line and checks audio comes back.
    /// It plays nothing. `CODEX_FRIEND_TEST_FRIEND` names a friend's folder;
    /// that friend's voice is asked once, with the key to its service from
    /// the environment (`ELEVENLABS_API_KEY` or `MOSS_API_KEY`), which
    /// spends a few characters of that account's quota:
    /// `cargo test -p codex-tui --lib friends::voice -- --ignored`.
    #[test]
    #[ignore = "needs CODEX_FRIEND_TEST_FRIEND and a voice service key in the environment, and calls the service"]
    fn a_voice_service_sends_back_audio_for_a_line() {
        let folder = std::path::PathBuf::from(
            std::env::var_os("CODEX_FRIEND_TEST_FRIEND").expect("CODEX_FRIEND_TEST_FRIEND"),
        );
        let id = folder.file_name().and_then(|name| name.to_str()).unwrap();
        let friends = folder.parent().unwrap().to_path_buf();
        let friend = FriendManifest::find_in(id, &[friends]).unwrap().unwrap();
        let voice = friend.voice.expect("a friend with a voice");
        let provider = voice.provider;
        let api_key = named(std::env::var(provider.key_name()).ok())
            .unwrap_or_else(|| panic!("{} in the environment", provider.key_name()));
        let speaker = Speaker {
            credentials: Credentials {
                provider,
                api_key,
                voice_id: voice.voice_id,
                model: provider.default_model().to_string(),
                language: None,
            },
            http: HttpClientFactory::new(OutboundProxyPolicy::ReqwestDefault),
            newest: Arc::new(AtomicU64::new(1)),
            meter: Arc::default(),
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let playing = runtime
            .block_on(async {
                let mut incoming = speaker
                    .request("Well, that went better than expected.")
                    .await?;
                let mut playing = Playing::new(incoming.format());
                incoming
                    .receive(|bytes| playing.push_pcm(bytes))
                    .await
                    .map(|()| playing)
            })
            .unwrap_or_else(|err| panic!("{}: {err:#}", provider.name()));

        let seconds = playing.samples.len() as f32 / playing.format.rate as f32;
        assert!((0.5..15.0).contains(&seconds), "{seconds} s of audio");
        // It is speech, not silence.
        let loudest = playing
            .samples
            .iter()
            .fold(0.0f32, |max, s| max.max(s.abs()));
        assert!(loudest > 0.05, "loudest sample {loudest}");
    }

    #[test]
    fn the_key_is_read_from_its_file_in_the_codex_home() {
        let home = tempfile::tempdir().unwrap();
        let stored = || stored_key(VoiceProvider::ElevenLabs, home.path()).unwrap();
        assert_eq!(stored(), None);

        let write =
            |text: &str| std::fs::write(home.path().join("auth-elevenlabs.json"), text).unwrap();
        write(r#"{"ELEVENLABS_API_KEY": " sk_stored "}"#);
        assert_eq!(stored(), Some("sk_stored".to_string()));

        // As PowerShell writes it, with a byte order mark.
        write("\u{feff}{\"ELEVENLABS_API_KEY\": \"sk_stored\"}");
        assert_eq!(stored(), Some("sk_stored".to_string()));

        // A file that holds no key is no key, not a mistake.
        write(r#"{"ELEVENLABS_API_KEY": ""}"#);
        assert_eq!(stored(), None);
        write(r#"{"ELEVENLABS_API_KEY": null}"#);
        assert_eq!(stored(), None);
        write(r#"{"SOME_OTHER_KEY": "sk_other"}"#);
        assert_eq!(stored(), None);
    }

    #[test]
    fn each_service_has_a_key_of_its_own() {
        let home = tempfile::tempdir().unwrap();
        std::fs::write(
            home.path().join("auth-moss.json"),
            r#"{"MOSS_API_KEY": "sk_moss"}"#,
        )
        .unwrap();

        assert_eq!(
            stored_key(VoiceProvider::Moss, home.path()).unwrap(),
            Some("sk_moss".to_string())
        );
        assert_eq!(
            stored_key(VoiceProvider::ElevenLabs, home.path()).unwrap(),
            None
        );
    }

    #[test]
    fn a_key_file_that_does_not_read_is_reported_without_what_is_in_it() {
        let home = tempfile::tempdir().unwrap();
        for text in [
            r#"{"ELEVENLABS_API_KEY": ["sk_secret"]}"#,
            r#"{"ELEVENLABS_API_KEY": "sk_secret""#,
            "sk_secret",
        ] {
            std::fs::write(home.path().join("auth-elevenlabs.json"), text).unwrap();

            let error = format!(
                "{:#}",
                stored_key(VoiceProvider::ElevenLabs, home.path()).unwrap_err()
            );

            assert!(error.contains("auth-elevenlabs.json"), "{error}");
            assert!(!error.contains("sk_secret"), "{error}");
        }
    }

    #[test]
    fn a_key_in_the_environment_is_used_before_the_stored_one() {
        let home = tempfile::tempdir().unwrap();
        let key = |from_environment: Option<&str>| {
            api_key(
                VoiceProvider::ElevenLabs,
                from_environment.map(str::to_string),
                home.path(),
            )
        };
        assert_eq!(key(None), None);
        assert_eq!(key(Some("sk_env")), Some("sk_env".to_string()));

        std::fs::write(
            home.path().join("auth-elevenlabs.json"),
            r#"{"ELEVENLABS_API_KEY": "sk_stored"}"#,
        )
        .unwrap();

        assert_eq!(key(None), Some("sk_stored".to_string()));
        assert_eq!(key(Some("  ")), Some("sk_stored".to_string()));
        assert_eq!(key(Some("sk_env")), Some("sk_env".to_string()));
    }

    #[test]
    fn samples_split_across_packets_are_put_back_together() {
        let bytes = pcm(&[1000, -2000, 3000]);
        let mut playing = Playing::new(MONO);

        playing.push_pcm(&bytes[..3]);
        playing.push_pcm(&bytes[3..4]);
        playing.push_pcm(&bytes[4..]);

        assert_eq!(as_i16(&playing), [1000, -2000, 3000]);
        assert_eq!(playing.half_sample, None);
    }

    #[test]
    fn sound_in_several_channels_is_mixed_down_to_one() {
        let stereo = PcmFormat {
            rate: 48_000,
            channels: 2,
        };
        // Left and right of three frames, the last split across packets.
        let bytes = pcm(&[1000, 3000, -500, -1500, 200, 600]);
        let mut playing = Playing::new(stereo);

        playing.push_pcm(&bytes[..9]);
        assert_eq!(as_i16(&playing), [2000, -1000]);
        playing.push_pcm(&bytes[9..]);

        assert_eq!(as_i16(&playing), [2000, -1000, 400]);
    }

    #[test]
    fn a_service_says_what_its_sound_is_in_its_headers() {
        assert_eq!(
            PcmFormat::from_headers(Some("48000"), Some("2"), Some("16")).unwrap(),
            PcmFormat {
                rate: 48_000,
                channels: 2
            }
        );
        // One channel of sixteen bits unless told otherwise.
        assert_eq!(
            PcmFormat::from_headers(Some(" 24000 "), None, None).unwrap(),
            MONO
        );
        for (rate, channels, depth) in [
            (None, Some("2"), Some("16")),
            (Some("fast"), None, None),
            (Some("48000"), Some("0"), None),
            (Some("48000"), Some("2"), Some("24")),
        ] {
            assert!(PcmFormat::from_headers(rate, channels, depth).is_err());
        }
    }

    #[test]
    fn a_refusal_is_reported_by_what_the_service_said() {
        assert_eq!(
            refusal_reason(
                br#"{"error": {"message": "Voice does not exist", "type": "not_found_error", "code": "voice_not_found"}}"#
            ),
            "Voice does not exist (voice_not_found)"
        );
        assert_eq!(
            refusal_reason(br#"{"error": {"message": "Slow down"}}"#),
            "Slow down"
        );
        assert_eq!(refusal_reason(b"<html>502</html>"), "no reason given");
    }

    #[test]
    fn playback_waits_for_a_little_to_be_buffered_unless_that_is_all_there_is() {
        let mut playing = Playing::new(MONO);
        playing.push_pcm(&pcm(&[16384; 10]));

        // Ten samples are not enough to start on.
        assert_eq!(playing.next(MONO.rate), 0.0);
        assert_eq!(playing.samples.len(), 10);

        // But if the line is only ten samples long, it plays.
        playing.complete = true;
        assert_eq!(playing.next(MONO.rate), 0.5);
        assert_eq!(playing.samples.len(), 9);
    }

    #[test]
    fn a_faster_device_is_fed_samples_in_between() {
        let mut playing = Playing::new(MONO);
        playing.complete = true;
        playing.push_pcm(&pcm(&[0, 16384, 0]));

        // At twice the rate each sample is followed by the halfway point.
        let played: Vec<f32> = (0..6).map(|_| playing.next(MONO.rate * 2)).collect();

        assert_eq!(played, [0.0, 0.25, 0.5, 0.25, 0.0, 0.0]);
        assert!(playing.heard_out());
    }

    #[test]
    fn the_meter_reports_a_level_only_while_a_line_is_voiced() {
        let meter = SpeechMeter::default();
        assert_eq!(meter.level(), None);

        meter.set_voiced(true);
        meter.set_level(0.4);
        assert_eq!(meter.level(), Some(0.4));

        meter.set_voiced(false);
        assert_eq!(meter.level(), None);
        meter.set_voiced(true);
        assert_eq!(meter.level(), Some(0.0));
    }
}
