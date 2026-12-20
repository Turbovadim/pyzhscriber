//! Live sessions for streaming models. Audio goes out over a WebSocket while
//! it is recorded, so once recording stops only the last moment of speech is
//! left to transcribe.

use super::{Endpoint, keywords, language_hints};
use crate::audio::{AudioTap, Resampler};
use crate::settings::{AppSettings, CloudProvider};
use anyhow::{Context, Result, anyhow, bail};
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::sync::mpsc;
use std::time::Duration;
use tokio::task::JoinSet;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{HeaderValue, header::AUTHORIZATION};
use tokio_tungstenite::tungstenite::{self, Message};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// How long `finish` waits for the transcript, matching the upload timeout.
const FINISH_TIMEOUT: Duration = Duration::from_secs(60);
/// The rate the recorder taps audio at.
const INPUT_RATE: u32 = 16_000;

/// The wire dialect of a streaming model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Protocol {
    /// OpenAI's Realtime API in transcription mode.
    OpenAi,
    /// GPT-Live sessions emit separate user and assistant transcripts.
    GptLive,
    /// OpenRouter relays ElevenLabs' native protocol.
    Scribe,
    /// Mistral's realtime Voxtral endpoint.
    Mistral,
}

impl Protocol {
    pub(super) fn of(provider: CloudProvider, model: &str) -> Option<Self> {
        match provider {
            CloudProvider::OpenAi if model == "gpt-live-1" => Some(Self::GptLive),
            CloudProvider::OpenRouter => match model {
                "openai/gpt-live-1" => Some(Self::GptLive),
                "elevenlabs/scribe-v3-live" | "elevenlabs/scribe-v2-realtime" => Some(Self::Scribe),
                _ => None,
            },
            CloudProvider::OpenAi
                if ["gpt-live-transcribe", "gpt-realtime-whisper"]
                    .iter()
                    .any(|prefix| model.starts_with(prefix)) =>
            {
                Some(Self::OpenAi)
            }
            CloudProvider::Mistral
                if model.starts_with("voxtral") && model.contains("realtime") =>
            {
                Some(Self::Mistral)
            }
            _ => None,
        }
    }

    fn sample_rate(self) -> u32 {
        match self {
            Self::OpenAi | Self::GptLive => 24_000,
            Self::Mistral | Self::Scribe => INPUT_RATE,
        }
    }

    fn url(self, base_url: &str, model: &str) -> Result<String> {
        let base = base_url.replacen("https://", "wss://", 1);
        let url = match self {
            Self::GptLive if model == "gpt-live-1" => {
                reqwest::Url::parse(&format!("{base}/live/sessions"))
            }
            Self::GptLive | Self::Scribe => reqwest::Url::parse_with_params(
                "wss://openrouter.ai/api/alpha/realtime",
                [("model", model)],
            ),
            Self::OpenAi => reqwest::Url::parse_with_params(
                &format!("{base}/realtime"),
                [("intent", "transcription")],
            ),
            Self::Mistral => reqwest::Url::parse_with_params(
                &format!("{base}/audio/transcriptions/realtime"),
                [("model", model)],
            ),
        };
        Ok(url?.into())
    }

    /// Session settings, sent once before any audio. As with uploads, a
    /// single-language field is only set when exactly one language is expected.
    fn setup(self, model: &str, languages: &[String], words: &[String]) -> Value {
        match self {
            Self::GptLive => json!({
                "type": "session.start",
                "session": {
                    "model": model.trim_start_matches("openai/"),
                    "instructions": "Listen silently to the user's dictation. Do not speak or respond.",
                    "audio": {
                        "format": { "type": "audio/pcm", "rate": self.sample_rate() },
                        "output": { "voice": "marin" },
                    },
                    "delegation": { "type": "client" },
                    "store": false,
                },
            }),
            Self::Scribe => Value::Null,
            Self::OpenAi => {
                let mut transcription = json!({ "model": model });
                if model.starts_with("gpt-live-transcribe") {
                    if !languages.is_empty() {
                        transcription["languages"] = json!(languages);
                    }
                    let keywords = keywords(words).collect::<Vec<_>>();
                    if !keywords.is_empty() {
                        transcription["keywords"] = json!(keywords);
                    }
                } else {
                    if let [language] = languages {
                        transcription["language"] = json!(language);
                    }
                    if !words.is_empty() {
                        transcription["prompt"] = json!(words.join(", "));
                    }
                }
                json!({
                    "type": "session.update",
                    "session": {
                        "type": "transcription",
                        "audio": {
                            "input": {
                                "format": { "type": "audio/pcm", "rate": self.sample_rate() },
                                "transcription": transcription,
                                // Recording ends the turn, so the server never splits it.
                                "turn_detection": null,
                            },
                        },
                    },
                })
            }
            Self::Mistral => {
                let mut session = json!({
                    "audio_format": { "encoding": "pcm_s16le", "sample_rate": self.sample_rate() },
                    "target_streaming_delay_ms": 480,
                    "context_bias": words,
                });
                if let [language] = languages {
                    session["language"] = json!(language);
                }
                json!({ "type": "session.update", "session": session })
            }
        }
    }

    /// Carries 16-bit PCM at `sample_rate`.
    fn append(self, samples: &[f32]) -> Value {
        let bytes = samples
            .iter()
            .flat_map(|sample| ((sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16).to_le_bytes())
            .collect::<Vec<_>>();
        let audio = base64::engine::general_purpose::STANDARD.encode(bytes);
        match self {
            Self::GptLive => json!({ "type": "session.input_audio.append", "audio": audio }),
            Self::Scribe => json!({
                "message_type": "input_audio_chunk",
                "audio_base_64": audio, "sample_rate": INPUT_RATE, "commit": false,
            }),
            Self::OpenAi => json!({ "type": "input_audio_buffer.append", "audio": audio }),
            Self::Mistral => json!({ "type": "input_audio.append", "audio": audio }),
        }
    }

    fn end(self) -> Value {
        match self {
            Self::GptLive => json!({ "type": "session.close" }),
            Self::Scribe => json!({
                "message_type": "input_audio_chunk",
                "audio_base_64": "", "sample_rate": INPUT_RATE, "commit": true,
            }),
            Self::OpenAi => json!({ "type": "input_audio_buffer.commit" }),
            Self::Mistral => json!({ "type": "input_audio.end" }),
        }
    }

    /// The transcript once a server event carries the final one, `None` for
    /// any other event.
    fn read(self, event: &Value) -> Result<Option<String>> {
        if self == Self::Scribe
            && let Some(kind) = event["message_type"].as_str()
        {
            if kind == "committed_transcript" {
                return Ok(Some(
                    event["text"]
                        .as_str()
                        .context("missing transcript")?
                        .trim()
                        .to_owned(),
                ));
            }
            if kind.ends_with("error") || event.get("error").is_some() {
                bail!(
                    "{kind}: {}",
                    event["error"].as_str().unwrap_or("stream rejected")
                );
            }
        }
        let text = match (self, event["type"].as_str().unwrap_or_default()) {
            (_, "error") | (Self::OpenAi, "conversation.item.input_audio_transcription.failed") => {
                bail!(
                    "{}",
                    event["error"]["message"]
                        .as_str()
                        .unwrap_or("unknown error")
                )
            }
            (Self::OpenAi, "conversation.item.input_audio_transcription.completed") => {
                &event["transcript"]
            }
            (Self::Mistral, "transcription.done") => &event["text"],
            _ => return Ok(None),
        };
        text.as_str()
            .map(|text| Some(text.trim().to_string()))
            .context("the final event has no transcript")
    }
}

/// A streaming transcription in progress. Dropping it before `finish`
/// returns abandons the session.
pub struct LiveSession {
    label: &'static str,
    result: mpsc::Receiver<Result<String>>,
    /// Its receiver sees the channel close once the session is dropped.
    _alive: async_channel::Sender<()>,
}

impl LiveSession {
    /// Connects in the background and returns the tap to feed 16 kHz audio
    /// into; audio queues until the connection is up. Dropping the tap ends
    /// the input. Every problem, missing settings included, surfaces from
    /// `finish`.
    pub fn start(settings: &AppSettings) -> (Self, AudioTap) {
        let (audio_tx, audio_rx) = async_channel::unbounded::<Vec<f32>>();
        let (alive_tx, alive_rx) = async_channel::bounded::<()>(1);
        let (result_tx, result) = mpsc::channel();
        let label = settings.cloud_provider.label();
        let settings = settings.clone();
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .context("could not start streaming");
            let runtime = match runtime {
                Ok(runtime) => runtime,
                Err(error) => {
                    let _ = result_tx.send(Err(error));
                    return;
                }
            };
            runtime.block_on(async {
                let mut shutdown = JoinSet::new();
                let outcome = tokio::select! {
                    outcome = stream(&settings, audio_rx, &mut shutdown) => outcome,
                    _ = alive_rx.recv() => return,
                };
                let _ = result_tx.send(outcome);
                let _ = tokio::time::timeout(Duration::from_secs(5), shutdown.join_next()).await;
            });
        });
        let tap: AudioTap = Box::new(move |samples| {
            let _ = audio_tx.try_send(samples.to_vec());
        });
        (
            Self {
                label,
                result,
                _alive: alive_tx,
            },
            tap,
        )
    }

    /// Waits for the transcript. The tap must be dropped first, or the
    /// session keeps waiting for audio until it times out.
    pub fn finish(self) -> Result<String> {
        match self.result.recv_timeout(FINISH_TIMEOUT) {
            Ok(outcome) => outcome,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                bail!("{} did not finish the transcript in time", self.label)
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                bail!("the {} stream stopped unexpectedly", self.label)
            }
        }
    }
}

async fn stream(
    settings: &AppSettings,
    audio: async_channel::Receiver<Vec<f32>>,
    shutdown: &mut JoinSet<()>,
) -> Result<String> {
    let Endpoint {
        label,
        base_url,
        api_key,
        model,
    } = Endpoint::of(settings)?;
    let protocol = Protocol::of(settings.cloud_provider, &model)
        .with_context(|| format!("{model} is not a streaming model"))?;
    let mut request = protocol.url(&base_url, &model)?.into_client_request()?;
    request.headers_mut().insert(
        AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {api_key}")).context("the API key is malformed")?,
    );
    let (socket, _) =
        tokio::time::timeout(CONNECT_TIMEOUT, tokio_tungstenite::connect_async(request))
            .await
            .map_err(|_| anyhow!("{label} did not answer"))?
            .map_err(|error| match error {
                // Keeps the provider's reason, which usually says what is wrong.
                // The body arrives with any chunked framing left in, so only its
                // JSON is kept.
                tungstenite::Error::Http(response) => {
                    let body = response
                        .body()
                        .as_deref()
                        .map(String::from_utf8_lossy)
                        .unwrap_or_default();
                    let detail = body
                        .find('{')
                        .zip(body.rfind('}'))
                        .and_then(|(start, end)| body.get(start..=end))
                        .unwrap_or_default()
                        .chars()
                        .take(300)
                        .collect::<String>();
                    anyhow!(
                        "{label} rejected the stream ({}): {detail}",
                        response.status()
                    )
                }
                error => anyhow::Error::new(error).context(format!("could not reach {label}")),
            })?;
    let (mut outgoing, mut incoming) = socket.split();
    let mut send = async |message: Value| {
        outgoing
            .send(Message::text(message.to_string()))
            .await
            .with_context(|| format!("lost the connection to {label}"))
    };
    let rejected = || format!("{label} stopped the stream");

    let setup = protocol.setup(&model, &language_hints(settings), &settings.custom_words);
    if protocol == Protocol::GptLive {
        send(setup.clone()).await?;
    }
    loop {
        let Some(event) = event(incoming.next().await, label)? else {
            continue;
        };
        protocol.read(&event).with_context(rejected)?;
        if match protocol {
            Protocol::GptLive => event["type"] == "session.started",
            Protocol::Scribe => event["message_type"] == "session_started",
            _ => event["type"] == "session.created",
        } {
            break;
        }
    }
    if matches!(protocol, Protocol::OpenAi | Protocol::Mistral) {
        send(setup).await?;
    }

    let mut resampler = Resampler::new(INPUT_RATE, protocol.sample_rate());
    let mut received = Vec::new();
    let mut converted = Vec::new();
    let mut input_open = true;
    let mut transcript = String::new();
    let mut pending_commits = 0usize;
    let mut segment_samples = 0;
    let mut close_at = None;
    let mut live = LiveTranscript::default();
    loop {
        tokio::select! {
            _ = tokio::time::sleep_until(close_at.unwrap_or_else(tokio::time::Instant::now)), if close_at.is_some() => {
                send(protocol.end()).await?;
                if live.covers_end(received.len()) {
                    // The final usage event can lag the transcript by a full round trip.
                    shutdown.spawn(async move {
                        while let Ok(message) = event(incoming.next().await, label) {
                            if message.is_some_and(|event| event["type"] == "session.closed") {
                                break;
                            }
                        }
                    });
                    return Ok(live.text.trim().to_owned());
                }
                close_at = None;
            }
            samples = audio.recv(), if input_open => {
                let finished = samples.is_err();
                let samples = samples.unwrap_or_default();
                let chunk = match &mut resampler {
                    Some(resampler) => {
                        received.extend_from_slice(&samples);
                        let start = converted.len();
                        resampler.advance(&received, &mut converted, finished);
                        &converted[start..]
                    }
                    None => &samples[..],
                };
                for part in chunk.chunks(protocol.sample_rate() as usize / 5) {
                    let mut frame = protocol.append(part);
                    if protocol == Protocol::Scribe {
                        // Commit before Scribe auto-splits at ~36s. Count replies
                        // so stopping with a commit in flight keeps the tail.
                        segment_samples += part.len();
                        if segment_samples >= 25 * INPUT_RATE as usize {
                            frame["commit"] = json!(true);
                            pending_commits += 1;
                            segment_samples = 0;
                        }
                    }
                    send(frame).await?;
                }
                if finished {
                    if protocol == Protocol::GptLive {
                        // GPT-Live has no commit event. Silence advances its
                        // timeline so the last words can arrive before close.
                        send(protocol.append(&vec![0.0; protocol.sample_rate() as usize])).await?;
                        input_open = false;
                        close_at = Some(tokio::time::Instant::now() + live.drain_time(received.len()));
                        continue;
                    }
                    if protocol == Protocol::Scribe {
                        if segment_samples == 0 {
                            if pending_commits == 0 {
                                return Ok(transcript);
                            }
                            input_open = false;
                            continue;
                        }
                        pending_commits += 1;
                    }
                    send(protocol.end()).await?;
                    input_open = false;
                }
            }
            message = incoming.next() => {
                let Some(event) = event(message, label)? else { continue };
                if let Some(text) = protocol.read(&event).with_context(rejected)? {
                    if protocol != Protocol::Scribe {
                        return Ok(text);
                    }
                    if !transcript.is_empty() && !text.is_empty() {
                        transcript.push(' ');
                    }
                    transcript.push_str(&text);
                    pending_commits = pending_commits.saturating_sub(1);
                    if !input_open && pending_commits == 0 {
                        return Ok(transcript);
                    }
                }
                if protocol == Protocol::GptLive {
                    live.observe(&event)?;
                    if close_at.is_some() && event["type"] == "session.input_transcript.delta" && live.covers_end(received.len()) {
                        close_at = Some(tokio::time::Instant::now() + live.drain_time(received.len()));
                    }
                    if event["type"] == "session.closed" {
                        if input_open || close_at.is_some() || event["reason"] != "close_requested" {
                            bail!("{label} ended the session: {}", event["reason"]);
                        }
                        anyhow::ensure!(!live.text.trim().is_empty(), "{label} returned no input transcript");
                        return Ok(live.text.trim().to_owned());
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct LiveTranscript {
    text: String,
    end_ms: u64,
}

impl LiveTranscript {
    fn observe(&mut self, event: &Value) -> Result<()> {
        if event["type"] == "session.input_transcript.delta" {
            self.text.push_str(
                event["delta"]
                    .as_str()
                    .context("missing input transcript delta")?,
            );
            self.end_ms = event["end_ms"].as_u64().unwrap_or_default();
        }
        Ok(())
    }

    // Timestamps are approximate. Only take the fast path once the input
    // transcript extends into the silence appended after the recording.
    fn covers_end(&self, samples: usize) -> bool {
        self.end_ms >= samples as u64 * 1000 / u64::from(INPUT_RATE) + 200
            && !self.text.trim().is_empty()
    }

    fn drain_time(&self, samples: usize) -> Duration {
        if !self.covers_end(samples) {
            Duration::from_millis(1250)
        } else if self
            .text
            .trim_end()
            .ends_with(['.', '?', '!', '。', '？', '！'])
        {
            Duration::ZERO
        } else {
            // Punctuation can arrive separately from the last word.
            Duration::from_millis(200)
        }
    }
}

/// Parses a text frame, skipping control frames. A closed stream is an
/// error, since every caller is still waiting on something.
fn event(
    message: Option<Result<Message, tungstenite::Error>>,
    label: &str,
) -> Result<Option<Value>> {
    let message = message
        .with_context(|| format!("{label} closed the stream"))?
        .with_context(|| format!("lost the connection to {label}"))?;
    match message {
        Message::Text(text) => serde_json::from_str(&text)
            .map(Some)
            .with_context(|| format!("{label} sent an unexpected message")),
        Message::Close(frame) => {
            let reason = frame
                .map(|frame| format!(": {}", frame.reason))
                .unwrap_or_default();
            bail!("{label} closed the stream{reason}")
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_uses_only_input_and_waits_for_the_tail() {
        let protocol = Protocol::of(CloudProvider::OpenAi, "gpt-live-1").unwrap();
        assert_eq!(
            protocol
                .url("https://api.openai.com/v1", "gpt-live-1")
                .unwrap(),
            "wss://api.openai.com/v1/live/sessions"
        );
        let mut live = LiveTranscript::default();
        live.observe(&json!({"type":"session.input_transcript.delta","delta":"Go", "end_ms":900}))
            .unwrap();
        live.observe(
            &json!({"type":"session.output_transcript.delta","delta":"Sure.", "end_ms":1600}),
        )
        .unwrap();
        assert!(!live.covers_end(16000));
        live.observe(
            &json!({"type":"session.input_transcript.delta","delta":" go", "end_ms":1400}),
        )
        .unwrap();
        assert!(live.covers_end(16000));
        assert!(!live.drain_time(16000).is_zero());
        live.observe(&json!({"type":"session.input_transcript.delta","delta":".", "end_ms":1600}))
            .unwrap();
        assert_eq!(live.text, "Go go.");
        assert!(live.drain_time(16000).is_zero());
    }

    #[test]
    fn openrouter_scribe_streams_pcm_and_reads_commits() {
        let model = "elevenlabs/scribe-v3-live";
        let protocol = Protocol::of(CloudProvider::OpenRouter, model).unwrap();
        assert_eq!(
            protocol.url("https://openrouter.ai/api/v1", model).unwrap(),
            "wss://openrouter.ai/api/alpha/realtime?model=elevenlabs%2Fscribe-v3-live"
        );
        assert_eq!(protocol.append(&[0.0])["audio_base_64"], "AAA=");
        assert_eq!(protocol.end()["commit"], true);
        assert_eq!(
            protocol
                .read(&json!({"message_type":"partial_transcript","text":"Hi"}))
                .unwrap(),
            None
        );
        assert_eq!(
            protocol
                .read(&json!({"message_type":"committed_transcript","text":"Hi!"}))
                .unwrap()
                .as_deref(),
            Some("Hi!")
        );
        assert!(
            protocol
                .read(&json!({"message_type":"auth_error","error":"bad key"}))
                .is_err()
        );
        assert_eq!(
            Protocol::of(CloudProvider::OpenRouter, "elevenlabs/scribe-v2"),
            None
        );
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn only_realtime_models_stream() {
        assert_eq!(
            Protocol::of(CloudProvider::OpenAi, "gpt-live-transcribe"),
            Some(Protocol::OpenAi)
        );
        assert_eq!(Protocol::of(CloudProvider::OpenAi, "gpt-transcribe"), None);
        assert_eq!(
            Protocol::of(CloudProvider::Mistral, "voxtral-mini-transcribe-realtime-3"),
            Some(Protocol::Mistral)
        );
        assert_eq!(
            Protocol::of(CloudProvider::Mistral, "voxtral-mini-transcribe-3"),
            None
        );
        assert_eq!(
            Protocol::of(CloudProvider::Custom, "gpt-live-transcribe"),
            None
        );
    }

    #[test]
    fn openai_live_session_gets_every_language_and_safe_keywords() {
        let setup = Protocol::OpenAi.setup(
            "gpt-live-transcribe",
            &strings(&["ru", "en"]),
            &strings(&["Bisquit", "bad<term"]),
        );
        let input = &setup["session"]["audio"]["input"];
        assert_eq!(input["format"]["rate"], 24_000);
        assert!(input["turn_detection"].is_null());
        assert_eq!(input["transcription"]["languages"], json!(["ru", "en"]));
        assert_eq!(input["transcription"]["keywords"], json!(["Bisquit"]));
    }

    #[test]
    fn mistral_gets_a_language_only_when_it_is_certain() {
        let words = strings(&["GigaAM"]);
        let two = Protocol::Mistral.setup("m", &strings(&["ru", "en"]), &words);
        assert!(two["session"]["language"].is_null());
        assert_eq!(two["session"]["context_bias"], json!(["GigaAM"]));
        let one = Protocol::Mistral.setup("m", &strings(&["ru"]), &words);
        assert_eq!(one["session"]["language"], "ru");
    }

    #[test]
    fn final_events_carry_the_transcript_and_errors_fail() {
        let done = json!({ "type": "transcription.done", "text": " Привет " });
        assert_eq!(
            Protocol::Mistral.read(&done).unwrap().as_deref(),
            Some("Привет")
        );
        let delta = json!({ "type": "transcription.text.delta", "text": "При" });
        assert_eq!(Protocol::Mistral.read(&delta).unwrap(), None);
        let completed = json!({
            "type": "conversation.item.input_audio_transcription.completed",
            "transcript": "Hello",
        });
        assert_eq!(
            Protocol::OpenAi.read(&completed).unwrap().as_deref(),
            Some("Hello")
        );
        let error = json!({ "type": "error", "error": { "message": "bad key" } });
        assert!(
            Protocol::OpenAi
                .read(&error)
                .unwrap_err()
                .to_string()
                .contains("bad key")
        );
    }
}
