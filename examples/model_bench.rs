//! cargo run --locked --release --example model_bench -- MODEL MANIFEST [REPEATS]
//! Each manifest line is a 16 kHz mono PCM16 WAV path. Keep JSONL output private.

use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::json;
use transcribe_cpp::{
    Backend, KvType, Model, ModelOptions, RunExtension, RunOptions, SessionOptions, Task,
    TimestampKind, WhisperRunOptions,
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Timestamps {
    Auto,
    None,
    Segment,
}

#[derive(Parser)]
struct Arguments {
    model: PathBuf,
    manifest: PathBuf,
    #[arg(default_value_t = 1)]
    repeats: usize,
    #[arg(long)]
    language: Option<String>,
    /// Whisper only; defaults to en,ru. An empty value allows all languages.
    #[arg(long)]
    allowed_languages: Option<String>,
    /// Whisper initial prompt, or the common context prompt for other families.
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long)]
    translate: bool,
    #[arg(long, value_enum, default_value = "auto")]
    timestamps: Timestamps,
    /// Whisper fallback sampling seed. Other families keep their defaults.
    #[arg(long, default_value_t = 42)]
    seed: u32,
    #[arg(long, default_value_t = 0)]
    threads: i32,
    #[arg(long)]
    cpu: bool,
    #[arg(long)]
    kv_f32: bool,
    /// Reuse one session across all clips/repeats. Normally drop it per clip.
    #[arg(long)]
    reuse_session: bool,
}

#[cfg(target_os = "macos")]
fn memory_usage() -> Option<serde_json::Value> {
    // Darwin rusage_info_v0, as in whisper_bench. These are current snapshots,
    // not a continuously sampled peak. RSS includes reclaimable file mappings.
    #[repr(C)]
    #[derive(Default)]
    struct Usage {
        uuid: [u8; 16],
        user_time: u64,
        system_time: u64,
        idle_wakeups: u64,
        interrupt_wakeups: u64,
        pageins: u64,
        wired_size: u64,
        resident_size: u64,
        physical_footprint: u64,
        process_start: u64,
        process_exit: u64,
    }
    #[link(name = "proc")]
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut Usage) -> i32;
    }
    let mut usage = Usage::default();
    // SAFETY: flavor 0 writes exactly rusage_info_v0 into the supplied buffer.
    let status = unsafe { proc_pid_rusage(std::process::id() as i32, 0, &mut usage) };
    (status == 0).then(|| {
        json!({
            "rss_bytes": usage.resident_size,
            "physical_footprint_bytes": usage.physical_footprint,
        })
    })
}

#[cfg(not(target_os = "macos"))]
fn memory_usage() -> Option<serde_json::Value> {
    None
}

fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1
            && spec.sample_rate == 16_000
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected 16 kHz mono PCM16 WAV: {}",
        path.display()
    );
    reader
        .samples::<i16>()
        .map(|sample| Ok(sample? as f32 / i16::MAX as f32))
        .collect()
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    ensure!(arguments.repeats > 0, "repeats must be positive");
    ensure!(arguments.threads >= 0, "threads must be nonnegative");
    let manifest = fs::read_to_string(&arguments.manifest)?;
    let paths: Vec<_> = manifest.lines().filter(|line| !line.is_empty()).collect();
    ensure!(!paths.is_empty(), "WAV manifest is empty");

    transcribe_cpp::init_backends_default()?;
    let start = Instant::now();
    let model = Model::load_with(
        &arguments.model,
        &ModelOptions {
            backend: if arguments.cpu {
                Backend::Cpu
            } else {
                Backend::Auto
            },
            ..ModelOptions::default()
        },
    )?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    let whisper = model.arch() == "whisper";
    ensure!(
        whisper || arguments.allowed_languages.is_none(),
        "--allowed-languages is supported only by Whisper; use --language for a hint"
    );
    let allowed_languages = whisper.then(|| {
        arguments
            .allowed_languages
            .as_deref()
            .unwrap_or("en,ru")
            .split(',')
            .map(str::trim)
            .filter(|code| !code.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>()
    });
    println!(
        "{}",
        json!({
            "event": "load", "schema_version": 1, "model": arguments.model,
            "arch": model.arch(), "backend": model.backend(), "load_ms": load_ms,
            "engine_version": transcribe_cpp::version(),
            "engine_commit": transcribe_cpp::version_commit(), "memory": memory_usage(),
            "recordings": paths.len(), "repeats": arguments.repeats,
            "options": {
                "language": arguments.language, "allowed_languages": allowed_languages,
                "prompt": arguments.prompt, "translate": arguments.translate,
                "timestamps": format!("{:?}", arguments.timestamps),
                "seed": whisper.then_some(arguments.seed), "threads": arguments.threads,
                "cpu": arguments.cpu, "kv_f32": arguments.kv_f32,
                "reuse_session": arguments.reuse_session,
            }
        })
    );

    let options = RunOptions {
        language: arguments.language,
        task: if arguments.translate {
            Task::Translate
        } else {
            Task::Transcribe
        },
        target_language: arguments.translate.then(|| "en".into()),
        timestamps: match arguments.timestamps {
            Timestamps::Auto => TimestampKind::Auto,
            Timestamps::None => TimestampKind::None,
            Timestamps::Segment => TimestampKind::Segment,
        },
        family: whisper.then(|| {
            RunExtension::Whisper(WhisperRunOptions {
                allowed_languages,
                initial_prompt: arguments.prompt.clone(),
                seed: Some(arguments.seed),
                ..WhisperRunOptions::default()
            })
        }),
        prompt: if whisper { None } else { arguments.prompt },
        ..RunOptions::default()
    };
    let session_options = SessionOptions {
        n_threads: arguments.threads,
        kv_type: if arguments.kv_f32 {
            KvType::F32
        } else {
            KvType::Auto
        },
        ..SessionOptions::default()
    };
    let mut reused_session = arguments
        .reuse_session
        .then(|| model.session_with(&session_options))
        .transpose()?;
    for repetition in 0..arguments.repeats {
        for (index, path) in paths.iter().enumerate() {
            let pcm = read_wav(Path::new(path)).with_context(|| format!("read {path}"))?;
            // Wall time includes session creation, result copying and release,
            // as in the app. WAV I/O and JSON serialization are outside it.
            let start = Instant::now();
            let result = if let Some(session) = reused_session.as_mut() {
                session.run(&pcm, &options)
            } else {
                let mut session = model.session_with(&session_options)?;
                session.run(&pcm, &options)
            };
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            match result {
                Ok(result) => println!(
                    "{}",
                    json!({
                        "event": "run", "file": path, "repetition": repetition, "index": index,
                        "audio_ms": pcm.len() as f64 / 16.0, "elapsed_ms": elapsed_ms,
                        "load_ms": result.timings.load_ms, "mel_ms": result.timings.mel_ms,
                        "encode_ms": result.timings.encode_ms, "decode_ms": result.timings.decode_ms,
                        "language": result.language, "timestamp_kind": format!("{:?}", result.timestamp_kind),
                        "memory_after_session": memory_usage(), "text": result.text, "raw_text": result.raw_text,
                        "segments": result.segments.iter().map(|s| json!({
                            "start_ms": s.t0_ms, "end_ms": s.t1_ms, "text": s.text,
                            "first_word": s.first_word, "n_words": s.n_words,
                            "first_token": s.first_token, "n_tokens": s.n_tokens,
                            "speaker_id": s.speaker_id,
                        })).collect::<Vec<_>>()
                    })
                ),
                Err(error) => {
                    println!(
                        "{}",
                        json!({
                            "event": "error", "file": path, "repetition": repetition,
                            "elapsed_ms": elapsed_ms, "error": error.to_string(),
                        })
                    );
                    return Err(error.into());
                }
            }
        }
    }
    drop(reused_session);
    drop(model);
    println!("{}", json!({"event": "unload", "memory": memory_usage()}));
    Ok(())
}
