use crate::models::ModelRegistry;
use crate::settings::{AppSettings, TranscriptionMode};
use anyhow::{Context, Result, anyhow};
use parking_lot::{Mutex, RwLock, RwLockReadGuard};
use std::sync::Arc;
use transcribe_cpp::{Model, RunExtension, RunOptions, Task, WhisperRunOptions};

pub(crate) const LANGUAGE_DETECTOR: &str =
    "handy-computer/whisper-tiny-gguf/whisper-tiny-Q8_0.gguf";
const LANGUAGE_DETECT_SAMPLES: usize = 5 * 16_000;

struct LoadedEngine {
    model_id: String,
    model: Model,
}

pub struct Transcriber {
    registry: Arc<ModelRegistry>,
    inference: Mutex<()>,
    shutting_down: RwLock<bool>,
    loaded: Mutex<Option<LoadedEngine>>,
    /// Whisper Tiny stays loaded beside the transcription model, so detecting
    /// the language does not evict the model the recording is then routed to.
    detector: Mutex<Option<Model>>,
    last_routed_language: Mutex<Option<String>>,
    last_single_language: Mutex<Option<String>>,
}

impl Transcriber {
    pub fn new(registry: Arc<ModelRegistry>) -> Self {
        transcribe_cpp::init_logging();
        if let Err(error) = transcribe_cpp::init_backends_default() {
            log::warn!("transcribe-cpp backend initialization failed: {error}");
        }
        Self {
            registry,
            inference: Mutex::new(()),
            shutting_down: RwLock::new(false),
            loaded: Mutex::new(None),
            detector: Mutex::new(None),
            last_routed_language: Mutex::new(None),
            last_single_language: Mutex::new(None),
        }
    }

    /// Loads what the next transcription needs: the language detector when
    /// it will run, and the model it most likely routes to.
    pub fn preload_for(&self, settings: &AppSettings) -> Result<()> {
        let _inference = self.inference.lock();
        let _operation = self.begin_operation()?;
        let model_id = match settings.transcription_mode {
            TranscriptionMode::Routed => {
                let first = settings.routes.first().context("routing has no routes")?;
                if settings.routes.len() > 1 {
                    self.detector()?;
                }
                let last = self.last_routed_language.lock().clone();
                settings
                    .routes
                    .iter()
                    .find(|route| Some(&route.language) == last.as_ref())
                    .unwrap_or(first)
                    .model
                    .clone()
            }
            TranscriptionMode::Single => {
                let uses_external_detector = settings.allowed_languages.len() > 1
                    && !uses_native_language_constraint(
                        settings.transcription_mode,
                        &settings.allowed_languages,
                        self.registry.model_architecture(&settings.selected_model),
                    );
                if uses_external_detector {
                    self.detector()?;
                }
                settings.selected_model.clone()
            }
        };
        let fresh = self.loaded_model_id().as_deref() != Some(model_id.as_str());
        let model = self.ensure_loaded(&model_id)?;
        if fresh {
            warm_up(&model);
        }
        Ok(())
    }

    pub fn transcribe(&self, audio: &[f32], settings: &AppSettings) -> Result<String> {
        let _inference = self.inference.lock();
        let _operation = self.begin_operation()?;
        let single_uses_native_constraint = uses_native_language_constraint(
            settings.transcription_mode,
            &settings.allowed_languages,
            self.registry.model_architecture(&settings.selected_model),
        );
        let (model_id, source_language) = match settings.transcription_mode {
            TranscriptionMode::Single => (
                settings.selected_model.clone(),
                if single_uses_native_constraint {
                    None
                } else {
                    self.single_language(audio, &settings.allowed_languages)
                },
            ),
            TranscriptionMode::Routed => self.route(audio, settings)?,
        };
        let model = self.ensure_loaded(&model_id)?;
        let caps = model.capabilities()?;
        let translate = settings.translate_to_english
            && caps.supports_translate
            && source_language.as_deref() != Some("en");
        let mut options = RunOptions {
            task: if translate {
                Task::Translate
            } else {
                Task::Transcribe
            },
            language: source_language,
            target_language: translate.then(|| "en".to_string()),
            ..RunOptions::default()
        };
        if model.arch() == "whisper"
            && (single_uses_native_constraint || !settings.custom_words.is_empty())
        {
            options.family = Some(RunExtension::Whisper(WhisperRunOptions {
                initial_prompt: (!settings.custom_words.is_empty())
                    .then(|| settings.custom_words.join(", ")),
                allowed_languages: single_uses_native_constraint
                    .then(|| settings.allowed_languages.clone()),
                ..WhisperRunOptions::default()
            }));
        }
        // A Session owns the KV cache, encoder output, and scheduler work
        // buffers. Keep the expensive model loaded, but release those buffers
        // as soon as this transcription finishes.
        let transcript = {
            let mut session = model.session()?;
            session.run(audio, &options)
        }
        .map_err(|error| anyhow!("transcription failed: {error}"))?;
        Ok(transcript.text.trim().to_string())
    }

    /// Waits for model users to finish, then frees Metal resources before native
    /// process-exit destructors run. Workers may still hold an Arc to this object.
    pub fn shutdown(&self) {
        let mut shutting_down = self.shutting_down.write();
        *shutting_down = true;
        self.unload();
    }

    // Keep this guard until all local Model clones and Sessions have been dropped.
    fn begin_operation(&self) -> Result<RwLockReadGuard<'_, bool>> {
        let shutting_down = self.shutting_down.read();
        anyhow::ensure!(!*shutting_down, "transcriber is shutting down");
        Ok(shutting_down)
    }

    pub fn unload(&self) {
        *self.loaded.lock() = None;
        *self.detector.lock() = None;
    }

    pub fn loaded_model_id(&self) -> Option<String> {
        self.loaded
            .lock()
            .as_ref()
            .map(|loaded| loaded.model_id.clone())
    }

    fn route(&self, audio: &[f32], settings: &AppSettings) -> Result<(String, Option<String>)> {
        let first = settings.routes.first().context("routing has no routes")?;
        if settings.routes.len() == 1 {
            return Ok((first.model.clone(), Some(first.language.clone())));
        }

        let languages = settings
            .routes
            .iter()
            .map(|route| route.language.clone())
            .collect::<Vec<_>>();
        let detected = self.detect_language(audio, &languages)?;
        let language = choose_allowed_language(
            detected.as_deref(),
            self.last_routed_language.lock().as_deref(),
            &languages,
        )
        .context("routing has no languages")?;
        *self.last_routed_language.lock() = Some(language.clone());
        let route = settings
            .routes
            .iter()
            .find(|route| route.language == language)
            .unwrap_or(first);
        Ok((route.model.clone(), Some(route.language.clone())))
    }

    fn single_language(&self, audio: &[f32], allowed: &[String]) -> Option<String> {
        if allowed.is_empty() {
            return None;
        }
        if allowed.len() == 1 {
            return allowed.first().cloned();
        }
        let detected = self.detect_language(audio, allowed).ok().flatten();
        let language = choose_allowed_language(
            detected.as_deref(),
            self.last_single_language.lock().as_deref(),
            allowed,
        )?;
        *self.last_single_language.lock() = Some(language.clone());
        Some(language)
    }

    /// Detection is restricted to `allowed`, so a near miss such as Ukrainian
    /// for Russian resolves to the closest allowed language instead of being
    /// discarded.
    fn detect_language(&self, audio: &[f32], allowed: &[String]) -> Result<Option<String>> {
        let model = self.detector()?;
        let count = audio.len().min(LANGUAGE_DETECT_SAMPLES);
        let options = RunOptions {
            family: Some(RunExtension::Whisper(WhisperRunOptions {
                allowed_languages: Some(allowed.to_vec()),
                ..WhisperRunOptions::default()
            })),
            ..RunOptions::default()
        };
        let detected = {
            let mut session = model.session()?;
            session.run(&audio[..count], &options)
        }
        .ok()
        .and_then(|transcript| transcript.language);
        Ok(detected)
    }

    fn detector(&self) -> Result<Model> {
        let mut detector = self.detector.lock();
        if let Some(model) = detector.as_ref() {
            return Ok(model.clone());
        }
        let model = load_model(&self.registry, LANGUAGE_DETECTOR)?;
        *detector = Some(model.clone());
        Ok(model)
    }

    fn ensure_loaded(&self, model_id: &str) -> Result<Model> {
        let mut loaded = self.loaded.lock();
        if let Some(engine) = loaded.as_ref().filter(|engine| engine.model_id == model_id) {
            return Ok(engine.model.clone());
        }
        loaded.take();
        let model = load_model(&self.registry, model_id)?;
        *loaded = Some(LoadedEngine {
            model_id: model_id.to_string(),
            model: model.clone(),
        });
        Ok(model)
    }
}

fn load_model(registry: &ModelRegistry, model_id: &str) -> Result<Model> {
    let path = registry.resolve_path(model_id)?;
    let model = Model::load(&path).with_context(|| format!("load {}", path.display()))?;
    log::info!(
        "loaded {} with {} on {:?}",
        model_id,
        model.backend(),
        model.device().ok().map(|device| device.description)
    );
    Ok(model)
}

/// Preload runs while the user is still recording. One silent run after a fresh load
/// moves Metal pipeline setup and the first GPU use of the weights off the first
/// dictation.
fn warm_up(model: &Model) {
    let silence = vec![0.0; 16_000];
    let result = model
        .session()
        .and_then(|mut session| session.run(&silence, &RunOptions::default()));
    if let Err(error) = result {
        log::warn!("model warm-up failed: {error}");
    }
}

fn choose_allowed_language(
    detected: Option<&str>,
    previous: Option<&str>,
    allowed: &[String],
) -> Option<String> {
    detected
        .filter(|detected| allowed.iter().any(|language| language == detected))
        .or_else(|| previous.filter(|previous| allowed.iter().any(|language| language == previous)))
        .map(str::to_string)
        .or_else(|| allowed.first().cloned())
}

fn uses_native_language_constraint(
    mode: TranscriptionMode,
    allowed: &[String],
    architecture: Option<&str>,
) -> bool {
    mode == TranscriptionMode::Single && allowed.len() > 1 && architecture == Some("whisper")
}

#[cfg(test)]
mod tests {
    use super::{Transcriber, choose_allowed_language, uses_native_language_constraint};
    use crate::models::ModelRegistry;
    use crate::settings::{AppSettings, TranscriptionMode};
    use std::sync::Arc;

    #[test]
    fn shutdown_rejects_new_model_work() {
        let transcriber = Transcriber::new(Arc::new(ModelRegistry::new().unwrap()));
        transcriber.shutdown();
        transcriber.shutdown();

        let settings = AppSettings::default();
        for result in [
            transcriber.preload_for(&settings),
            transcriber.transcribe(&[], &settings).map(|_| ()),
        ] {
            assert_eq!(
                result.unwrap_err().to_string(),
                "transcriber is shutting down"
            );
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    #[ignore = "requires Metal and the installed default Whisper model"]
    fn metal_shutdown_exits_cleanly_with_live_workers() {
        const CHILD: &str = "PYZHSCRIBER_TEST_METAL_SHUTDOWN";
        if let Ok(mode) = std::env::var(CHILD) {
            let transcriber = Arc::new(Transcriber::new(Arc::new(ModelRegistry::new().unwrap())));
            let settings = AppSettings {
                transcription_mode: TranscriptionMode::Single,
                ..AppSettings::default()
            };
            transcriber.preload_for(&settings).unwrap();
            assert!(
                transcriber
                    .ensure_loaded(&settings.selected_model)
                    .unwrap()
                    .backend()
                    .starts_with("MTL"),
                "this test must exercise the Metal backend"
            );
            if mode == "active" {
                let worker = transcriber.clone();
                let (ready, started) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let _operation = worker.begin_operation().unwrap();
                    let _model = worker.ensure_loaded(&settings.selected_model).unwrap();
                    ready.send(()).unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(100));
                });
                started.recv().unwrap();
            }
            transcriber.shutdown();
            assert!(transcriber.loaded_model_id().is_none());
            // NSApplication exits without dropping Rust owners held by workers.
            // Run native exit handlers in a child so a Metal abort fails the test.
            std::mem::forget(transcriber);
            std::process::exit(0);
        }

        for mode in ["idle", "active"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "transcription::tests::metal_shutdown_exits_cleanly_with_live_workers",
                    "--ignored",
                    "--nocapture",
                ])
                .env(CHILD, mode)
                .status()
                .unwrap();
            assert!(status.success(), "Metal shutdown ({mode}) failed: {status}");
        }
    }

    #[test]
    fn routing_prefers_an_allowed_detection() {
        let allowed = vec!["ru".to_string(), "en".to_string(), "fr".to_string()];
        assert_eq!(
            choose_allowed_language(Some("fr"), Some("en"), &allowed).as_deref(),
            Some("fr")
        );
    }

    #[test]
    fn routing_keeps_the_previous_language_for_an_unknown_detection() {
        let allowed = vec!["ru".to_string(), "en".to_string()];
        assert_eq!(
            choose_allowed_language(Some("de"), Some("en"), &allowed).as_deref(),
            Some("en")
        );
    }

    #[test]
    fn single_whisper_uses_its_own_language_detection() {
        let allowed = vec!["ru".to_string(), "en".to_string()];
        assert!(uses_native_language_constraint(
            TranscriptionMode::Single,
            &allowed,
            Some("whisper")
        ));
        assert!(!uses_native_language_constraint(
            TranscriptionMode::Single,
            &allowed,
            Some("parakeet")
        ));
    }
}
