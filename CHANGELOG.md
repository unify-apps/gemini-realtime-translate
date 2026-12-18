# Changelog

## v1.0.3 — Reconnects

- A reconnect no longer replays the session's transcript as text turns, which the translate models
  reject with 1007, ending the session; the session keeps no chat history.
- Audio queued or in flight when the connection drops is sent on the next connection, and closing
  the session sends the audio still buffered short of a chunk.
- `GeminiTranslationSession.input_language` is the language the model detected in the input.

## v1.0.2 — Gemini 4 Live Translate

- `model` accepts `gemini-4-live-translate` as well as `gemini-3.5-live-translate-preview`, which
  stays the default; any other name still falls back to the default.
- `voice` sets a prebuilt voice for the translated speech, and `instructions` a system instruction
  that guides the translation. Each is sent only when set.
- On Vertex AI, `location` defaults to `global`, the only location serving the translate models.

## v1.0.1 — livekit-agents 1.9.0

- `GeminiTranslationModel.session()` accepts `turn_detection_disabled`, which the agent framework
  passes to every realtime model since livekit-agents 1.8.
- Dependencies: `livekit-agents>=1.9.0,<1.10`, `livekit-plugins-google>=1.9.0,<1.10`,
  `google-genai>=3.2.0`. Install it with `unify-apps/livekit-google-plugin` v1.0.8 or later: the
  session reads that fork's `_generation_completed` stale-turn flag.
- The repository moved to `unify-apps/gemini-realtime-translate`.

## v1.0.0

Initial release.
