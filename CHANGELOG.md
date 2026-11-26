# Changelog

## v1.0.1 — livekit-agents 1.9.0

- `GeminiTranslationModel.session()` accepts `turn_detection_disabled`, which the agent framework
  passes to every realtime model since livekit-agents 1.8.
- Dependencies: `livekit-agents>=1.9.0,<1.10`, `livekit-plugins-google>=1.9.0,<1.10`,
  `google-genai>=3.2.0`. Install it with `unify-apps/livekit-google-plugin` v1.0.8 or later: the
  session reads that fork's `_generation_completed` stale-turn flag.
- The repository moved to `unify-apps/gemini-realtime-translate`.

## v1.0.0

Initial release.
