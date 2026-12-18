"""
Standalone translation support for Google's ``gemini-3.5-live-translate-preview`` model.

This module subclasses ``livekit-plugins-google``'s realtime ``RealtimeModel`` /
``RealtimeSession`` to add speech-to-speech translation support without modifying
the original plugin.

Unlike the OpenAI translate endpoint (which speaks a bespoke event protocol),
Gemini Live Translate reuses the *same* Gemini Live ``server_content`` wire format
as the regular realtime model — translated audio arrives as
``model_turn.parts[].inline_data``, the source transcript as
``input_transcription`` and the translated transcript as ``output_transcription``.
The base ``RealtimeSession`` already decodes all of those, so the only behaviour we
override is the connect config: we point the session at the translate model and
inject a ``translation_config`` (target language + echo behaviour), while dropping
the prompt / voice / tool fields the translate endpoint does not accept.

Usage:
    from livekit.plugins.gemini_translate import GeminiTranslationModel

    model = GeminiTranslationModel(
        api_key="your-api-key",
        target_language="pl",
        echo_target_language=True,
    )
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from google.genai import types
from google.genai.live import AsyncSession
from livekit import rtc
from livekit.agents import llm
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given

from livekit.plugins.google.realtime.realtime_api import (
    INPUT_AUDIO_SAMPLE_RATE,
    RealtimeModel,
    RealtimeSession,
)

logger = logging.getLogger(__name__)

# Dedicated Gemini Live speech-to-speech translation models.
# https://ai.google.dev/gemini-api/docs/live-api/live-translate
TRANSLATION_MODEL = "gemini-3.5-live-translate-preview"
TRANSLATION_MODELS = (TRANSLATION_MODEL, "gemini-4-live-translate")

DEFAULT_VERTEX_LOCATION = "global"

# When the incoming speech is already in the target language, echo it verbatim
# (True) instead of staying silent (False). Mirrors the docs default.
DEFAULT_ECHO_TARGET_LANGUAGE = True

# Seconds of silence in the transcript stream after which the current utterance is
# finalized as its own conversation item. The translate model streams continuously
# and does not send a `turn_complete` per utterance, so — like the OpenAI/Azure
# translate plugins — we cut segments on silence instead of on turn boundaries.
DEFAULT_SEGMENT_FLUSH_DELAY = 0.6
_CLOSE_DRAIN_TIMEOUT = 1.0

# Sentence-ending characters used to split continuous translated speech into one
# conversation item per sentence (Latin, Devanagari danda, CJK, Arabic, ellipsis).
# Silence-flushing alone can't split speech that never pauses; the translated
# transcript's own punctuation is the reliable per-sentence boundary.
_SENTENCE_END_CHARS = "।॥.?!…؟。！？"


def _coerce_start_sensitivity(
    value: "types.StartSensitivity | str",
) -> types.StartSensitivity:
    """Accept a ``StartSensitivity`` enum, ``"HIGH"``/``"LOW"``, or the full enum name."""
    if isinstance(value, types.StartSensitivity):
        return value
    key = str(value).strip().upper()
    if not key.startswith("START_SENSITIVITY_"):
        key = f"START_SENSITIVITY_{key}"
    return types.StartSensitivity[key]


def _coerce_end_sensitivity(
    value: "types.EndSensitivity | str",
) -> types.EndSensitivity:
    """Accept an ``EndSensitivity`` enum, ``"HIGH"``/``"LOW"``, or the full enum name."""
    if isinstance(value, types.EndSensitivity):
        return value
    key = str(value).strip().upper()
    if not key.startswith("END_SENSITIVITY_"):
        key = f"END_SENSITIVITY_{key}"
    return types.EndSensitivity[key]


class GeminiTranslationModel(RealtimeModel):
    """
    RealtimeModel subclass for ``gemini-3.5-live-translate-preview``.

    Connects to the Gemini Live API with a ``translation_config`` so the model
    performs cascaded ASR -> translate -> TTS, emitting translated audio plus the
    source and translated transcripts. Behaves like the OpenAI / Azure translate
    providers and plugs into the same ``RealtimeTranslator`` pipeline.

    Args:
        target_language (str): BCP-47 language code for the spoken output, e.g.
            "hi", "es", "pl", "fr".
        echo_target_language (bool): If True, speech already in the target language
            is echoed back verbatim; if False the model stays silent for it.
        model (str): Translate model name, one of ``TRANSLATION_MODELS``. Defaults to
            ``gemini-3.5-live-translate-preview``; any other name falls back to it.
        voice (str): Prebuilt voice for the translated speech. Omitted, the model
            replicates each speaker's own voice.
        instructions (str): System instruction that guides the translation (terms,
            register). Omitted, none is sent.
        api_key (str): Google Gemini API key (or set ``GOOGLE_API_KEY``). Not
            required when ``vertexai=True``.
        input_audio_transcription: Config for the source-language transcript.
            Defaults to an enabled ``AudioTranscriptionConfig()``.
        output_audio_transcription: Config for the translated transcript.
            Defaults to an enabled ``AudioTranscriptionConfig()``.
        realtime_input_config: Full ``types.RealtimeInputConfig`` passthrough. When
            given it takes precedence over the ``vad_*`` convenience args below.
        vad_silence_duration_ms (int): End-of-speech silence, in ms, before the model
            commits the turn and starts producing translated audio. **The single
            biggest latency lever** — lower is snappier (e.g. 100-300) at the risk of
            clipping speakers who pause mid-thought. ``None`` keeps the server default.
        vad_prefix_padding_ms (int): Audio kept before detected speech start, in ms.
        vad_start_sensitivity / vad_end_sensitivity: How eagerly the server VAD
            fires at speech start / end. Accepts the ``types.StartSensitivity`` /
            ``types.EndSensitivity`` enums or the strings ``"HIGH"`` / ``"LOW"``.
            ``"HIGH"`` end-sensitivity detects end-of-speech faster (lower latency).
        context_window_compression: Optional ``ContextWindowCompressionConfig``
            passthrough.
        vertexai / project / location / credentials: VertexAI wiring, forwarded to
            the base Google realtime model. ``location`` defaults to ``global``, the
            only Vertex location serving the translate models.
        conn_options / http_options / api_version: forwarded to the base model.

    Example:
        from livekit.plugins.gemini_translate import GeminiTranslationModel

        model = GeminiTranslationModel(
            api_key="...",
            target_language="hi",
            echo_target_language=True,
        )
    """

    def __init__(
        self,
        *,
        target_language: str,
        echo_target_language: bool = DEFAULT_ECHO_TARGET_LANGUAGE,
        segment_flush_delay: float | None = None,
        split_on_sentence: bool = True,
        realtime_input_config: NotGivenOr[types.RealtimeInputConfig] = NOT_GIVEN,
        vad_silence_duration_ms: int | None = None,
        vad_prefix_padding_ms: int | None = None,
        vad_start_sensitivity: "types.StartSensitivity | str | None" = None,
        vad_end_sensitivity: "types.EndSensitivity | str | None" = None,
        context_window_compression: NotGivenOr[
            types.ContextWindowCompressionConfig
        ] = NOT_GIVEN,
        model: NotGivenOr[str] = NOT_GIVEN,
        voice: str | None = None,
        instructions: str | None = None,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        input_audio_transcription: NotGivenOr[types.AudioTranscriptionConfig | None] = NOT_GIVEN,
        output_audio_transcription: NotGivenOr[types.AudioTranscriptionConfig | None] = NOT_GIVEN,
        vertexai: NotGivenOr[bool] = NOT_GIVEN,
        project: NotGivenOr[str] = NOT_GIVEN,
        location: NotGivenOr[str] = NOT_GIVEN,
        credentials: Any = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        http_options: NotGivenOr[types.HttpOptions] = NOT_GIVEN,
        api_version: NotGivenOr[str] = NOT_GIVEN,
        **kwargs: Any,
    ) -> None:
        # The translate config surface (`types.TranslationConfig`) only exists on
        # recent google-genai releases — fail fast with an actionable message.
        if not hasattr(types, "TranslationConfig"):
            raise RuntimeError(
                "The installed google-genai does not expose `types.TranslationConfig`. "
                "Gemini Live Translate requires google-genai>=1.55; please upgrade."
            )

        # Translation only works on the dedicated translate models, so any other
        # `model` (a chat model, or an id missing its "-preview" suffix) falls back to
        # the default rather than failing with a 1008 at connect time.
        translate_model = model if is_given(model) and model in TRANSLATION_MODELS else TRANSLATION_MODEL
        if is_given(model) and model and model not in TRANSLATION_MODELS:
            logger.warning(
                "GeminiTranslationModel ignoring model=%r; translation requires one of %r",
                model,
                TRANSLATION_MODELS,
            )

        # Translate model only speaks audio; enable both transcripts by default so
        # the source + translated text is surfaced as conversation items.
        if not is_given(input_audio_transcription):
            input_audio_transcription = types.AudioTranscriptionConfig()
        if not is_given(output_audio_transcription):
            output_audio_transcription = types.AudioTranscriptionConfig()

        # Resolve the server-side VAD / turn-detection config. An explicit
        # `realtime_input_config` always wins; otherwise assemble one from the
        # `vad_*` convenience args. Lowering `silence_duration_ms` and using HIGH
        # end-of-speech sensitivity is the main way to cut translation latency —
        # the model commits the turn sooner and starts speaking the translation.
        # If nothing is specified we send no config and keep the server defaults,
        # so the default behaviour is unchanged and safe.
        resolved_input_config = realtime_input_config
        if not is_given(resolved_input_config):
            aad_kwargs: dict[str, Any] = {}
            if vad_silence_duration_ms is not None:
                aad_kwargs["silence_duration_ms"] = int(vad_silence_duration_ms)
            if vad_prefix_padding_ms is not None:
                aad_kwargs["prefix_padding_ms"] = int(vad_prefix_padding_ms)
            if vad_start_sensitivity is not None:
                aad_kwargs["start_of_speech_sensitivity"] = _coerce_start_sensitivity(
                    vad_start_sensitivity
                )
            if vad_end_sensitivity is not None:
                aad_kwargs["end_of_speech_sensitivity"] = _coerce_end_sensitivity(
                    vad_end_sensitivity
                )
            if aad_kwargs:
                resolved_input_config = types.RealtimeInputConfig(
                    automatic_activity_detection=types.AutomaticActivityDetection(
                        **aad_kwargs
                    )
                )

        super().__init__(
            model=translate_model,
            api_key=api_key,
            # translate endpoint is audio-only
            modalities=[types.Modality.AUDIO],
            input_audio_transcription=input_audio_transcription,
            output_audio_transcription=output_audio_transcription,
            realtime_input_config=resolved_input_config,
            context_window_compression=context_window_compression,
            vertexai=vertexai,
            project=project,
            location=location if is_given(location) and location else DEFAULT_VERTEX_LOCATION,
            credentials=credentials,
            conn_options=conn_options,
            http_options=http_options,
            api_version=api_version,
        )

        self._target_language = target_language
        self._echo_target_language = echo_target_language
        self._segment_flush_delay = (
            float(segment_flush_delay)
            if segment_flush_delay is not None
            else DEFAULT_SEGMENT_FLUSH_DELAY
        )
        self._split_on_sentence = split_on_sentence
        self._voice = voice or None
        self._instructions = instructions or None

    @property
    def target_language(self) -> str:
        return self._target_language

    @property
    def echo_target_language(self) -> bool:
        return self._echo_target_language

    @property
    def segment_flush_delay(self) -> float:
        return self._segment_flush_delay

    @property
    def split_on_sentence(self) -> bool:
        return self._split_on_sentence

    @property
    def voice(self) -> str | None:
        return self._voice

    @property
    def instructions(self) -> str | None:
        return self._instructions

    def session(self, *, turn_detection_disabled: bool = False) -> GeminiTranslationSession:  # type: ignore[override]
        # the translate model always runs its own server-side VAD, so the flag is accepted and unused
        sess = GeminiTranslationSession(self)
        self._sessions.add(sess)
        return sess


class GeminiTranslationSession(RealtimeSession):
    """
    RealtimeSession subclass that drives the ``gemini-3.5-live-translate-preview`` model.

    Inherits the base Google realtime session end-to-end — audio ingestion,
    resampling, reconnect/retry, and ``server_content`` decoding (translated audio,
    source + translated transcripts). The differences from the base session are:

    - the connect config carries a ``translation_config``, the model's own ``voice``
      and ``instructions`` only when set, and drops the tools the translate endpoint
      rejects;
    - the session's instruction / chat-context / tool updates are no-ops and
      ``generate_reply`` is disabled (translation is passive).
    """

    def __init__(self, realtime_model: GeminiTranslationModel) -> None:
        # Set before super().__init__: the base ctor schedules `_main_task`, which
        # calls our `_build_connect_config`.
        self._translation_model = realtime_model
        self._segment_flush_delay = realtime_model.segment_flush_delay
        self._split_on_sentence = realtime_model.split_on_sentence
        self._segment_flush_handle: asyncio.TimerHandle | None = None
        self._input_language: str | None = None
        self._unsent_audio: types.LiveClientRealtimeInput | None = None
        self._send_idle = asyncio.Event()
        self._send_idle.set()
        super().__init__(realtime_model)

    @property
    def input_language(self) -> str | None:
        return self._input_language

    # ------------------------------------------------------------------
    # Override: connect config — translate model + translation_config
    # ------------------------------------------------------------------

    def _build_connect_config(self) -> types.LiveConnectConfig:
        opts = self._opts

        translation_config = types.TranslationConfig(
            target_language_code=self._translation_model.target_language,
            echo_target_language=self._translation_model.echo_target_language,
        )

        conf = types.LiveConnectConfig(
            response_modalities=opts.response_modalities,
            input_audio_transcription=opts.input_audio_transcription,
            output_audio_transcription=opts.output_audio_transcription,
            translation_config=translation_config,
        )

        model = self._translation_model
        if model.voice:
            conf.speech_config = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=model.voice)
                )
            )
        if model.instructions:
            conf.system_instruction = types.Content(parts=[types.Part(text=model.instructions)])

        # Optional passthroughs the translate endpoint supports.
        if self._session_resumption_handle:
            conf.session_resumption = types.SessionResumptionConfig(
                handle=self._session_resumption_handle
            )
        # Server-side VAD / turn-detection tuning — the main latency lever.
        if is_given(opts.realtime_input_config):
            conf.realtime_input_config = opts.realtime_input_config
        if is_given(opts.context_window_compression):
            conf.context_window_compression = opts.context_window_compression

        return conf

    # ------------------------------------------------------------------
    # Override: per-utterance segmentation
    #
    # The base session only finalizes a conversation item on the server's
    # `turn_complete`. The translate model streams continuously and does not send
    # a `turn_complete` per utterance, so without this every utterance would be
    # appended into a single item. We finalize the current item on a strong
    # boundary (`generation_complete`) or after a short silence in the transcript
    # stream — the same approach the OpenAI/Azure translate plugins use.
    # ------------------------------------------------------------------

    def _handle_server_content(self, server_content: types.LiveServerContent) -> None:
        if (heard := server_content.input_transcription) is not None and heard.language_code:
            self._input_language = heard.language_code
        super()._handle_server_content(server_content)

        gen = self._current_generation
        if gen is None or gen._done:
            # base already finalized this item (e.g. turn_complete) — nothing to cut
            return

        # Strong boundary: the model finished a response generation → cut now.
        if server_content.generation_complete:
            self._flush_segment()
            return

        # Sentence boundary in the translated transcript → cut per sentence. This
        # splits continuous speech (which never goes silent mid-turn) into one item
        # per sentence, using the translation's own punctuation as the boundary.
        if self._split_on_sentence and gen.output_text:
            tail = gen.output_text.rstrip()
            if tail and tail[-1] in _SENTENCE_END_CHARS:
                self._flush_segment()
                return

        # Otherwise (re)arm the silence timer on any real transcript / audio activity.
        # Guard on `.text` so empty keepalive transcription deltas don't keep an
        # utterance open indefinitely.
        has_activity = (
            (server_content.input_transcription and server_content.input_transcription.text)
            or (server_content.output_transcription and server_content.output_transcription.text)
            or server_content.model_turn
        )
        if has_activity:
            self._arm_segment_flush()

    def _start_new_generation(self) -> None:
        # A fresh generation starts a new utterance — drop any stale flush timer so
        # it can't finalize the new item prematurely.
        self._cancel_segment_flush()
        super()._start_new_generation()

    def _arm_segment_flush(self) -> None:
        self._cancel_segment_flush()
        self._segment_flush_handle = asyncio.get_event_loop().call_later(
            self._segment_flush_delay, self._flush_segment
        )

    def _cancel_segment_flush(self) -> None:
        if self._segment_flush_handle is not None:
            self._segment_flush_handle.cancel()
            self._segment_flush_handle = None

    def _flush_segment(self) -> None:
        """Finalize the current utterance as its own conversation item."""
        self._cancel_segment_flush()
        gen = self._current_generation
        if gen is None or gen._done:
            return
        # Mark completed so the base receive loop doesn't treat the next chunk as a
        # stale turn (which would trigger a reconnect), then close the item. The
        # next transcript delta starts a fresh generation via the base recv loop.
        self._generation_completed = True
        self._mark_current_generation_done()

    def _mark_current_generation_done(self) -> None:
        super()._mark_current_generation_done()
        self._chat_ctx = llm.ChatContext.empty()

    def _send_client_event(self, event: Any) -> None:
        self._send_idle.clear()
        super()._send_client_event(event)

    def _mark_restart_needed(self, on_error: bool = False) -> None:
        queued = []
        if not self._session_should_close.is_set():
            while not self._msg_ch.empty():
                queued.append(self._msg_ch.recv_nowait())
        super()._mark_restart_needed(on_error)
        for msg in queued:
            self._send_client_event(msg)

    async def _send_task(self, session: AsyncSession) -> None:
        try:
            if (msg := self._unsent_audio) is not None:
                self._unsent_audio = None
                await self._send_or_keep(session, msg)
            async for msg in self._msg_ch:
                if not isinstance(msg, types.LiveClientRealtimeInput):
                    continue
                if self._session_should_close.is_set() or self._active_session is not session:
                    self._unsent_audio = msg
                    break
                await self._send_or_keep(session, msg)
        except Exception as e:
            if not self._session_should_close.is_set():
                logger.error("error in send task: %s", e, exc_info=e)
                self._session_error = e
                self._mark_restart_needed(on_error=True)

    async def _send_or_keep(
        self, session: AsyncSession, msg: types.LiveClientRealtimeInput
    ) -> None:
        try:
            if msg.audio:
                await session.send_realtime_input(audio=msg.audio)
            elif msg.activity_start:
                await session.send_realtime_input(activity_start=msg.activity_start)
            elif msg.activity_end:
                await session.send_realtime_input(activity_end=msg.activity_end)
        except (Exception, asyncio.CancelledError):
            self._unsent_audio = msg
            raise
        if self._msg_ch.empty():
            self._send_idle.set()

    def _flush_input_audio(self) -> None:
        frames = []
        if self._input_resampler is not None:
            for f in self._input_resampler.flush():
                frames.extend(self._bstream.write(f.data.tobytes()))
            self._input_resampler = None
        frames.extend(self._bstream.flush())
        for nf in frames:
            self._send_client_event(
                types.LiveClientRealtimeInput(
                    audio=types.Blob(
                        data=nf.data.tobytes(),
                        mime_type=f"audio/pcm;rate={INPUT_AUDIO_SAMPLE_RATE}",
                    )
                )
            )

    # ------------------------------------------------------------------
    # Override: translation is passive — no prompt / tools / manual replies
    # ------------------------------------------------------------------

    async def update_instructions(self, instructions: str) -> None:
        # Kept for parity with the RealtimeSession contract but never sent; the
        # model's own `instructions` is the system instruction.
        self._opts.instructions = instructions

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        pass  # translate model keeps no server-side chat context

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        pass  # translate model does not support tools

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass  # translate model is audio-only

    def generate_reply(
        self, **kwargs: Any
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.Future()
        fut.set_exception(
            llm.RealtimeError("generate_reply is not supported in Gemini translation mode")
        )
        return fut

    async def aclose(self) -> None:
        self._cancel_segment_flush()
        if not self._msg_ch.closed:
            self._flush_input_audio()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._send_idle.wait(), _CLOSE_DRAIN_TIMEOUT)
        await super().aclose()
