import asyncio
from types import SimpleNamespace

import pytest
from google.genai import types
from livekit import rtc

from livekit.plugins.gemini_translate import GeminiTranslationModel, GeminiTranslationSession


def _model(**kwargs) -> GeminiTranslationModel:
    return GeminiTranslationModel(api_key="test-key", target_language="hi", **kwargs)


def _connect_config(model: GeminiTranslationModel):
    session = SimpleNamespace(_opts=model._opts, _translation_model=model, _session_resumption_handle=None)
    return GeminiTranslationSession._build_connect_config(session)


@pytest.mark.parametrize(
    ("given", "used"),
    [
        (None, "gemini-3.5-live-translate-preview"),
        ("gemini-3.5-live-translate-preview", "gemini-3.5-live-translate-preview"),
        ("gemini-4-live-translate", "gemini-4-live-translate"),
        ("gemini-2.5-flash", "gemini-3.5-live-translate-preview"),
    ],
)
def test_model_is_a_translate_model(given, used):
    model = _model(**({"model": given} if given else {}))
    assert model._opts.model == used


def test_vertex_location_defaults_to_global():
    assert _model(vertexai=True, project="p")._opts.location == "global"
    assert _model(vertexai=True, project="p", location="europe-west4")._opts.location == "europe-west4"


def test_voice_and_instructions_are_sent_only_when_set():
    plain = _connect_config(_model())
    assert plain.speech_config is None
    assert plain.system_instruction is None
    assert plain.translation_config.target_language_code == "hi"

    conf = _connect_config(_model(voice="Kore", instructions="Keep product names in English."))
    assert conf.speech_config.voice_config.prebuilt_voice_config.voice_name == "Kore"
    assert conf.system_instruction.parts[0].text == "Keep product names in English."


async def _idle(self):
    await asyncio.Event().wait()


def _run_session(monkeypatch, body):
    monkeypatch.setattr(GeminiTranslationSession, "_main_task", _idle)

    async def go():
        session = _model().session()
        try:
            await body(session)
        finally:
            await session.aclose()

    asyncio.run(go())


def _audio(ms: int) -> rtc.AudioFrame:
    samples = 16000 * ms // 1000
    return rtc.AudioFrame(b"\1\0" * samples, 16000, 1, samples)


class _FakeLive:
    def __init__(self, fail_first: bool = False) -> None:
        self.sent: list[bytes] = []
        self._fail = fail_first

    async def send_realtime_input(self, *, audio):
        if self._fail:
            self._fail = False
            raise ConnectionError("socket closed")
        self.sent.append(audio.data)


def test_finished_utterance_is_not_kept_for_replay(monkeypatch):
    async def body(session):
        session._start_new_generation()
        session._handle_server_content(
            types.LiveServerContent(
                input_transcription=types.Transcription(text="Hello there.", language_code="en"),
                output_transcription=types.Transcription(text="नमस्ते।"),
            )
        )
        session._flush_segment()
        assert session._chat_ctx.items == []
        assert session.input_language == "en"

    _run_session(monkeypatch, body)


def test_restart_keeps_queued_audio(monkeypatch):
    async def body(session):
        for _ in range(3):
            session.push_audio(_audio(50))
        session._mark_restart_needed()
        queued = []
        while not session._msg_ch.empty():
            queued.append(session._msg_ch.recv_nowait())
        assert len(queued) == 3

    _run_session(monkeypatch, body)


def test_failed_send_is_resent_on_the_next_connection(monkeypatch):
    async def body(session):
        session.push_audio(_audio(50))
        broken = _FakeLive(fail_first=True)
        session._active_session = broken
        await session._send_task(broken)
        assert session._unsent_audio is not None
        session._session_should_close.clear()

        fresh = _FakeLive()
        session._active_session = fresh
        session.push_audio(_audio(50))
        session._msg_ch.close()
        await session._send_task(fresh)
        assert len(fresh.sent) == 2
        assert session._unsent_audio is None

    _run_session(monkeypatch, body)


def test_close_sends_the_audio_tail(monkeypatch):
    async def body(session):
        session.push_audio(_audio(30))
        assert session._msg_ch.empty()
        session._flush_input_audio()
        tail = session._msg_ch.recv_nowait()
        assert len(tail.audio.data) == 16000 * 30 // 1000 * 2

    _run_session(monkeypatch, body)
