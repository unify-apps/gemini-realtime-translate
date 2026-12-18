from types import SimpleNamespace

import pytest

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
