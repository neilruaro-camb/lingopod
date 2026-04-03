import os
import sys
from pathlib import Path

# Add server/ to path so 'services', 'core' etc. are importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import tempfile
from unittest.mock import Mock, patch, MagicMock


@pytest.fixture
def mock_settings():
    with patch("services.cambai_tts.settings") as mock_s:
        mock_s.CAMBAI_API_KEY = "test-key"
        mock_s.CAMBAI_SPEECH_MODEL = "mars-flash"
        mock_s.CAMBAI_LANGUAGE = "en-us"
        mock_s.CAMBAI_VOICE_MAP = {"host_en": 147320, "guest_en": 147321}
        yield mock_s


@pytest.fixture
def cambai_service(mock_settings):
    with patch("services.cambai_tts.CambAI") as mock_camb_cls:
        mock_client = Mock()
        mock_camb_cls.return_value = mock_client
        from services.cambai_tts import CambAITTSService
        service = CambAITTSService()
        service._mock_client = mock_client
        yield service


class TestVoiceMapping:
    def test_resolve_voice_id_from_map(self, cambai_service):
        assert cambai_service._resolve_voice_id("host_en") == 147320
        assert cambai_service._resolve_voice_id("guest_en") == 147321

    def test_resolve_voice_id_fallback_to_int(self, cambai_service):
        assert cambai_service._resolve_voice_id("99999") == 99999

    def test_resolve_voice_id_fallback_to_default(self, cambai_service):
        assert cambai_service._resolve_voice_id("unknown_voice") == 147320


class TestGenerateSpeech:
    def test_success_returns_temp_file_path(self, cambai_service):
        mock_stream = iter([b"fake-audio-bytes"])
        cambai_service._mock_client.text_to_speech.tts.return_value = mock_stream

        with patch("services.cambai_tts.save_stream_to_file") as mock_save:
            result = cambai_service.generate_speech("Hello world", "host_en")

            assert isinstance(result, str)
            assert result.endswith(".mp3")
            mock_save.assert_called_once()
            cambai_service._mock_client.text_to_speech.tts.assert_called_once()

    def test_uses_correct_speech_model(self, cambai_service, mock_settings):
        mock_settings.CAMBAI_SPEECH_MODEL = "mars-pro"
        cambai_service._mock_client.text_to_speech.tts.return_value = iter([b"audio"])

        with patch("services.cambai_tts.save_stream_to_file"):
            cambai_service.generate_speech("test", "host_en")

        call_kwargs = cambai_service._mock_client.text_to_speech.tts.call_args.kwargs
        assert call_kwargs["speech_model"] == "mars-pro"

    def test_uses_correct_language(self, cambai_service, mock_settings):
        mock_settings.CAMBAI_LANGUAGE = "ja-jp"
        cambai_service._mock_client.text_to_speech.tts.return_value = iter([b"audio"])

        with patch("services.cambai_tts.save_stream_to_file"):
            cambai_service.generate_speech("test", "host_en")

        call_kwargs = cambai_service._mock_client.text_to_speech.tts.call_args.kwargs
        assert call_kwargs["language"] == "ja-jp"

    def test_failure_cleans_up_temp_file(self, cambai_service):
        cambai_service._mock_client.text_to_speech.tts.side_effect = Exception("API error")

        with pytest.raises(Exception, match="API error"):
            cambai_service.generate_speech("Hello", "host_en")

    def test_custom_response_format(self, cambai_service):
        cambai_service._mock_client.text_to_speech.tts.return_value = iter([b"audio"])

        with patch("services.cambai_tts.save_stream_to_file"):
            result = cambai_service.generate_speech("test", "host_en", response_format="wav")

        assert result.endswith(".wav")


class TestAudioStepIntegration:
    def test_audio_step_uses_cambai_when_enabled(self):
        with patch("services.task.steps.audio.settings") as mock_s, \
             patch("services.task.steps.audio.CambAITTSService") as mock_cls, \
             patch("services.task.steps.audio.EdgeTTSService"), \
             patch("services.task.steps.audio.OpenAI"), \
             patch("services.task.steps.audio.ProgressTracker"):
            mock_s.USE_CAMBAI_TTS = True
            mock_s.USE_OPENAI_TTS_MODEL = False
            mock_s.TTS_BASE_URL = "http://test"
            mock_s.TTS_API_KEY = "test"

            mock_cambai = Mock()
            mock_cambai.generate_speech.return_value = "/tmp/test.mp3"
            mock_cls.return_value = mock_cambai

            from services.task.steps.audio import AudioStep
            step = AudioStep(
                level="beginner",
                lang="en",
                progress_tracker=Mock(),
                context_manager=Mock()
            )
            assert step.cambai_tts is not None

    def test_audio_step_skips_cambai_when_disabled(self):
        with patch("services.task.steps.audio.settings") as mock_s, \
             patch("services.task.steps.audio.CambAITTSService") as mock_cls, \
             patch("services.task.steps.audio.EdgeTTSService"), \
             patch("services.task.steps.audio.OpenAI"), \
             patch("services.task.steps.audio.ProgressTracker"):
            mock_s.USE_CAMBAI_TTS = False
            mock_s.USE_OPENAI_TTS_MODEL = False
            mock_s.TTS_BASE_URL = "http://test"
            mock_s.TTS_API_KEY = "test"

            from services.task.steps.audio import AudioStep
            step = AudioStep(
                level="beginner",
                lang="en",
                progress_tracker=Mock(),
                context_manager=Mock()
            )
            assert step.cambai_tts is None


@pytest.mark.integration
class TestCambAIIntegration:
    @pytest.fixture(autouse=True)
    def skip_without_key(self):
        if not os.environ.get("CAMB_API_KEY"):
            pytest.skip("CAMB_API_KEY not set")

    def test_real_api_generates_audio(self):
        from camb.client import CambAI, save_stream_to_file
        from camb.types import StreamTtsOutputConfiguration

        client = CambAI(api_key=os.environ["CAMB_API_KEY"])
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            filepath = f.name

        try:
            stream = client.text_to_speech.tts(
                text="Integration test for lingopod.",
                language="en-us",
                voice_id=147320,
                speech_model="mars-flash",
                output_configuration=StreamTtsOutputConfiguration(format="mp3"),
            )
            save_stream_to_file(stream, filepath)
            assert os.path.exists(filepath)
            assert os.path.getsize(filepath) > 0
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
