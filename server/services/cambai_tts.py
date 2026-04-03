import os
import tempfile

from camb.client import CambAI, save_stream_to_file
from camb.types import StreamTtsOutputConfiguration
from core.config import settings
from core.logging import log


class CambAITTSService:
    def __init__(self):
        self.client = CambAI(api_key=settings.CAMBAI_API_KEY)
        self.voice_mapping = settings.CAMBAI_VOICE_MAP

    def generate_speech(self, text: str, voice: str, response_format: str = "mp3") -> str:
        voice_id = self._resolve_voice_id(voice)
        speech_model = settings.CAMBAI_SPEECH_MODEL

        temp_output = tempfile.NamedTemporaryFile(delete=False, suffix=f".{response_format}")
        try:
            stream = self.client.text_to_speech.tts(
                text=text,
                language=settings.CAMBAI_LANGUAGE if hasattr(settings, 'CAMBAI_LANGUAGE') else "en-us",
                voice_id=voice_id,
                speech_model=speech_model,
                output_configuration=StreamTtsOutputConfiguration(format=response_format),
            )
            save_stream_to_file(stream, temp_output.name)
            return temp_output.name
        except Exception as e:
            log.error(f"CAMB AI TTS generation failed: {str(e)}")
            if os.path.exists(temp_output.name):
                os.remove(temp_output.name)
            raise

    def _resolve_voice_id(self, voice: str) -> int:
        if voice in self.voice_mapping:
            return self.voice_mapping[voice]
        try:
            return int(voice)
        except (ValueError, TypeError):
            log.warning(f"Unknown voice '{voice}', using default voice 147320")
            return 147320
