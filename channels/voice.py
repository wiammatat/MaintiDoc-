"""Messages vocaux : transcription locale par faster-whisper (licence MIT), sur le processeur.

Facultatif : VOICE_MODEL vide (défaut) = messages vocaux refusés avec un message clair. Paquet à installer à part :
pip install faster-whisper. Le son est transcrit en mémoire, jamais écrit sur disque ni journalisé ; seul le texte
transcrit est envoyé à l'agent, comme une question écrite. La réponse reste écrite.
"""

import io
from functools import lru_cache

from common.config import get_settings


class VoiceUnavailable(Exception):
    pass


@lru_cache
def _model(name: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise VoiceUnavailable("Transcription non installée : pip install faster-whisper") from None
    return WhisperModel(name, device="cpu", compute_type="int8")   # int8 : ~1 Go de RAM pour « small »


def transcribe(audio: bytes) -> str:
    """Texte du message vocal (ogg/opus, mp3, m4a...). Lève VoiceUnavailable si la voix est désactivée."""
    s = get_settings()
    if not s.voice_model:
        raise VoiceUnavailable("Les messages vocaux ne sont pas activés : écrivez votre question.")
    segments, info = _model(s.voice_model).transcribe(io.BytesIO(audio), language=s.voice_language, vad_filter=True)
    if info.duration > s.voice_max_seconds:
        raise VoiceUnavailable(f"Message vocal trop long ({s.voice_max_seconds} s maximum).")
    return " ".join(seg.text.strip() for seg in segments).strip()
