"""Speech-to-text for Georgian audio.

The rest of the package only depends on the small `Transcriber` protocol,
so the real Whisper model can be swapped for a fake one in tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Protocol


@dataclass
class Segment:
    """One piece of recognised speech with its time range in seconds."""
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    """The full result of transcribing one audio file."""
    segments: list[Segment] = field(default_factory=list)
    language: str = "ka"
    language_probability: float | None = None
    duration: float | None = None

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text
        return d


class Transcriber(Protocol):
    def transcribe(self, audio_path: str | Path) -> Transcript: ...


class WhisperTranscriber:
    """Transcriber backed by faster-whisper (CTranslate2 build of OpenAI Whisper).

    model_size: tiny, base, small, medium, large-v3 ... Bigger is much more
    accurate for Georgian but slower. "small" is a sensible start on a laptop CPU.
    """

    def __init__(self, model_size: str = "small", device: str = "auto",
                 compute_type: str = "int8", beam_size: int = 5):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self._model = None  # loaded on first use: downloading takes time

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # heavy import, keep it lazy
            self._model = WhisperModel(self.model_size, device=self.device,
                                       compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio_path: str | Path) -> Transcript:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        model = self._load()
        segments, info = model.transcribe(
            str(path),
            language="ka",            # force Georgian; auto-detect often guesses wrong
            beam_size=self.beam_size,
            vad_filter=True,          # skip silence so long pauses don't create junk text
        )
        # `segments` is a generator: the actual decoding happens while we iterate.
        result = [Segment(round(s.start, 2), round(s.end, 2), s.text.strip()) for s in segments]
        return Transcript(
            segments=result,
            language=info.language,
            language_probability=round(info.language_probability, 3),
            duration=round(info.duration, 2),
        )
