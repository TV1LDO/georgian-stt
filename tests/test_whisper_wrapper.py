import sys
from types import ModuleType, SimpleNamespace

from georgian_stt.transcriber import WhisperTranscriber


def test_whisper_wrapper_with_stub_model(tmp_path, monkeypatch):
    """Exercise the real WhisperTranscriber code with a stub faster_whisper module."""
    seen = {}

    class StubModel:
        def __init__(self, size, device, compute_type):
            seen["init"] = (size, device, compute_type)

        def transcribe(self, path, **kw):
            seen["kw"] = kw
            segs = (SimpleNamespace(start=s, end=s + 1.234, text=f" ტექსტი {i} ")
                    for i, s in enumerate([0.0, 1.5]))           # generator, like the real one
            return segs, SimpleNamespace(language="ka", language_probability=0.9123, duration=2.7349)

    stub = ModuleType("faster_whisper"); stub.WhisperModel = StubModel
    monkeypatch.setitem(sys.modules, "faster_whisper", stub)

    audio = tmp_path / "a.wav"; audio.write_bytes(b"x")
    t = WhisperTranscriber(model_size="tiny", device="cpu").transcribe(audio)

    assert seen["init"] == ("tiny", "cpu", "int8")
    assert seen["kw"]["language"] == "ka" and seen["kw"]["vad_filter"] is True
    assert [s.text for s in t.segments] == ["ტექსტი 0", "ტექსტი 1"]
    assert t.segments[0].end == 1.23 and t.duration == 2.73 and t.language_probability == 0.912
