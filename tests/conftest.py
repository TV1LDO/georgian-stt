import pytest
from georgian_stt.transcriber import Segment, Transcript

SAMPLE = [
    Segment(0.0, 3.2, "გამარჯობა, დღეს ვისაუბრებთ ქუთაისის ისტორიაზე."),
    Segment(3.2, 7.9, "ქუთაისი საქართველოს ერთ-ერთი უძველესი ქალაქია."),
    Segment(7.9, 12.5, "ბაგრატის ტაძარი ქუთაისის მთავარი ისტორიული ძეგლია."),
    Segment(12.5, 15.0, "ამინდი დღეს კარგია."),
    Segment(15.0, 61.25, "გელათის მონასტერი ქუთაისის მახლობლად მდებარეობს და იუნესკოს ძეგლია."),
]


class FakeTranscriber:
    """Stands in for Whisper so tests run fast and offline."""
    def __init__(self, segments=None):
        self.segments = SAMPLE if segments is None else segments
        self.calls = []

    def transcribe(self, audio_path):
        self.calls.append(str(audio_path))
        return Transcript(segments=list(self.segments), language="ka",
                          language_probability=0.97, duration=61.25)


@pytest.fixture
def fake():
    return FakeTranscriber()


@pytest.fixture
def transcript(fake):
    return fake.transcribe("x.wav")
