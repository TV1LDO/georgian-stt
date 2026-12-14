from georgian_stt.summarizer import ExtractiveSummarizer, get_summarizer, ClaudeSummarizer
from georgian_stt.text import normalize, split_sentences
from georgian_stt.transcriber import Segment, Transcript


def test_normalize_mtavruli_and_punctuation():
    assert normalize("ᲒᲐᲛᲐᲠᲯᲝᲑᲐ,  მსოფლიო!") == "გამარჯობა მსოფლიო"


def test_split_sentences():
    assert split_sentences("ერთი. ორი? სამი!") == ["ერთი.", "ორი?", "სამი!"]


def test_extractive_picks_on_topic_sentences_in_order(transcript):
    out = ExtractiveSummarizer(max_sentences=2).summarize(transcript)
    assert "ამინდი" not in out                 # off-topic sentence dropped
    assert out.index("ბაგრატის") < out.index("გელათის") if "გელათის" in out else True
    assert len(split_sentences(out)) == 2


def test_extractive_unpunctuated_uses_segments():
    t = Transcript([Segment(0, 1, "ქუთაისი ლამაზია"), Segment(1, 2, "ქუთაისი ძველია"),
                    Segment(2, 3, "ჰო კარგი"), Segment(3, 4, "ქუთაისი დიდი ქალაქია")])
    out = ExtractiveSummarizer(max_sentences=2).summarize(t)
    assert "ჰო კარგი" not in out


def test_short_transcript_returned_whole():
    t = Transcript([Segment(0, 1, "მოკლე ტექსტი.")])
    assert ExtractiveSummarizer().summarize(t) == "მოკლე ტექსტი."
    assert ExtractiveSummarizer().summarize(Transcript()) == ""


def test_get_summarizer_auto(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert isinstance(get_summarizer("auto"), ExtractiveSummarizer)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert isinstance(get_summarizer("auto"), ClaudeSummarizer)
