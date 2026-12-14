import json
from georgian_stt.exporters import _timestamp, to_srt, to_txt, to_vtt, to_json
from georgian_stt.transcriber import Segment, Transcript


def test_timestamp_formats():
    assert _timestamp(0, ",") == "00:00:00,000"
    assert _timestamp(61.25, ",") == "00:01:01,250"
    assert _timestamp(3723.4567, ".") == "01:02:03.457"
    assert _timestamp(-1, ",") == "00:00:00,000"


def test_srt(transcript):
    srt = to_srt(transcript)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:03,200\nგამარჯობა")
    assert "5\n00:00:15,000 --> 00:01:01,250\n" in srt


def test_srt_skips_empty_segments_and_renumbers():
    t = Transcript([Segment(0, 1, "ა"), Segment(1, 2, ""), Segment(2, 3, "ბ")])
    assert to_srt(t) == "1\n00:00:00,000 --> 00:00:01,000\nა\n\n2\n00:00:02,000 --> 00:00:03,000\nბ\n"


def test_vtt_and_txt(transcript):
    assert to_vtt(transcript).startswith("WEBVTT\n\n00:00:00.000 --> 00:00:03.200\n")
    assert to_txt(transcript).count("\n") == 5


def test_json_keeps_georgian_and_summary(transcript):
    s = to_json(transcript, summary="მოკლედ")
    d = json.loads(s)
    assert "გამარჯობა" in s          # not escaped as გ...
    assert d["summary"] == "მოკლედ"
    assert d["text"].startswith("გამარჯობა")
    assert d["segments"][1]["start"] == 3.2
