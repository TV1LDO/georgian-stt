import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from georgian_stt.cli import build_parser, cmd_evaluate, cmd_transcribe
from georgian_stt.evaluate import evaluate, read_manifest, score
from georgian_stt.transcriber import Segment, Transcript, WhisperTranscriber
from tests.conftest import FakeTranscriber


def test_score_ignores_case_and_punctuation():
    wer, cer = score(["ᲒᲐᲛᲐᲠᲯᲝᲑᲐ მსოფლიო."], ["გამარჯობა მსოფლიო"])
    assert wer == 0 and cer == 0
    wer, _ = score(["ერთი ორი სამი ოთხი"], ["ერთი ორი სამი ხუთი"])
    assert wer == pytest.approx(0.25)


class MapTranscriber:
    def __init__(self, answers): self.answers = answers
    def transcribe(self, p):
        return Transcript([Segment(0, 1, self.answers[p.name])])


def test_evaluate_manifest(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x"); (tmp_path / "b.wav").write_bytes(b"x")
    m = tmp_path / "m.tsv"
    m.write_text("# comment\na.wav\tერთი ორი\nb.wav\tსამი ოთხი\n\n", encoding="utf-8")
    assert len(read_manifest(m)) == 2
    r = evaluate(MapTranscriber({"a.wav": "ერთი ორი", "b.wav": "სამი ხუთი"}), m)
    assert r.n_clips == 2 and r.wer == 0.25
    assert r.rows[1]["wer"] == 0.5


def test_cli_transcribe_writes_files(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    args = build_parser().parse_args(["transcribe", "lecture.mp3", "-o", str(tmp_path),
                                      "-f", "txt", "srt", "json", "--summary", "extractive"])
    assert cmd_transcribe(args, transcriber=FakeTranscriber()) == 0
    assert (tmp_path / "lecture.srt").read_text(encoding="utf-8").startswith("1\n")
    d = json.loads((tmp_path / "lecture.json").read_text(encoding="utf-8"))
    assert d["summary"] and d["duration"] == 61.25
    assert "Summary" in capsys.readouterr().out


def test_cli_evaluate(tmp_path, capsys):
    (tmp_path / "a.wav").write_bytes(b"x")
    m = tmp_path / "m.tsv"; m.write_text("a.wav\tერთი ორი\n", encoding="utf-8")
    rep = tmp_path / "rep.json"
    args = build_parser().parse_args(["evaluate", str(m), "--report", str(rep)])
    assert cmd_evaluate(args, transcriber=MapTranscriber({"a.wav": "ერთი"})) == 0
    assert "WER: 50.0%" in capsys.readouterr().out
    assert json.loads(rep.read_text(encoding="utf-8"))["wer"] == 0.5


def test_whisper_missing_file():
    with pytest.raises(FileNotFoundError):
        WhisperTranscriber().transcribe("does-not-exist.wav")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from georgian_stt.web.app import app
    app.state.transcriber = FakeTranscriber()
    return TestClient(app)


def test_web_index_and_health(client):
    assert "ქართული" in client.get("/").text
    assert client.get("/api/health").json() == {"status": "ok"}


def test_web_transcribe(client):
    r = client.post("/api/transcribe?summary=extractive",
                    files={"file": ("clip.mp3", b"fake-audio", "audio/mpeg")})
    assert r.status_code == 200
    d = r.json()
    assert len(d["segments"]) == 5 and d["srt"].startswith("1\n") and d["summary"]


def test_web_rejects_bad_files(client):
    assert client.post("/api/transcribe", files={"file": ("x.exe", b"1")}).status_code == 400
    assert client.post("/api/transcribe", files={"file": ("x.mp3", b"")}).status_code == 400
