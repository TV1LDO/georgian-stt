# georgian-stt · ქართული მეტყველება → ტექსტი

[![tests](https://github.com/TV1LDO/georgian-stt/actions/workflows/tests.yml/badge.svg)](https://github.com/TV1LDO/georgian-stt/actions/workflows/tests.yml)

Transcribe Georgian audio and video into timed text, subtitles and a short summary.
Built on [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (an optimized OpenAI Whisper), with a CLI, a small web app and an accuracy benchmark.

Georgian is a low-resource language for speech recognition: Whisper's accuracy on it is much lower than on English.
This project measures that and tries to improve on it instead of hiding it.

![Web app showing a timed Georgian transcript and summary](docs/screenshot.png)

*The web app (shown with sample text).*

## Features

- **Transcription** of mp3 / wav / m4a / ogg / mp4 and more (anything ffmpeg can read), with Georgian forced as the language and silence skipped (VAD).
- **Exports**: `.txt`, `.srt` and `.vtt` subtitles, and `.json` with segment timestamps.
- **Summaries**: an offline extractive summarizer, or a Georgian LLM summary through the Claude API.
- **Web app**: drag and drop a file, read the transcript, click a timestamp to play from there, download subtitles.
- **Evaluation**: WER and CER on a labeled test set (for example Mozilla Common Voice Georgian), with Georgian-aware text normalization.
- **Tests**: 20 pytest tests that run offline using a fake transcriber.

## Quick start

```bash
git clone https://github.com/TV1LDO/georgian-stt.git
cd georgian-stt
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

You also need **ffmpeg** on your PATH (Windows: `winget install ffmpeg`, macOS: `brew install ffmpeg`, Linux: `apt install ffmpeg`).

### CLI

```bash
georgian-stt transcribe lecture.mp3                     # writes outputs/lecture.txt, .srt, .json
georgian-stt --model medium transcribe interview.m4a -f srt vtt
georgian-stt transcribe news.mp4 --summary none
```

The first run downloads the model from Hugging Face (`small` is about 500 MB).

| Model | Speed on a laptop CPU | Georgian accuracy |
|---|---|---|
| `tiny`, `base` | fast | poor, only useful for testing |
| `small` | ok | usable |
| `medium`, `large-v3` | slow without a GPU | best |

### Web app

```bash
uvicorn georgian_stt.web.app:app --reload
# open http://127.0.0.1:8000
```

Pick the model with `GEORGIAN_STT_MODEL=medium`.

### LLM summaries (optional)

```bash
pip install -e ".[llm]"
export ANTHROPIC_API_KEY=...        # then --summary auto uses the LLM automatically
```

### Measuring accuracy

Create a TSV file with one clip per line, `audio-path<TAB>correct text` (see `examples/manifest.example.tsv`), then run:

```bash
georgian-stt --model small evaluate data/manifest.tsv --limit 200 --report report.json
# Clips: 200   WER: xx.x%   CER: xx.x%
```

Good test data is the Georgian (`ka`) test split of [Mozilla Common Voice](https://commonvoice.mozilla.org/ka/datasets): its `test.tsv` has `path` and `sentence` columns.
Text is normalized before scoring: Unicode NFC, Mtavruli capitals changed to Mkhedruli, punctuation removed.

## Project structure

```
src/georgian_stt/
  transcriber.py   Segment / Transcript data classes, WhisperTranscriber
  exporters.py     txt, srt, vtt, json
  text.py          Georgian normalization, sentence splitting, stop words
  summarizer.py    extractive + Claude summarizers
  evaluate.py      WER / CER over a manifest
  cli.py           georgian-stt command
  web/             FastAPI app + single-page UI
tests/             offline tests (a fake transcriber stands in for Whisper)
```

## Run the tests

```bash
pytest -q
```

## Results

| Model | Test set | Clips | WER | CER |
|---|---|---|---|---|
| small | Common Voice ka test | – | *to fill in* | *to fill in* |
| medium | Common Voice ka test | – | *to fill in* | *to fill in* |

## Roadmap

- [ ] Benchmark `small`, `medium` and `large-v3` on Common Voice Georgian and fill in the table
- [ ] Compare with a Georgian fine-tuned Whisper checkpoint from Hugging Face
- [ ] Add punctuation restoration (Whisper often leaves Georgian text unpunctuated)
- [ ] Live microphone transcription in the web app
- [ ] Dockerfile and a hosted demo

## License

MIT
