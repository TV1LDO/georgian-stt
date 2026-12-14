"""Command line:  georgian-stt transcribe FILE  |  georgian-stt evaluate MANIFEST"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .exporters import EXPORTERS, to_json
from .summarizer import get_summarizer
from .transcriber import WhisperTranscriber


def _transcriber(args):
    return WhisperTranscriber(model_size=args.model, device=args.device)


def cmd_transcribe(args, transcriber=None) -> int:
    transcriber = transcriber or _transcriber(args)
    t = transcriber.transcribe(args.audio)
    summary = get_summarizer(args.summary).summarize(t) if args.summary != "none" else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.audio).stem
    written = []
    for fmt in args.formats:
        content = to_json(t, summary) if fmt == "json" else EXPORTERS[fmt](t)
        path = out_dir / f"{stem}.{fmt}"
        path.write_text(content, encoding="utf-8")
        written.append(path)

    print(t.text)
    if summary:
        print("\n--- შეჯამება / Summary ---\n" + summary)
    print("\nSaved: " + ", ".join(str(p) for p in written), file=sys.stderr)
    return 0


def cmd_evaluate(args, transcriber=None) -> int:
    from .evaluate import evaluate
    transcriber = transcriber or _transcriber(args)
    r = evaluate(transcriber, args.manifest, limit=args.limit)
    print(f"Clips: {r.n_clips}   WER: {r.wer:.1%}   CER: {r.cer:.1%}")
    if args.report:
        Path(args.report).write_text(
            json.dumps({"wer": r.wer, "cer": r.cer, "rows": r.rows}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"Per-clip report: {args.report}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="georgian-stt", description="Georgian speech-to-text")
    p.add_argument("--model", default="small", help="Whisper size: tiny/base/small/medium/large-v3")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("transcribe", help="Transcribe one audio/video file")
    t.add_argument("audio")
    t.add_argument("-o", "--out-dir", default="outputs")
    t.add_argument("-f", "--formats", nargs="+", default=["txt", "srt", "json"],
                   choices=sorted(EXPORTERS))
    t.add_argument("--summary", default="auto", choices=["auto", "extractive", "llm", "none"])
    t.set_defaults(func=cmd_transcribe)

    e = sub.add_parser("evaluate", help="Compute WER/CER on a TSV manifest")
    e.add_argument("manifest")
    e.add_argument("--limit", type=int)
    e.add_argument("--report", help="Write per-clip JSON report here")
    e.set_defaults(func=cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
