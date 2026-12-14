"""Measure transcription accuracy with WER and CER.

Manifest format: a TSV file, one clip per line:
    path/to/clip.mp3<TAB>the correct Georgian sentence

Mozilla Common Voice (Georgian) ships exactly this kind of data, so you can
build a manifest from its `test.tsv` (columns `path` and `sentence`).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import jiwer

from .text import normalize
from .transcriber import Transcriber


@dataclass
class EvalResult:
    n_clips: int
    wer: float
    cer: float
    rows: list[dict]


def read_manifest(manifest: str | Path) -> list[tuple[Path, str]]:
    manifest = Path(manifest)
    items = []
    with manifest.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 2 or not row[0].strip() or row[0].startswith("#"):
                continue
            audio = Path(row[0].strip())
            if not audio.is_absolute():
                audio = manifest.parent / audio  # paths relative to the manifest
            items.append((audio, row[1].strip()))
    return items


def score(references: list[str], hypotheses: list[str]) -> tuple[float, float]:
    refs = [normalize(r) for r in references]
    hyps = [normalize(h) for h in hypotheses]
    return jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)


def evaluate(transcriber: Transcriber, manifest: str | Path, limit: int | None = None) -> EvalResult:
    items = read_manifest(manifest)[:limit]
    if not items:
        raise ValueError("Manifest has no usable lines")
    refs, hyps, rows = [], [], []
    for audio, ref in items:
        hyp = transcriber.transcribe(audio).text
        refs.append(ref)
        hyps.append(hyp)
        w, c = score([ref], [hyp])
        rows.append({"audio": str(audio), "reference": ref, "hypothesis": hyp,
                     "wer": round(w, 3), "cer": round(c, 3)})
    wer, cer = score(refs, hyps)  # corpus-level, not an average of per-clip scores
    return EvalResult(len(items), round(wer, 4), round(cer, 4), rows)
