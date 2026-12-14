"""Turn a Transcript into plain text, SRT/VTT subtitles or JSON."""
from __future__ import annotations

import json

from .transcriber import Transcript


def _timestamp(seconds: float, sep: str) -> str:
    """Format seconds as HH:MM:SS<sep>mmm (SRT uses ',', VTT uses '.')."""
    ms_total = int(round(max(seconds, 0.0) * 1000))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_txt(t: Transcript) -> str:
    return "\n".join(s.text for s in t.segments if s.text) + "\n"


def to_srt(t: Transcript) -> str:
    blocks = []
    for i, s in enumerate((s for s in t.segments if s.text), start=1):
        blocks.append(f"{i}\n{_timestamp(s.start, ',')} --> {_timestamp(s.end, ',')}\n{s.text}\n")
    return "\n".join(blocks)


def to_vtt(t: Transcript) -> str:
    lines = ["WEBVTT", ""]
    for s in t.segments:
        if s.text:
            lines += [f"{_timestamp(s.start, '.')} --> {_timestamp(s.end, '.')}", s.text, ""]
    return "\n".join(lines)


def to_json(t: Transcript, summary: str | None = None) -> str:
    d = t.to_dict()
    if summary is not None:
        d["summary"] = summary
    return json.dumps(d, ensure_ascii=False, indent=2)  # keep Georgian letters readable


EXPORTERS = {"txt": to_txt, "srt": to_srt, "vtt": to_vtt, "json": to_json}
