"""Summarise a Georgian transcript.

Two backends:
* ExtractiveSummarizer - works offline, picks the most informative sentences.
* ClaudeSummarizer     - writes a real Georgian summary with an LLM
                         (needs `pip install georgian-stt[llm]` and ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import os
from collections import Counter

from .text import STOPWORDS, split_sentences, words
from .transcriber import Transcript


class ExtractiveSummarizer:
    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def summarize(self, t: Transcript) -> str:
        # Whisper often leaves Georgian unpunctuated, so if the text has no
        # sentence breaks we treat each timed segment as a "sentence".
        units = split_sentences(t.text)
        if len(units) <= 1:
            units = [s.text.strip() for s in t.segments if s.text.strip()]
        if len(units) <= self.max_sentences:
            return " ".join(units)

        # Word frequency over the whole transcript, ignoring stop words.
        freq = Counter(w for w in words(t.text) if w not in STOPWORDS and len(w) > 1)
        if not freq:
            return " ".join(units[: self.max_sentences])

        def score(unit: str) -> float:
            ws = [w for w in words(unit) if w not in STOPWORDS and len(w) > 1]
            # average, not sum, so long rambling sentences don't always win
            return sum(freq[w] for w in ws) / len(ws) if ws else 0.0

        best = sorted(range(len(units)), key=lambda i: score(units[i]), reverse=True)
        keep = sorted(best[: self.max_sentences])  # back to original order
        return " ".join(units[i] for i in keep)


class ClaudeSummarizer:
    PROMPT = (
        "ქვემოთ არის აუდიოჩანაწერის ავტომატური ტრანსკრიფცია ქართულად. "
        "მასში შეიძლება იყოს ამოცნობის შეცდომები. დაწერე მოკლე შეჯამება ქართულად "
        "(3-5 პუნქტი), მხოლოდ იმის საფუძველზე, რაც ტექსტში წერია.\n\n"
        "ტრანსკრიფცია:\n{text}"
    )

    def __init__(self, model: str | None = None, max_tokens: int = 600):
        self.model = model or os.environ.get("GEORGIAN_STT_LLM_MODEL", "claude-haiku-5-5")
        self.max_tokens = max_tokens

    def summarize(self, t: Transcript) -> str:
        if not t.text:
            return ""
        import anthropic  # optional dependency
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        msg = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": self.PROMPT.format(text=t.text)}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


def get_summarizer(kind: str = "auto"):
    """'extractive', 'llm', or 'auto' (LLM if an API key is set, else extractive)."""
    if kind == "llm" or (kind == "auto" and os.environ.get("ANTHROPIC_API_KEY")):
        return ClaudeSummarizer()
    return ExtractiveSummarizer()
