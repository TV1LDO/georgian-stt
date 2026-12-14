"""Georgian text helpers: normalisation (for fair WER scores) and sentence splitting."""
from __future__ import annotations

import re
import unicodedata

# Everything that is not a letter, digit or space becomes a space.
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")
_SENT_END = re.compile(r"(?<=[.!?…])\s+")
_WORD = re.compile(r"\w+", re.UNICODE)

# Common Georgian function words that carry little meaning for summaries.
STOPWORDS = {
    "და", "რომ", "არის", "ეს", "ის", "იყო", "არ", "ან", "მაგრამ", "თუ", "რა",
    "როგორც", "კი", "ასევე", "უნდა", "ჩვენ", "მე", "შენ", "ისინი", "ამ", "იმ",
    "ძალიან", "უკვე", "ერთი", "მისი", "მათი", "ჩემი", "თავისი", "ყველა", "ვერ",
    "აქ", "იქ", "ახლა", "როცა", "რადგან", "ხოლო", "ანუ", "მერე", "ჰო", "კარგი",
}


def normalize(text: str) -> str:
    """Make text comparable: NFC, Mtavruli capitals -> Mkhedruli, drop punctuation.

    Python's casefold() maps Georgian Mtavruli (U+1C90-) to ordinary Mkhedruli
    letters, so 'ᲒᲐᲛᲐᲠᲯᲝᲑᲐ' and 'გამარჯობა' compare as equal.
    """
    text = unicodedata.normalize("NFC", text).casefold()
    text = _PUNCT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_END.split(text.strip()) if s.strip()]


def words(text: str) -> list[str]:
    return _WORD.findall(normalize(text))
