"""Turns transcribed text into dial-protocol tokens: dial / connect / disconnect / digits / other words."""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass

DIGIT_WORDS = {
    "zero": "0", "oh": "0", "o": "0",
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "niner": "9",
}
MULTIPLIERS = {"double": 2, "triple": 3, "treble": 3}
_TOKEN = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)
_SUFFIXES = {"s", "es", "d", "ed", "er", "ers", "ing", "led", "ler", "ling"}  # dials, dialed, connected, ...


@dataclass(frozen=True)
class Token:
    kind: str   # "dial" | "connect" | "disconnect" | "digits" | "word"
    value: str  # digits for "digits", the word otherwise


def _digit_value(token: str) -> str | None:
    if token in DIGIT_WORDS:
        return DIGIT_WORDS[token]
    if token.isdigit():
        return "".join(str(unicodedata.digit(ch)) for ch in token)  # also Devanagari / Arabic-Indic digits
    return None


class Lexer:
    def __init__(self, dial_words, connect_words, disconnect_words, fuzzy_cutoff: float = 0.75):
        self._keywords = {
            "dial": [str(w).lower() for w in dial_words],
            "connect": [str(w).lower() for w in connect_words],
            "disconnect": [str(w).lower() for w in disconnect_words],
        }
        self._exact = {w: kind for kind, words in self._keywords.items() for w in words}
        self._cutoff = fuzzy_cutoff

    def _keyword_kind(self, token: str) -> str | None:
        """Exact keyword, a regular inflection of it, or (if enabled) a close misspelling."""
        if token in self._exact:
            return self._exact[token]
        scores: dict[str, float] = {}
        for kind, words in self._keywords.items():
            for word in words:
                if token.startswith(word) and token[len(word):] in _SUFFIXES:
                    score = 1.0
                elif self._cutoff > 0 and len(token) >= 3:
                    score = difflib.SequenceMatcher(None, token, word).ratio()
                else:
                    continue
                scores[kind] = max(scores.get(kind, 0.0), score)
        if not scores:
            return None
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top_kind, top_score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        # a clear winner only: "disconnect" and "connect" look alike and must never be confused
        return top_kind if top_score >= self._cutoff and top_score - runner_up >= 0.05 else None

    def tokens(self, text: str) -> list[Token]:
        out: list[Token] = []
        repeat = 1
        for raw in _TOKEN.findall(text.lower()):
            if raw in MULTIPLIERS:
                repeat = MULTIPLIERS[raw]
                continue
            digits = _digit_value(raw)
            if digits is not None:
                out.append(Token("digits", digits * repeat if len(digits) == 1 else digits))
                repeat = 1
                continue
            repeat = 1
            kind = self._keyword_kind(raw)
            out.append(Token(kind or "word", raw))
        return out
