"""Text preprocessing for synthetic clinical notes (Phase 5). No external corpora.

Stages (see :func:`preprocess_stages` for a worked example):

1. **Missing/empty handling**: ``None``, NaN and non-strings become ``""``.
2. **Normalisation**: Unicode NFKC, optional lowercasing, unified dashes and quotes.
3. **Whitespace normalisation**: runs of whitespace collapse to one space.
4. **Tokenisation**: words, numbers with decimals (``38.5``) and slash abbreviations
   (``c/o``). Other punctuation is dropped, but clause boundaries (``.;:!?,``) can be
   kept as ``"."`` tokens so negation scope does not leak across sentences.
5. **Abbreviation expansion** (configurable map, for example ``sob`` -> ``shortness of breath``).
6. **Stop-word removal** with a small built-in English list that **never** removes
   negation and history cues, even with a custom list (``no``, ``not``, ``without``,
   ``denies``, ``history``, ``had`` and so on).
7. **N-grams**: unigrams and bigrams (bigrams do not cross clause boundaries).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "without",
        "denies",
        "denied",
        "deny",
        "negative",
        "nil",
        "none",
        "never",
        "absent",
        "free",
        "nor",
        "neither",
    }
)
HISTORY_WORDS = frozenset(
    {
        "history",
        "had",
        "known",
        "previous",
        "previously",
        "prior",
        "past",
        "resolved",
        "earlier",
        "ago",
    }
)
#: Small built-in stop-word list (no download). Negation and history words are excluded.
STOP_WORDS = (
    frozenset(
        {
            "a",
            "an",
            "the",
            "and",
            "or",
            "of",
            "to",
            "in",
            "on",
            "at",
            "for",
            "with",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "this",
            "that",
            "these",
            "those",
            "it",
            "its",
            "as",
            "by",
            "from",
            "has",
            "have",
            "had",
            "then",
            "than",
            "so",
            "very",
            "some",
            "any",
            "per",
            "also",
            "into",
            "there",
            "their",
            "they",
            "he",
            "she",
            "his",
            "her",
            "them",
            "we",
            "our",
            "will",
            "would",
            "can",
            "could",
            "should",
            "may",
            "might",
            "do",
            "does",
            "did",
            "which",
            "who",
            "while",
            "over",
            "about",
            "after",
            "before",
            "during",
            "until",
            "again",
            "still",
        }
    )
    - NEGATION_WORDS
    - HISTORY_WORDS
)

DEFAULT_ABBREVIATIONS: dict[str, str] = {
    "pt": "patient",
    "pts": "patients",
    "c/o": "complains of",
    "hx": "history",
    "h/o": "history of",
    "sob": "shortness of breath",
    "temp": "temperature",
    "hr": "heart rate",
    "bp": "blood pressure",
    "rr": "respiratory rate",
    "sats": "saturations",
    "spo2": "oxygen saturation",
    "o2": "oxygen",
    "abx": "antibiotics",
    "obs": "observations",
    "wbc": "white cell count",
    "gcs": "glasgow coma scale",
    "loc": "level of consciousness",
    "uo": "urine output",
    "iv": "intravenous",
    "nad": "no acute distress",
    "w/o": "without",
    "yest": "yesterday",
    "ams": "altered mental status",
}

_TOKEN_RE = re.compile(r"[a-z]+/[a-z0-9]+|\d+(?:\.\d+)?|[a-z][a-z0-9']*|[.;:!?,]", re.IGNORECASE)
_BOUNDARY = frozenset(".;:!?,")
BOUNDARY_TOKEN = "."


@dataclass(frozen=True)
class TextPreprocessConfig:
    """Options for :class:`TextPreprocessor`.

    ``abbreviations=None`` means the built-in map; pass ``{}`` to disable expansion.
    """

    lowercase: bool = True
    expand_abbreviations: bool = True
    abbreviations: Mapping[str, str] | None = None
    remove_stopwords: bool = True
    stopwords: frozenset[str] = STOP_WORDS
    keep_boundaries: bool = False
    keep_numbers: bool = True
    min_token_length: int = 1
    extra_stopwords: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.min_token_length < 1:
            raise ValueError("min_token_length must be >= 1")
        clash = NEGATION_WORDS.intersection(self.extra_stopwords)
        if clash:
            raise ValueError(f"negation words cannot be stop words: {sorted(clash)}")

    @property
    def abbreviation_map(self) -> dict[str, str]:
        return dict(DEFAULT_ABBREVIATIONS if self.abbreviations is None else self.abbreviations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lowercase": self.lowercase,
            "expand_abbreviations": self.expand_abbreviations,
            "abbreviations": "default" if self.abbreviations is None else dict(self.abbreviations),
            "remove_stopwords": self.remove_stopwords,
            "keep_boundaries": self.keep_boundaries,
            "keep_numbers": self.keep_numbers,
            "min_token_length": self.min_token_length,
            "extra_stopwords": list(self.extra_stopwords),
        }


def to_text(value: Any) -> str:
    """Missing values (None, NaN, non-strings other than numbers) become ``""``."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, int | float):
        return str(value)
    return ""


def normalize(text: Any, lowercase: bool = True) -> str:
    s = unicodedata.normalize("NFKC", to_text(text))
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    if lowercase:
        s = s.lower()
    return re.sub(r"\s+", " ", s).strip()


def tokenize(text: str) -> list[str]:
    """Raw tokens (including clause-boundary punctuation as ``"."``)."""
    return [BOUNDARY_TOKEN if t in _BOUNDARY else t for t in _TOKEN_RE.findall(text)]


def ngrams(tokens: Sequence[str], n: int) -> list[str]:
    """Space-joined n-grams that do not span a clause boundary token."""
    if n < 1:
        raise ValueError("n must be >= 1")
    out = []
    for i in range(len(tokens) - n + 1):
        window = tokens[i : i + n]
        if BOUNDARY_TOKEN not in window:
            out.append(" ".join(window))
    return out


class TextPreprocessor:
    """Picklable callable: text -> tokens. Use as a CountVectorizer ``analyzer`` via
    :class:`NgramAnalyzer`."""

    def __init__(self, config: TextPreprocessConfig | None = None) -> None:
        self.config = config or TextPreprocessConfig()
        self._abbrev = self.config.abbreviation_map
        self._stop = (self.config.stopwords | frozenset(self.config.extra_stopwords)) - (
            NEGATION_WORDS | HISTORY_WORDS
        )

    def stages(self, text: Any) -> dict[str, Any]:
        cfg = self.config
        raw = to_text(text)
        norm = normalize(raw, cfg.lowercase)
        toks = tokenize(norm)
        if cfg.expand_abbreviations:
            expanded: list[str] = []
            for t in toks:
                key = t.lower()
                expanded.extend(self._abbrev[key].split() if key in self._abbrev else [t])
        else:
            expanded = list(toks)
        kept = [
            t
            for t in expanded
            if (t == BOUNDARY_TOKEN and cfg.keep_boundaries)
            or (
                t != BOUNDARY_TOKEN
                and len(t) >= cfg.min_token_length
                and (cfg.keep_numbers or not t[0].isdigit())
                and not (cfg.remove_stopwords and t.lower() in self._stop)
            )
        ]
        # Collapse repeated/leading/trailing boundaries.
        final: list[str] = []
        for t in kept:
            if t == BOUNDARY_TOKEN and (not final or final[-1] == BOUNDARY_TOKEN):
                continue
            final.append(t)
        while final and final[-1] == BOUNDARY_TOKEN:
            final.pop()
        return {
            "raw": raw,
            "normalized": norm,
            "tokens": toks,
            "expanded": expanded,
            "final": final,
        }

    def __call__(self, text: Any) -> list[str]:
        return self.stages(text)["final"]


class NgramAnalyzer:
    """Picklable CountVectorizer/TfidfVectorizer ``analyzer``: preprocessed n-grams.

    Bigrams are formed before boundary tokens are dropped, so they never cross clauses.
    """

    def __init__(
        self, ngram_range: tuple[int, int] = (1, 1), config: TextPreprocessConfig | None = None
    ) -> None:
        lo, hi = ngram_range
        if not 1 <= lo <= hi:
            raise ValueError("ngram_range must satisfy 1 <= low <= high")
        self.ngram_range = (lo, hi)
        base = config or TextPreprocessConfig()
        self.config = TextPreprocessConfig(**{**base.__dict__, "keep_boundaries": True})
        self._pre = TextPreprocessor(self.config)

    def __call__(self, text: Any) -> list[str]:
        toks = self._pre(text)
        out: list[str] = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            out.extend(ngrams(toks, n))
        return out


def preprocess_stages(text: Any, config: TextPreprocessConfig | None = None) -> dict[str, Any]:
    """Every stage for one text, plus its unigrams and bigrams (for documentation/CLI)."""
    pre = TextPreprocessor(config)
    st = pre.stages(text)
    bounded = TextPreprocessor(
        TextPreprocessConfig(**{**pre.config.__dict__, "keep_boundaries": True})
    )(text)
    return {**st, "unigrams": ngrams(bounded, 1), "bigrams": ngrams(bounded, 2)}


def vocabulary_analysis(
    texts: Iterable[Any], config: TextPreprocessConfig | None = None, top: int = 20
) -> dict[str, Any]:
    """Corpus statistics after preprocessing."""
    pre = TextPreprocessor(config)
    uni: Counter[str] = Counter()
    bi: Counter[str] = Counter()
    lengths = []
    n_empty = 0
    analyzer2 = NgramAnalyzer((2, 2), config)
    n_docs = 0
    for t in texts:
        n_docs += 1
        toks = pre(t)
        if not toks:
            n_empty += 1
        lengths.append(len(toks))
        uni.update(toks)
        bi.update(analyzer2(t))
    total = sum(uni.values())
    return {
        "n_documents": n_docs,
        "n_empty_documents": n_empty,
        "n_tokens": total,
        "vocabulary_size": len(uni),
        "n_bigram_types": len(bi),
        "hapax_fraction": (sum(1 for c in uni.values() if c == 1) / len(uni)) if uni else None,
        "mean_tokens_per_document": (total / n_docs) if n_docs else None,
        "top_unigrams": uni.most_common(top),
        "top_bigrams": bi.most_common(top),
        "token_length_quantiles": _quantiles(lengths),
    }


def _quantiles(values: Sequence[int]) -> dict[str, float] | None:
    if not values:
        return None
    s = sorted(values)

    def q(p: float) -> float:
        return float(s[min(len(s) - 1, round(p * (len(s) - 1)))])

    return {
        "min": float(s[0]),
        "p25": q(0.25),
        "median": q(0.5),
        "p75": q(0.75),
        "max": float(s[-1]),
    }
