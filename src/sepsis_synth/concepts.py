"""Lightweight rule-based concept extraction with negation and history (NegEx-style).

**Scope and limits (read before use).** This is a teaching tool for synthetic notes:

* Concepts: ``fever``, ``infection_concern``, ``respiratory``, ``cardiovascular``,
  ``altered_mental_status``, ``general_deterioration``. They are *mentions of
  concerns or findings in text*, **not** confirmed diagnoses.
* Matching uses a fixed lexicon (longest match first, case-insensitive, whole words).
  It misses synonyms outside the lexicon and most misspellings ("fevre"), and it has
  no understanding of grammar.
* Status:
  - **negated**: a negation cue (``no``, ``not``, ``denies``, ``without``, ``nil``,
    ``non``, ``negative for``…) appears up to ``window`` tokens before the mention in
    its scope, or a post-cue (``absent``, ``ruled out``) follows it. ``afebrile`` and
    ``non-febrile`` are negated fever. Negation wins over history ("no history of
    fever" is negated). Pseudo-negations ("not quite right", "no new concerns") are
    ignored.
  - **historical**: a history cue (``history of``, ``hx``, ``previous``, ``known``,
    ``prior``) before the mention, or a post-cue (``now resolved``, ``last week``,
    ``on last admission``, ``in the past``) after it.
  - otherwise **affirmed**.
* Clauses end at ``.``, ``;``, ``!``, ``?`` and the word ``but``. Within a clause the
  scope of a cue also stops at a comma.

Expected failure cases are double negation, long-distance negation, comma lists that
share one cue ("denies fever, chest pain" negates only fever), hedging ("possible",
"query", "to exclude") treated as affirmed, uncertainty, and misspelt or new terms.
Because the synthetic generator and this lexicon were written together, the
evaluation mainly tests the negation and history logic, not lexicon coverage.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from sepsis_synth.text_generator import CONCEPTS, DEFAULT_VOCABULARY, HISTORICAL, NEGATABLE
from sepsis_synth.text_preprocessing import normalize, to_text

STATUSES = ("affirmed", "negated", "historical")

_EXTRA_TERMS: dict[str, list[str]] = {
    "fever": ["pyrexia", "temperature spikes", "temp spikes", "temp up", "high temp"],
    "infection_concern": ["signs of infection", "infection"],
    "respiratory": ["cough", "breathing fast", "rr up", "sob"],
    "cardiovascular": ["hr raised", "low bp"],
    "altered_mental_status": ["confusion", "drowsiness"],
    "general_deterioration": ["lactate raised"],
}


def _build_lexicon() -> list[tuple[str, str]]:
    terms: set[tuple[str, str]] = set()
    for concept, pairs in DEFAULT_VOCABULARY.items():
        for plain, abbrev in pairs:
            terms.add((plain.lower(), concept))
            if abbrev:
                terms.add((abbrev.lower(), concept))
    for concept, pairs in NEGATABLE.items():
        for plain, abbrev in pairs:
            terms.add((plain.lower(), concept))
            if abbrev:
                terms.add((abbrev.lower(), concept))
    for concept, words in HISTORICAL.items():
        terms.update((w.lower(), concept) for w in words)
    for concept, words in _EXTRA_TERMS.items():
        terms.update((w.lower(), concept) for w in words)
    # Longest first so "possible chest infection" wins over "infection".
    return sorted(terms, key=lambda x: (-len(x[0]), x[0]))


LEXICON = _build_lexicon()
NEGATED_LEXEMES = {
    "afebrile": "fever",
    "apyrexial": "fever",
    "non-febrile": "fever",
    "non febrile": "fever",
}
#: Phrases that contain a negation word but do not negate a finding (NegEx "pseudo-triggers").
PSEUDO_NEGATIONS = ["not quite right", "no new concerns", "not sure", "no change", "not only"]
NEG_PRE = [
    "no",
    "not",
    "denies",
    "denied",
    "without",
    "nil",
    "negative for",
    "not reporting",
    "no evidence of",
    "free of",
    "no new",
    "non",
]
NEG_POST = ["absent", "ruled out", "not present", "not seen"]
HIST_PRE = [
    "history of",
    "hx of",
    "hx",
    "h/o",
    "previous",
    "known",
    "prior",
    "past history of",
]
HIST_POST = [
    "now resolved",
    "resolved",
    "last week",
    "on last admission",
    "in the past",
    "previously",
]
_CLAUSE_SPLIT = re.compile(r"[.;!?]|\bbut\b")


@dataclass(frozen=True)
class Mention:
    concept: str
    status: str
    text: str
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_cue(text: str, cues: Sequence[str], at_end: bool) -> bool:
    for cue in cues:
        pat = rf"\b{re.escape(cue)}\b"
        if at_end and re.search(pat + r"\s*$", text):
            return True
        if not at_end and re.match(r"^\s*" + pat, text):
            return True
    return False


def extract_concepts(text: Any, window: int = 5) -> list[Mention]:
    """Concept mentions in ``text`` with affirmed / negated / historical status."""
    if window < 1:
        raise ValueError("window must be >= 1")
    norm = normalize(to_text(text))
    if not norm:
        return []
    mentions: list[Mention] = []
    # Clause boundaries as offsets.
    bounds = [0] + [m.end() for m in _CLAUSE_SPLIT.finditer(norm)] + [len(norm)]
    for a, b in itertools.pairwise(bounds):
        clause = norm[a:b]
        taken = [False] * len(clause)
        found: list[tuple[int, int, str, str | None]] = []
        for lexeme, concept in NEGATED_LEXEMES.items():
            for m in re.finditer(rf"\b{re.escape(lexeme)}\b", clause):
                if not any(taken[m.start() : m.end()]):
                    taken[m.start() : m.end()] = [True] * (m.end() - m.start())
                    found.append((m.start(), m.end(), concept, "negated"))
        for term, concept in LEXICON:
            for m in re.finditer(rf"(?<![\w/-]){re.escape(term)}(?![\w/-])", clause):
                if any(taken[m.start() : m.end()]):
                    continue
                taken[m.start() : m.end()] = [True] * (m.end() - m.start())
                found.append((m.start(), m.end(), concept, None))
        for s, e, concept, forced in sorted(found):
            status = forced or _status(clause, s, e, window)
            mentions.append(Mention(concept, status, clause[s:e].strip(), a + s, a + e))
    return mentions


def _status(clause: str, s: int, e: int, window: int) -> str:
    """Status of the mention at ``clause[s:e]``.

    Scope: the look-back is cut at the nearest preceding comma (each list item needs its
    own cue), pseudo-negations are removed, then at most ``window`` tokens are searched.
    Negation is checked before history, so "no history of fever" is negated. The
    look-ahead (4 tokens) stops at the next comma.
    """
    before = clause[:s].rsplit(",", 1)[-1]
    for pseudo in PSEUDO_NEGATIONS:
        before = re.sub(rf"\b{re.escape(pseudo)}\b", " ", before)
    words = before.split()[-window:]
    after = " ".join(clause[e:].split(",", 1)[0].split()[:4])
    tails = [" ".join(words[i:]) for i in range(len(words))]
    if any(_has_cue(tail, NEG_PRE, at_end=False) for tail in tails):
        return "negated"
    if _has_cue(after, NEG_POST, at_end=False):
        return "negated"
    if any(_has_cue(tail, HIST_PRE, at_end=False) for tail in tails):
        return "historical"
    if re.search(r"\b(" + "|".join(map(re.escape, HIST_POST)) + r")\b", after):
        return "historical"
    return "affirmed"


def evaluate_extraction(
    predicted: Iterable[Sequence[Mention]], gold: Iterable[Sequence[tuple[str, str]]]
) -> dict[str, Any]:
    """Micro precision/recall/F1 over (concept, status) pairs, per note as multisets.

    Also reports per-status and per-concept scores, and how often a correctly found
    concept got the wrong status.
    """
    tp = fp = fn = 0
    by_status = {s: [0, 0, 0] for s in STATUSES}
    by_concept = {c: [0, 0, 0] for c in CONCEPTS}
    status_errors = Counter()
    n = 0
    for pred, g in zip(predicted, gold, strict=True):
        n += 1
        p = Counter((m.concept, m.status) for m in pred)
        gc = Counter((c, s) for c, s in g)
        inter = p & gc
        tp += sum(inter.values())
        fp += sum((p - gc).values())
        fn += sum((gc - p).values())
        for (c, s), k in inter.items():
            by_status[s][0] += k
            by_concept[c][0] += k
        for (c, s), k in (p - gc).items():
            by_status[s][1] += k
            by_concept[c][1] += k
        for (c, s), k in (gc - p).items():
            by_status[s][2] += k
            by_concept[c][2] += k
        # Same concept found, different status.
        pc = Counter(c for c, _ in (p - gc).elements())
        gcc = Counter(c for c, _ in (gc - p).elements())
        for c in pc & gcc:
            wrong = [
                (s1, s2) for (c1, s1) in (p - gc) if c1 == c for (c2, s2) in (gc - p) if c2 == c
            ]
            for s1, s2 in wrong[:1]:
                status_errors[f"gold {s2} -> predicted {s1}"] += 1

    def prf(t: int, f_p: int, f_n: int) -> dict[str, float | int | None]:
        prec = t / (t + f_p) if t + f_p else None
        rec = t / (t + f_n) if t + f_n else None
        f1 = 2 * t / (2 * t + f_p + f_n) if t + f_p + f_n else None
        return {"precision": prec, "recall": rec, "f1": f1, "support": t + f_n}

    return {
        "n_notes": n,
        "micro": prf(tp, fp, fn),
        "by_status": {s: prf(*v) for s, v in by_status.items()},
        "by_concept": {c: prf(*v) for c, v in by_concept.items()},
        "status_confusions": dict(status_errors.most_common()),
    }
