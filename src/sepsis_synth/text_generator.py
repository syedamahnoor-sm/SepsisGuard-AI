"""Original synthetic clinical-style notes (Phase 5). Entirely fictional, no real records.

Two generators:

* :func:`generate_text_dataset` produces standalone labelled examples for a text
  classification task. The labels are **note categories**, not diagnoses:

  ==========================  =====================================================
  ``routine``                 routine or stable observations, including negated and
                              historical symptom mentions
  ``infection_concern``       the note voices concern about fever or infection
  ``non_infectious_concern``  deterioration attributed to a non-infectious context
                              (bleeding, dehydration, cardiac, medication and so on)
  ==========================  =====================================================

  Every note comes from a named **template family** (sentence structure) so that
  evaluation can hold whole families out. Each family uses its own seeded subset of
  synonyms, so held-out families also bring vocabulary the model has never seen. The
  generator records the gold concept mentions (affirmed, negated or historical) and
  flags for negation, history, ambiguity, abbreviations and misspellings, for error
  analysis and concept-extraction evaluation. Vocabulary deliberately overlaps between
  classes: "no fever" in routine notes, tachycardia in both concern classes, and a
  history of pneumonia in non-infectious notes.

* :func:`generate_patient_notes` writes time-aligned notes for synthetic observations.
  A note at time *t* is built **only** from that patient's observed values at or before
  *t*. It never sees ``risk_label``, onset times or patient metadata (the function does
  not accept them and drops the label column). Notes are noisy (findings omitted or
  added subjectively) and often missing. Because they are derived from the same
  measurements, they are **not independent clinical evidence**.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sepsis_synth.config import (
    HEART_RATE,
    LABEL,
    LACTATE,
    PATIENT_ID,
    RESP_RATE,
    SBP,
    SPO2,
    TEMPERATURE,
    TIMESTAMP,
)

NOTE_CATEGORIES = ("routine", "infection_concern", "non_infectious_concern")
CONCEPTS = (
    "fever",
    "infection_concern",
    "respiratory",
    "cardiovascular",
    "altered_mental_status",
    "general_deterioration",
)
STATUSES = ("affirmed", "negated", "historical")

#: Concept vocabulary: plain phrase plus an optional abbreviated variant (same index).
DEFAULT_VOCABULARY: dict[str, list[tuple[str, str | None]]] = {
    "fever": [
        ("fever", None),
        ("febrile", None),
        ("pyrexial", None),
        ("temperature spike", "temp spike"),
        ("high temperature", "high temp"),
        ("raised temperature", "raised temp"),
        ("feeling hot and sweaty", None),
    ],
    "infection_concern": [
        ("suspected infection", None),
        ("possible chest infection", None),
        ("wound looks infected", None),
        ("cloudy offensive urine", None),
        ("rigors", None),
        ("possible sepsis screen positive", None),
        ("cellulitis spreading", None),
        ("cultures sent", None),
    ],
    "respiratory": [
        ("shortness of breath", "SOB"),
        ("increased work of breathing", "incr WOB"),
        ("productive cough", None),
        ("low oxygen saturations", "low sats"),
        ("tachypnoeic", None),
        ("increased oxygen requirement", "incr O2 req"),
        ("wheeze", None),
    ],
    "cardiovascular": [
        ("hypotensive", "low BP"),
        ("tachycardic", "HR raised"),
        ("palpitations", None),
        ("chest pain", None),
        ("cool peripheries", None),
        ("poor urine output", "low UO"),
        ("dizzy on standing", None),
    ],
    "altered_mental_status": [
        ("new confusion", None),
        ("confused", None),
        ("drowsy", None),
        ("agitated", None),
        ("GCS dropped", None),
        ("disorientated", None),
        ("hard to rouse", None),
    ],
    "general_deterioration": [
        ("looks unwell", None),
        ("deteriorating", None),
        ("more lethargic", None),
        ("not their usual self", None),
        ("family concerned", None),
        ("off legs today", None),
    ],
}
NEGATABLE = {
    "fever": [("fever", None), ("temperature spikes", "temp spikes"), ("pyrexia", None)],
    "respiratory": [("cough", None), ("shortness of breath", "SOB"), ("wheeze", None)],
    "cardiovascular": [("chest pain", None), ("palpitations", None)],
    "altered_mental_status": [("confusion", None), ("drowsiness", None)],
    "infection_concern": [("rigors", None), ("signs of infection", None)],
}
HISTORICAL = {
    "fever": ["fever", "temperature spikes"],
    "infection_concern": ["pneumonia", "urinary infection", "wound infection", "chest infection"],
    "respiratory": ["shortness of breath", "wheeze"],
    "cardiovascular": ["chest pain", "palpitations"],
    "altered_mental_status": ["confusion"],
}
NON_INFECTIOUS_CONTEXT = [
    "after a fall",
    "with post-op bleeding",
    "after missed medication",
    "likely dehydration",
    "with known heart failure",
    "after a hypoglycaemic episode",
    "after a hypoglycemic episode",
    "with fluid losses from stoma",
    "possibly medication related",
    "after large GI bleed",
]
INFECTION_SOURCE = ["chest", "urine", "wound", "line site", "abdomen", "cellulitis"]
STABLE = [
    "comfortable",
    "settled",
    "stable",
    "alert and orientated",
    "eating and drinking well",
    "mobilising independently",
    "no acute distress",
]
OBS_NORMAL = [
    "obs within normal limits",
    "observations stable",
    "NEWS score 0",
    "vital signs unremarkable",
    "BP and HR stable",
    "sats fine on room air",
]
VAGUE = [
    "feels a bit off",
    "not quite right",
    "tired today",
    "quieter than usual",
    "says they feel unwell",
    "reduced appetite",
]
PLAN_ROUTINE = [
    "continue current plan",
    "for discharge planning",
    "routine obs",
    "review tomorrow",
    "continue to monitor",
]
PLAN_INFECT = [
    "blood cultures and antibiotics started",
    "abx started, sepsis pathway",
    "cultures taken, start antibiotics",
    "send urine and sputum samples",
    "IV antibiotics as per guidance",
    "repeat lactate and review",
]
PLAN_NONINF = [
    "fluids given, recheck in 1 hour",
    "medical review requested",
    "bloods incl Hb sent",
    "ECG done, cardiology review",
    "hold antihypertensives",
    "glucose checked and treated",
    "transfusion considered",
]
PLAN_VAGUE = ["will keep an eye", "review if worse", "monitor closely", "recheck later"]
# Cross-class plan phrases (used with probability ``cross_class_prob``): realistic overlap
# such as antibiotics in a routine note or cultures in a non-infectious note.
PLAN_CROSS = {
    "plan_r": [
        "continue oral antibiotics",
        "complete course of antibiotics",
        "bloods incl Hb sent",
        "ECG done, nothing new",
    ],
    "plan_i": [
        "fluids given, recheck in 1 hour",
        "medical review requested",
        "continue to monitor",
        "ECG done, cardiology review",
    ],
    "plan_n": [
        "septic screen not needed",
        "repeat lactate and review",
        "continue current plan",
        "antibiotics stopped, not infective",
    ],
}
SHARED_CONTEXT = ["on the ward", "since this morning", "per nursing staff", "overnight"]
FILLER = [
    "Family visited.",
    "Plan discussed with team.",
    "IV access in situ.",
    "Pain controlled.",
    "Pressure areas intact.",
    "Slept overnight.",
    "Medications given as charted.",
    "Bloods pending.",
]
SUBJECT = [("Patient", "Pt"), ("The patient", "Pt"), ("Patient seen,", None)]
TIME_PHRASE = ["Overnight,", "This morning", "On review,", "Since handover", "At 14:00"]

MISSPELLINGS = {
    "temperature": "temprature",
    "fever": "fevre",
    "confused": "confussed",
    "breathless": "breathles",
    "tachycardic": "tachycardiac",
    "hypotensive": "hypotensve",
    "antibiotics": "anitbiotics",
    "infection": "infecton",
    "lethargic": "lethargik",
    "observations": "observatons",
    "dehydration": "dehyrdation",
    "unwell": "unwel",
}

# --- template families ------------------------------------------------------------------
# Each family: (category, template, ambiguous?). Slots: {subject} {time} {stable} {obs}
# {plan_r} {plan_i} {plan_n} {plan_v} {vague} {neg} {neg_fever} {hist} {fever} {inf}
# {resp} {cardio} {ams} {gen} {ctx} {source}.
FAMILIES: dict[str, tuple[str, str, bool]] = {
    "R1": ("routine", "{subject} {stable}. {obs}. {plan_r}.", False),
    "R2": ("routine", "Routine check: {obs}; {neg}.", False),
    "R3": ("routine", "{subject} {stable}. {hist}. No new concerns.", False),
    "R4": ("routine", "Reviewed on ward round, {stable}, {plan_r}. {neg}.", False),
    "R5": ("routine", "{time} {stable} and {obs}. {hist}.", False),
    "R6": ("routine", "{subject} {vague}. {plan_v}.", True),
    "R7": ("routine", "{time} {hist}; {neg}. {plan_r}.", False),
    "R8": ("routine", "Post-op day 2, {stable}, {obs}. {plan_r}.", False),
    "R9": ("routine", "Seen by team. {neg_fever}, {stable}. {hist}.", False),
    "I1": ("infection_concern", "{subject} {fever} with {inf}. {plan_i}.", False),
    "I2": ("infection_concern", "Concern re {source} source: {fever}, {resp}. {plan_i}.", False),
    "I3": ("infection_concern", "{time} {fever}; {neg}. {plan_i}.", False),
    "I4": (
        "infection_concern",
        "{subject} {resp} and {fever}, query {source} source. {inf}.",
        False,
    ),
    "I5": ("infection_concern", "{inf}, {fever}. Also {cardio}. {plan_i}.", False),
    "I6": ("infection_concern", "{subject} {vague}, {gen}. {plan_v}.", True),
    "I7": ("infection_concern", "{time} {ams} and {fever}, {inf}. {plan_i}.", False),
    "I8": (
        "infection_concern",
        "Sepsis screen: {fever}, {cardio}; {source} source suspected.",
        False,
    ),
    "I9": ("infection_concern", "{subject} {fever}. {obs} otherwise. {plan_i}.", False),
    "N1": ("non_infectious_concern", "{subject} {cardio} {ctx}. {plan_n}.", False),
    "N2": ("non_infectious_concern", "{ams} {ctx}; {neg_fever}. {plan_n}.", False),
    "N3": ("non_infectious_concern", "{time} {cardio} and {ams} {ctx}. {plan_n}.", False),
    "N4": ("non_infectious_concern", "{subject} {gen} {ctx}. {hist}. {plan_n}.", False),
    "N5": ("non_infectious_concern", "Fluid balance negative, {cardio}. {neg}. {plan_n}.", False),
    "N6": ("non_infectious_concern", "{subject} {vague}, {gen}. {plan_v}.", True),
    "N7": ("non_infectious_concern", "{subject} {resp} {ctx}; {neg_fever}. {plan_n}.", False),
    "N8": (
        "non_infectious_concern",
        "{time} {fever} during transfusion, likely reaction, {cardio}. {plan_n}.",
        False,
    ),
    "N9": ("non_infectious_concern", "{subject} {ams} {ctx}. {obs} otherwise. {plan_n}.", False),
}


@dataclass(frozen=True)
class TextGeneratorConfig:
    """Standalone note dataset settings.

    Attributes:
        n_notes: Number of notes.
        class_weights: Category proportions (imbalanced by default).
        ambiguous_fraction: Probability, within a class, of using its ambiguous family.
        cross_class_prob: Probability that a class-indicative slot (plan, context) uses
            shared or opposing wording instead.
        abbreviation_prob: Probability of an abbreviated variant where one exists, and
            of ``patient -> pt`` / ``temperature -> temp`` style shortening.
        misspelling_prob: Per eligible word probability of a spelling variant.
        max_extra_sentences: Up to this many neutral filler sentences (note length).
        family_vocab_fraction: Share of each synonym pool a family may use.
        vocabulary: Optional overrides of :data:`DEFAULT_VOCABULARY` entries.
        families: Template families to use (default: all).
    """

    n_notes: int = 3000
    seed: int = 42
    class_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "routine": 0.5,
            "infection_concern": 0.3,
            "non_infectious_concern": 0.2,
        }
    )
    ambiguous_fraction: float = 0.12
    abbreviation_prob: float = 0.3
    misspelling_prob: float = 0.04
    max_extra_sentences: int = 2
    family_vocab_fraction: float = 0.7
    cross_class_prob: float = 0.2
    vocabulary: Mapping[str, list[tuple[str, str | None]]] | None = None
    families: tuple[str, ...] = tuple(FAMILIES)

    def __post_init__(self) -> None:
        if self.n_notes < 1:
            raise ValueError("n_notes must be >= 1")
        if set(self.class_weights) != set(NOTE_CATEGORIES):
            raise ValueError(f"class_weights must have exactly the keys {NOTE_CATEGORIES}")
        if any(w < 0 for w in self.class_weights.values()) or sum(self.class_weights.values()) <= 0:
            raise ValueError("class_weights must be non-negative with a positive sum")
        for name in (
            "ambiguous_fraction",
            "abbreviation_prob",
            "misspelling_prob",
            "cross_class_prob",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0 < self.family_vocab_fraction <= 1:
            raise ValueError("family_vocab_fraction must be in (0, 1]")
        if self.max_extra_sentences < 0:
            raise ValueError("max_extra_sentences must be >= 0")
        unknown = set(self.families) - set(FAMILIES)
        if unknown or not self.families:
            raise ValueError(f"unknown template families: {sorted(unknown)}")
        for cat in NOTE_CATEGORIES:
            if self.class_weights[cat] > 0 and not any(
                FAMILIES[f][0] == cat for f in self.families
            ):
                raise ValueError(f"no template family for category {cat!r}")
        if self.vocabulary is not None:
            bad = set(self.vocabulary) - set(DEFAULT_VOCABULARY)
            if bad:
                raise ValueError(f"unknown vocabulary concepts: {sorted(bad)}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_notes": self.n_notes,
            "seed": self.seed,
            "class_weights": dict(self.class_weights),
            "ambiguous_fraction": self.ambiguous_fraction,
            "abbreviation_prob": self.abbreviation_prob,
            "misspelling_prob": self.misspelling_prob,
            "max_extra_sentences": self.max_extra_sentences,
            "family_vocab_fraction": self.family_vocab_fraction,
            "cross_class_prob": self.cross_class_prob,
            "vocabulary_overrides": sorted(self.vocabulary) if self.vocabulary else [],
            "families": list(self.families),
        }


def _stable_seed(*parts: Any) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


class _Renderer:
    def __init__(self, cfg: TextGeneratorConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self.vocab = {**DEFAULT_VOCABULARY, **(cfg.vocabulary or {})}
        self._family_pools: dict[tuple[str, str], list] = {}

    def pool(self, family: str, concept: str) -> list[tuple[str, str | None]]:
        key = (family, concept)
        if key not in self._family_pools:
            items = list(self.vocab[concept])
            # Ambiguous families share the full pool, so their wording carries no label signal.
            frac = 1.0 if FAMILIES[family][2] else self.cfg.family_vocab_fraction
            k = max(1, round(frac * len(items)))
            sub = np.random.default_rng(_stable_seed("family-vocab", family, concept))
            idx = np.sort(sub.choice(len(items), size=k, replace=False))
            self._family_pools[key] = [items[i] for i in idx]
        return self._family_pools[key]

    def pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def variant(self, pair: tuple[str, str | None]) -> tuple[str, bool]:
        plain, abbrev = pair
        if abbrev and self.rng.random() < self.cfg.abbreviation_prob:
            return abbrev, True
        return plain, False

    def concept(self, family: str, concept: str, mentions: list, flags: dict) -> str:
        text, ab = self.variant(self.pick(self.pool(family, concept)))
        flags["abbreviation"] |= ab
        mentions.append((concept, "affirmed"))
        return text

    def negations(self, mentions: list, flags: dict, exclude: tuple[str, ...] = ()) -> str:
        concepts = [c for c in NEGATABLE if c not in exclude]
        n = int(self.rng.integers(1, 3))
        chosen = self.rng.choice(len(concepts), size=n, replace=False)
        parts = []
        for i in chosen:
            c = concepts[int(i)]
            term, ab = self.variant(self.pick(NEGATABLE[c]))
            flags["abbreviation"] |= ab
            form = self.pick(
                ["no {t}", "denies {t}", "{t} absent", "no {t} reported", "without {t}", "not {t}"]
            )
            if form == "not {t}":
                form = "not reporting {t}"
            parts.append(form.format(t=term))
            mentions.append((c, "negated"))
        flags["negation"] = True
        return ", ".join(parts)

    def history(self, mentions: list, flags: dict) -> str:
        c = self.pick(list(HISTORICAL))
        term = self.pick(HISTORICAL[c])
        form = self.pick(
            [
                "history of {t}",
                "hx of {t}",
                "previous {t}",
                "{t} last week, now resolved",
                "known {t} in the past",
                "had {t} on last admission",
            ]
        )
        if form.startswith("hx"):
            flags["abbreviation"] = True
        mentions.append((c, "historical"))
        flags["history"] = True
        return form.format(t=term)

    def neg_fever(self, mentions: list, flags: dict) -> str:
        mentions.append(("fever", "negated"))
        flags["negation"] = True
        return self.pick(["no fever", "afebrile", "temp normal, no fever", "denies fever"])


def _render(family: str, r: _Renderer) -> tuple[str, list[tuple[str, str]], dict[str, bool]]:
    _, template, ambiguous = FAMILIES[family]
    mentions: list[tuple[str, str]] = []
    flags = {
        "negation": False,
        "history": False,
        "abbreviation": False,
        "misspelling": False,
        "ambiguous": ambiguous,
    }
    subj, ab = r.variant(r.pick(SUBJECT))
    flags["abbreviation"] |= ab
    exclude = ("fever", "infection_concern") if FAMILIES[family][0] == "infection_concern" else ()
    slots = {
        "subject": subj,
        "time": r.pick(TIME_PHRASE),
        "stable": r.pick(STABLE),
        "obs": r.pick(OBS_NORMAL),
        "plan_r": r.pick(PLAN_ROUTINE),
        "plan_i": r.pick(PLAN_INFECT),
        "plan_n": r.pick(PLAN_NONINF),
        "plan_v": r.pick(PLAN_VAGUE),
        "vague": r.pick(VAGUE),
        "ctx": r.pick(NON_INFECTIOUS_CONTEXT),
        "source": r.pick(INFECTION_SOURCE),
    }
    # Class-indicative slots sometimes use shared or opposing phrasing.
    p = r.cfg.cross_class_prob
    for slot in ("plan_r", "plan_i", "plan_n"):
        if r.rng.random() < p:
            slots[slot] = r.pick(PLAN_CROSS[slot])
    if r.rng.random() < p:
        slots["ctx"] = r.pick(SHARED_CONTEXT)
    needed = {
        s
        for s in ("neg", "neg_fever", "hist", "fever", "inf", "resp", "cardio", "ams", "gen")
        if "{" + s + "}" in template
    }
    concept_slot = {
        "fever": "fever",
        "inf": "infection_concern",
        "resp": "respiratory",
        "cardio": "cardiovascular",
        "ams": "altered_mental_status",
        "gen": "general_deterioration",
    }
    # Fill slots in template order so mention order follows the text.
    for name in re.findall(r"\{(\w+)\}", template):
        if name not in needed or name in slots:
            continue
        if name == "neg":
            slots[name] = r.negations(mentions, flags, exclude)
        elif name == "neg_fever":
            slots[name] = r.neg_fever(mentions, flags)
        elif name == "hist":
            slots[name] = r.history(mentions, flags)
        else:
            slots[name] = r.concept(family, concept_slot[name], mentions, flags)
    text = template.format(**slots)
    text = text[0].upper() + text[1:]
    for _ in range(int(r.rng.integers(0, r.cfg.max_extra_sentences + 1))):
        text += " " + r.pick(FILLER)
    # Shortening and misspellings (word level, case-insensitive match on lowercase words).
    words = text.split(" ")
    for i, w in enumerate(words):
        core = w.strip(".,;:").lower()
        if core in MISSPELLINGS and r.rng.random() < r.cfg.misspelling_prob:
            words[i] = w.lower().replace(core, MISSPELLINGS[core])
            flags["misspelling"] = True
        elif core in ("patient", "temperature") and r.rng.random() < r.cfg.abbreviation_prob / 2:
            words[i] = w.replace(w.strip(".,;:"), "pt" if core == "patient" else "temp")
            flags["abbreviation"] = True
    text = " ".join(words)
    # Capitalise each sentence start.
    text = re.sub(r"(^|[.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text, mentions, flags


def generate_text_dataset(config: TextGeneratorConfig | None = None) -> pd.DataFrame:
    """Standalone labelled notes.

    Columns: ``note_id``, ``text``, ``category`` (label), ``family``, ``ambiguous``,
    ``has_negation``, ``has_history``, ``has_abbreviation``, ``has_misspelling``,
    ``gold_mentions`` (list of ``(concept, status)``), ``n_words``.
    """
    cfg = config or TextGeneratorConfig()
    rng = np.random.default_rng([cfg.seed, 5])
    r = _Renderer(cfg, rng)
    cats = list(NOTE_CATEGORIES)
    w = np.array([cfg.class_weights[c] for c in cats], dtype=float)
    labels = rng.choice(len(cats), size=cfg.n_notes, p=w / w.sum())
    rows = []
    for i, li in enumerate(labels):
        cat = cats[int(li)]
        fams = [f for f in cfg.families if FAMILIES[f][0] == cat]
        amb = [f for f in fams if FAMILIES[f][2]]
        clear = [f for f in fams if not FAMILIES[f][2]] or amb
        fam = r.pick(amb) if amb and rng.random() < cfg.ambiguous_fraction else r.pick(clear)
        text, mentions, flags = _render(fam, r)
        rows.append(
            {
                "note_id": f"NOTE-{i + 1:06d}",
                "text": text,
                "category": cat,
                "family": fam,
                "ambiguous": flags["ambiguous"],
                "has_negation": flags["negation"],
                "has_history": flags["history"],
                "has_abbreviation": flags["abbreviation"],
                "has_misspelling": flags["misspelling"],
                "gold_mentions": mentions,
                "n_words": len(text.split()),
            }
        )
    return pd.DataFrame(rows)


# --- time-aligned notes ------------------------------------------------------------------


@dataclass(frozen=True)
class PatientNoteConfig:
    """Time-aligned note settings.

    Attributes:
        interval_hours: A note opportunity every N hours from a random per-patient offset.
        note_prob: Probability that an opportunity produces a note (else missing).
        lookback_hours: Findings use the last observed value within this many hours.
        omit_prob: Probability that a supported finding is not written down.
        subjective_prob: Probability of an unsupported subjective remark
            ("looks unwell").
        negate_prob: Probability of documenting an absent finding as negated.
    """

    interval_hours: int = 8
    note_prob: float = 0.75
    lookback_hours: int = 6
    omit_prob: float = 0.25
    subjective_prob: float = 0.1
    negate_prob: float = 0.4
    abbreviation_prob: float = 0.3
    seed: int = 42

    def __post_init__(self) -> None:
        if self.interval_hours < 1 or self.lookback_hours < 1:
            raise ValueError("interval_hours and lookback_hours must be >= 1")
        for name in (
            "note_prob",
            "omit_prob",
            "subjective_prob",
            "negate_prob",
            "abbreviation_prob",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


# (column, test on last observed value, concept, affirmed phrase/abbrev, negated phrase)
_FINDINGS: list[tuple[str, Any, str, tuple[str, str | None], str]] = [
    (TEMPERATURE, lambda v: v >= 38.0, "fever", ("febrile", "temp up"), "afebrile"),
    (HEART_RATE, lambda v: v > 105, "cardiovascular", ("tachycardic", "HR raised"), "HR settled"),
    (SBP, lambda v: v < 95, "cardiovascular", ("hypotensive", "low BP"), "BP ok"),
    (
        SPO2,
        lambda v: v < 93,
        "respiratory",
        ("low oxygen saturations", "low sats"),
        "sats ok on air",
    ),
    (RESP_RATE, lambda v: v > 22, "respiratory", ("breathing fast", "RR up"), "breathing settled"),
    (
        LACTATE,
        lambda v: v > 2.0,
        "general_deterioration",
        ("lactate raised", None),
        "lactate normal",
    ),
]


def generate_patient_notes(
    observations: pd.DataFrame, config: PatientNoteConfig | None = None
) -> pd.DataFrame:
    """Notes aligned to observation timestamps, using only past and current values.

    Returns ``patient_id, timestamp, text, n_findings``. A note is stamped at its
    opportunity time ``t`` (first row + offset + k * interval) and exists only if a row
    lies in ``(t - lookback, t]``; it describes the latest value of each signal in that
    window. Randomness is drawn per patient (seeded by the patient id) in a fixed number
    of draws per opportunity, so truncating or changing data after ``t`` never changes,
    adds or removes a note at or before ``t``, even with irregular rows. Notes may be
    stamped up to ``lookback_hours`` after a patient's last row; :func:`align_notes`
    never attaches them to earlier rows.
    """
    cfg = config or PatientNoteConfig()
    needed = [PATIENT_ID, TIMESTAMP] + [f[0] for f in _FINDINGS]
    missing = [c for c in needed if c not in observations]
    if missing:
        raise KeyError(f"missing columns: {missing}")
    obs = observations[needed].sort_values([PATIENT_ID, TIMESTAMP], kind="mergesort")
    assert LABEL not in obs.columns  # the label is never available to note writing
    rows = []
    for pid, g in obs.groupby(PATIENT_ID, sort=True):
        rng = np.random.default_rng([cfg.seed, _stable_seed("notes", pid)])
        offset = int(rng.integers(0, cfg.interval_hours))
        start = g[TIMESTAMP].to_numpy()[0]
        hours = (g[TIMESTAMP] - start) / pd.Timedelta(hours=1)
        k = 0
        while True:
            h = offset + k * cfg.interval_hours
            k += 1
            # Opportunities run until the look-back window can no longer contain a row,
            # so a note's existence depends only on rows in its own window. Notes written
            # after the last row are never attached (align_notes looks backward only).
            if h > hours.iloc[-1] + cfg.lookback_hours:
                break
            draws = rng.random(2 + 3 * len(_FINDINGS))  # fixed count per opportunity
            if draws[0] >= cfg.note_prob:
                continue
            # The note is written at the opportunity time itself and uses only rows in
            # (t - lookback, t]. Whether it exists depends only on that window, so cutting
            # the stay after t never changes or removes it.
            t = start + np.timedelta64(int(h), "h")
            window = g[
                (g[TIMESTAMP] <= t) & (g[TIMESTAMP] > t - np.timedelta64(cfg.lookback_hours, "h"))
            ]
            if window.empty:
                continue
            parts, n_found = [], 0
            for j, (col, test, _concept, (phr, ab), neg) in enumerate(_FINDINGS):
                vals = window[col].dropna()
                if vals.empty:
                    continue
                u_omit, u_ab, u_neg = draws[2 + 3 * j : 5 + 3 * j]
                if test(float(vals.iloc[-1])):
                    if u_omit >= cfg.omit_prob:
                        parts.append(ab if ab and u_ab < cfg.abbreviation_prob else phr)
                        n_found += 1
                elif u_neg < cfg.negate_prob:
                    parts.append(neg)
            if draws[1] < cfg.subjective_prob:
                parts.append("looks a bit unwell")
            if n_found == 0 and not parts:
                parts.append("obs stable, comfortable")
            body = ", ".join(parts)
            prefix = "Pt" if draws[1] > 0.5 else "Patient"
            rows.append(
                {
                    PATIENT_ID: pid,
                    TIMESTAMP: t,
                    "text": f"{prefix} reviewed: {body}.",
                    "n_findings": n_found,
                }
            )
    return pd.DataFrame(rows, columns=[PATIENT_ID, TIMESTAMP, "text", "n_findings"])


def align_notes(
    frame: pd.DataFrame,
    notes: pd.DataFrame,
    max_age_hours: float = 8.0,
    *,
    return_note_time: bool = False,
) -> pd.Series | tuple[pd.Series, pd.Series]:
    """For each row of ``frame`` (patient_id, timestamp), the text of the most recent
    note at or before that timestamp and no older than ``max_age_hours``; ``""`` if none.

    Notes are never taken from the future (``direction="backward"``). Works for any index
    (shuffled, duplicated or named); the result has ``frame``'s index and row order. With
    ``return_note_time=True`` the attached note's own timestamp (``NaT`` if none) is also
    returned, so callers can verify ``note_time <= row time``.
    """
    if max_age_hours <= 0:
        raise ValueError("max_age_hours must be > 0")
    n = len(frame)
    left = pd.DataFrame(
        {
            PATIENT_ID: frame[PATIENT_ID].to_numpy(),
            TIMESTAMP: frame[TIMESTAMP].to_numpy(),
            "_row": np.arange(n),
        }
    ).sort_values([TIMESTAMP, PATIENT_ID, "_row"], kind="mergesort")
    if notes.empty:
        text = pd.Series([""] * n, index=frame.index, name="note_text")
        when = pd.Series(pd.NaT, index=frame.index, name="note_time", dtype="datetime64[ns]")
        return (text, when) if return_note_time else text
    right = (
        notes[[PATIENT_ID, TIMESTAMP, "text"]]
        .assign(_note_time=notes[TIMESTAMP])
        .sort_values([TIMESTAMP, PATIENT_ID], kind="mergesort")
    )
    merged = (
        pd.merge_asof(
            left,
            right,
            on=TIMESTAMP,
            by=PATIENT_ID,
            direction="backward",
            tolerance=pd.Timedelta(hours=max_age_hours),
        )
        .set_index("_row")
        .reindex(np.arange(n))
    )
    text = pd.Series(merged["text"].fillna("").to_numpy(), index=frame.index, name="note_text")
    if not return_note_time:
        return text
    when = pd.Series(merged["_note_time"].to_numpy(), index=frame.index, name="note_time")
    return text, when
