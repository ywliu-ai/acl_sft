# -*- coding: utf-8 -*-
"""Discourse-structured presupposition filter (P1 conclusion -> premise).

This is a from-scratch replacement for the earlier support filter.  It follows
the discourse structures used by ``filter/syntactic_patterns.py``:

    P1   [结论], because/since/given that/... [前提]
    P1r  Because [前提], [结论]
    P2   [结论], if [假设]
    P3   [假设], therefore [结论]

The requirement here is directional: the material *after* the connector must
carry a presupposition, and that presupposition must support the material
*before* the connector (the conclusion).  That direction is exactly P1, plus
its cross-sentence variant:

    [结论]. Because [前提].

P1r is excluded because the conclusion follows the connector; P2 is excluded
because ``if`` introduces a condition, not a factive presupposition; P3 is
excluded because ``therefore`` is followed by the conclusion.

Sentence segmentation is deliberately conservative: hard-wrapped lines are
joined first, abbreviations are protected, and long sentences are skipped
rather than cut at arbitrary character offsets.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "finetuning"))
import syntactic_patterns as sp  # noqa: E402

# --------------------------------------------------------------------------- #
# Sentence segmentation
# --------------------------------------------------------------------------- #

HARD_WRAP = re.compile(r"(?<!\r)(?<!\n)\r?\n(?!\r?\n)")
SENTENCE_END = re.compile(r'[.!?\u2026]+["\'\u201d\u2019)\]}]*[—–-]?')
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
ABBREVIATIONS = set(sp.ABBREVIATIONS) | {
    "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc",
    "e.g", "i.e", "no", "inc", "ltd", "co", "u.s", "u.k", "a.m", "p.m",
    "fig", "al", "rev", "gen", "col", "capt", "lt", "sgt",
}
MAX_SENTENCE_CHARS = 2000


def join_hard_wrapped_lines(text: str) -> str:
    """Replace single newlines by equal-length spaces (offset preserving)."""
    return HARD_WRAP.sub(lambda match: " " * len(match.group(0)), text)


def _is_abbreviation_boundary(text: str, punct_start: int) -> bool:
    """True when the period at ``punct_start`` ends an abbreviation/initial."""
    left = text[max(0, punct_start - 30):punct_start + 1]
    match = re.search(r"([A-Za-z][A-Za-z.]*)$", left)
    if not match:
        return False
    raw = match.group(1)
    token = raw.lower().rstrip(".")
    if token in ABBREVIATIONS:
        return True
    if len(token) == 1 and token.isalpha():
        return True
    if re.fullmatch(r"(?:[a-z]\.){2,}[a-z]?", raw.lower()):
        return True
    return False


def complete_sentence_spans(text: str):
    """Return (normalized_text, [(start, end), ...]) with complete sentences.

    Single hard-wrapped newlines are joined.  Boundaries are terminal
    punctuation followed by a likely sentence start, or a blank line.  We skip
    abbreviations and do not split at every newline.
    """
    text = join_hard_wrapped_lines(text)
    n = len(text)
    boundaries: set[int] = set()

    for match in SENTENCE_END.finditer(text):
        punct = match.group(0)
        end = match.end()
        if punct[0] == "." and _is_abbreviation_boundary(text, match.start()):
            continue
        j = end
        while j < n and text[j] in " \t\r\n":
            j += 1
        if j >= n:
            boundaries.add(end)
        elif punct[0] in "?!":
            boundaries.add(end)
        elif text[j] in "\"'“‘([{":
            boundaries.add(end)
        elif text[j].isupper() or text[j].isdigit():
            boundaries.add(end)

    for match in PARAGRAPH_BREAK.finditer(text):
        boundaries.add(match.end())

    spans: list[tuple[int, int]] = []
    start = 0
    for boundary in sorted(boundaries) + [n]:
        if boundary <= start:
            continue
        a, b = start, boundary
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            spans.append((a, b))
        start = boundary
    return text, spans


# --------------------------------------------------------------------------- #
# Connector and clause helpers
# --------------------------------------------------------------------------- #

FACTIVE_CAUSAL = {
    "given that", "seeing that", "seeing as", "in that", "inasmuch as",
    "in as much as", "insofar as", "in so far as", "now that",
    "considering that", "knowing that", "being that",
    "due to the fact that", "owing to the fact that",
    "on account of the fact that", "in view of the fact that",
    "because of the fact that", "since",
}
ASSERTIVE_CAUSAL = {
    "because", "as", "for", "cause", "cos", "cuz", "coz",
    "on the grounds that", "for the reason that", "for the simple reason that",
}
CONNECTORS = FACTIVE_CAUSAL | ASSERTIVE_CAUSAL
DROPPED_CONNECTORS = {"by reason of"}  # prepositional, not a clause connector
# High-precision mode: these forms are too ambiguous in raw Gutenberg prose.
# "in that" is usually prepositional ("in that case/quarter/picture"); "now
# that" is often "now" + complementizer; "for"/"as" are usually prepositional
# or temporal/comparative.  They remain in the lexicon but are not part of the
# main filtered output.
EXCLUDED_CONNECTORS = {
    "now that", "being that", "cause", "cos", "cuz", "coz",
}
# These connectors are valid P1 forms but highly ambiguous in raw prose.  They
# are re-enabled only when they are preceded by a clause boundary and followed
# by a finite clause; see connector_is_valid().
GATED_CAUSAL = {
    "as", "for", "in that", "inasmuch as", "in as much as",
    "insofar as", "in so far as",
}
BOUNDARY_REQUIRED = {"given that", "seeing that", "knowing that", "considering that"}
CONNECTORS = sorted(
    (CONNECTORS - DROPPED_CONNECTORS - EXCLUDED_CONNECTORS),
    key=len,
    reverse=True,
)
CONNECTOR_SET = {connector.lower() for connector in CONNECTORS}

_CONN_ALT = "|".join(re.escape(c).replace(r"\ ", r"\s+") for c in CONNECTORS)
CONNECTOR_RE = re.compile(
    r"(?P<pre>^|[,;:]\s*|[-–—]\s*|\b(?:this|that|it)\s+is\s+"
    r"|\b(?:and|but|so|yet|however|therefore|thus|also|moreover|"
    r"furthermore|nevertheless|still|then)\s+)"
    r"(?P<conn>" + _CONN_ALT + r")\b",
    re.I,
)
# Fallback for the very common "X because Y" form without a comma.
CONNECTOR_ANY_RE = re.compile(r"\b(?P<conn>" + _CONN_ALT + r")\b", re.I)

TEMPORAL_SINCE_RE = re.compile(
    r"^\s*(?:\d{4}|then\b|yesterday\b|last\b|recently\b|childhood\b|birth\b|"
    r"the\s+(?:age|year|day|month|week)\b|the\s+\d{4}s\b|"
    r"(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b|"
    r"(?:years?|months?|weeks?|days?|hours?|decades?|centuries?)\s+ago\b|"
    r"(?:years?|months?|weeks?|days?|hours?|decades?|centuries?)\s+since\b)",
    re.I,
)
FOR_BLOCKER_RE = re.compile(
    r"^(?:example|instance|now|once|sure|all|good|free|the\s+first|"
    r"a\s+(?:while|moment|long|few)|years?|months?|days?|weeks?|hours?|"
    r"minutes?|him|her|them|us|me|you|it)\b",
    re.I,
)
IN_THAT_BLOCKER_RE = re.compile(
    r"^(?:case|way|sense|respect|regard|context|area|field|region|part|"
    r"quarter|direction|place|position|belief|beliefs|country|city|period|"
    r"year|time|instance|matter|situation)\b",
    re.I,
)
AS_PHRASE_BLOCKER_RE = re.compile(
    r"^(?:a\s+(?:result|rule|whole|matter|general|consequence)|"
    r"the\s+(?:saying|case\s+may|result|fact\s+that|time\s+when|"
    r"moment\s+when))\b",
    re.I,
)
DISCOURSE_MARKERS = set(sp.DISCOURSE_MARKERS)
CROSS_SENTENCE_BLOCKED = {
    "now that", "as", "for", "cause", "cos", "cuz", "coz",
    "in that", "inasmuch as", "in as much as", "insofar as", "in so far as",
}
EXTRA_FRAGMENT_END = {
    "ever", "late", "ago", "especially", "particularly", "since",
    "because", "although", "though", "while", "whereas",
    "in", "on", "at", "for", "with", "by", "from", "about", "into",
    "over", "under", "between", "through", "during", "without", "within",
    "against", "among", "around", "than", "as",
    "then", "well", "rather", "less", "help", "after", "before", "when",
    "largely", "partly", "mainly", "mostly", "simply", "chiefly",
    "primarily", "undoubtedly", "probably", "possibly", "certainly",
    "merely", "only", "just",
}
POST_COMMA_CLAUSE_RE = re.compile(
    r",\s*(?:it|he|she|they|we|you|this|that|these|those|there|the|a|an|i|"
    r"won't|will|would|can|could|should|must|is|are|was|were|do|does|did|"
    r"has|have|had)\b",
    re.I,
)
SECOND_CLAUSE_RE = re.compile(
    r"\b(?:it|he|she|they|we|you|this|that|these|those|there)\s+"
    r"(?:is|are|was|were|has|have|had|will|would|can|could|may|might|"
    r"must|should|does|do|did)\b",
    re.I,
)
BASE_VERBS = (
    r"(?:become|make|take|give|show|suggest|support|cause|lead|remain|"
    r"seem|appear|include|involve|require|allow|help|change|increase|"
    r"decrease|rise|fall|grow|work|live|die|leave|arrive|return|open|"
    r"close|break|fix|build|destroy|stop|start|begin|continue|keep|"
    r"resume|mean|imply|indicate|prove|demonstrate|reflect|represent|"
    r"constitute|form|provide|offer|create|produce|result|follow|depend|"
    r"differ|matter)"
)
BASE_FINITE_RE = re.compile(
    r"\b(?:it|they|we|you|he|she|i|this|that|these|those|there)\s+"
    + BASE_VERBS + r"\b"
    r"|\b(?:the|a|an|this|that|these|those|his|her|their|its|our|my|your)"
    r"\s+\w+s\s+" + BASE_VERBS + r"\b",
    re.I,
)


def has_finite_verb(text: str) -> bool:
    return bool(sp.STRONG_FINITE_RE.search(text) or BASE_FINITE_RE.search(text))


def clean_clause(text: str) -> str:
    text = text.strip(" \t\r\n,;:–—-=\"'“”‘’()[]")
    text = re.sub(
        r"^(?:and|but|or|so|yet|however|therefore|thus|hence|also|moreover|"
        r"furthermore|nevertheless|still|then)\b[ ,;:–—-]*",
        "",
        text,
        flags=re.I,
    )
    return text.strip()


def is_complete_conclusion(text: str) -> bool:
    text = clean_clause(text)
    if len(text.split()) < 3:
        return False
    if text.count('"') % 2 == 1:
        return False
    if re.match(
        r"^(?:that|which|who|whom|whose|because|since|as|if|when|while|"
        r"although|though|whereas)\b",
        text,
        re.I,
    ):
        return False
    if "," in text:
        last_segment = text.rsplit(",", 1)[1].strip()
        if len(last_segment.split()) <= 8 and not has_finite_verb(last_segment):
            return False
    if not sp._clause_start_ok(text):
        head = " ".join(text.split()[:8])
        if not has_finite_verb(head):
            return False
    if sp._prev_word(text) in sp.FRAGMENT_END | EXTRA_FRAGMENT_END:
        return False
    return True


def is_complete_premise(text: str) -> bool:
    text = clean_clause(text)
    if len(text.split()) < 3:
        return False
    if text.count('"') % 2 == 1:
        return False
    if re.match(r"^(?:that|which|who|whom|whose)\b", text, re.I):
        return False
    if re.match(r"^(?:if|whether|unless|provided)\b", text, re.I):
        return False
    # "quarter, and ..." / "Belief, should ..." are noun fragments, not clauses.
    if re.match(r"^[A-Za-z]+,\s", text):
        return False
    if re.match(
        r"^(?:of|to|in|on|at|for|with|by|from|about|and|but|or|so|yet)\b",
        text,
        re.I,
    ):
        # Allow fronted PPs/adverbs as long as the clause has a finite verb;
        # only reject coordination/PP fragments that contain no verb at all.
        if not has_finite_verb(text):
            return False
    if not has_finite_verb(text):
        return False
    if sp._prev_word(text) in sp.FRAGMENT_END | EXTRA_FRAGMENT_END:
        return False
    return True


def split_clause_pair(text: str):
    """Find a comma separating two complete clauses (P1r detector)."""
    for pos, char in enumerate(text):
        if char != ",":
            continue
        left, right = text[:pos].strip(), text[pos + 1:].strip()
        if is_complete_premise(left) and is_complete_premise(right):
            return left, right
    return None


def connector_is_valid(connector: str, after: str, pre_text: str) -> bool:
    conn = connector.lower()
    after = after.lstrip()
    if conn in GATED_CAUSAL:
        # These forms are only causal when they follow a clause boundary and
        # introduce a finite clause.  This removes most prepositional,
        # comparative and temporal uses ("as a result", "for the first time",
        # "in that case", "as he walked" in a temporal reading, etc.).
        if not re.search(r"[,;:–—-]\s*$", pre_text):
            return False
        if not has_finite_verb(after):
            return False
    if conn == "as":
        if pre_text.rstrip().lower().endswith("such"):
            return False
        if re.search(r"\b(?:same|so|as)\s*$", pre_text.rstrip(" ,;:–—-"), re.I):
            return False
        if AS_PHRASE_BLOCKER_RE.match(after):
            return False
        first = re.split(r"\W+", after, maxsplit=1)[0].lower() if after else ""
        if first in sp.AS_BLOCKERS:
            return False
        if re.match(r"^(?:if|it\s+stands|things\s+stand|matters\s+stand)\b", after, re.I):
            return False
    if conn in {"because", "for", "as"} and re.match(r"^(?:of|to)\b", after, re.I):
        return False
    if conn == "for":
        if FOR_BLOCKER_RE.match(after):
            return False
        if not sp.has_main_verb(" ".join(after.split()[:10])):
            return False
    if conn == "in that" and IN_THAT_BLOCKER_RE.match(after):
        return False
    if conn in {"cause", "cos", "cuz", "coz"} and re.match(
        r"^(?:of|for|and|but)\b", after, re.I
    ):
        return False
    if conn == "since":
        if TEMPORAL_SINCE_RE.match(after):
            return False
        if re.search(r"\b(?:ever|long|never|not|only|just|have|has|had)\s*$",
                     pre_text, re.I):
            return False
    if conn in BOUNDARY_REQUIRED:
        if pre_text.strip() and not re.search(r"[,;:–—-]\s*$", pre_text):
            return False
    if conn == "now that" and re.search(
        r"\b(?:seem(?:s|ed)?|appear(?:s|ed)?|occur(?:s|red)?|strike|struck)"
        r"\s+to\s+(?:me|him|her|us|them|you)(?:\s+now)?\s*$",
        pre_text,
        re.I,
    ):
        return False
    if conn == "being that":
        # Require a clause boundary; otherwise "human being that" and
        # "the only difference being that" are noun phrases, not connectives.
        if pre_text.strip() and not re.search(r"[,;:–—-]\s*$", pre_text):
            return False
    return True


def _iter_connector_matches(sentence: str):
    """Yield (start, end, connector, pre_clean, sentence_initial, this_is)."""
    seen = set()
    for match in CONNECTOR_RE.finditer(sentence):
        connector = re.sub(r"\s+", " ", match.group("conn")).strip()
        if connector.lower() not in CONNECTOR_SET:
            continue
        start, end = match.start("conn"), match.end("conn")
        key = (start, end, connector.lower())
        if key in seen:
            continue
        seen.add(key)
        pre_clean = match.group("pre").strip().strip(",;:–—-").lower()
        is_sentence_initial = (
            start == 0
            or (match.start("pre") == 0 and pre_clean in DISCOURSE_MARKERS)
        )
        is_this_is = pre_clean in {"this is", "that is", "it is"}
        yield start, end, connector, pre_clean, is_sentence_initial, is_this_is

    for match in CONNECTOR_ANY_RE.finditer(sentence):
        connector = re.sub(r"\s+", " ", match.group("conn")).strip()
        if connector.lower() not in CONNECTOR_SET:
            continue
        start, end = match.start("conn"), match.end("conn")
        key = (start, end, connector.lower())
        if key in seen:
            continue
        seen.add(key)
        pre_text = sentence[:start]
        pre_clean = pre_text.strip().strip(",;:–—-").lower()
        is_this_is = pre_text.rstrip().lower().endswith(("this is", "that is", "it is"))
        is_sentence_initial = start == 0
        words = re.findall(r"[A-Za-z]+", pre_text)
        if words and words[-1].lower() in DISCOURSE_MARKERS:
            marker_pos = pre_text.lower().rfind(words[-1].lower())
            if not pre_text[:marker_pos].strip(" ,;:–—-"):
                is_sentence_initial = True
        yield start, end, connector, pre_clean, is_sentence_initial, is_this_is


# --------------------------------------------------------------------------- #
# Presupposition triggers
# --------------------------------------------------------------------------- #

FACTIVE_PREDICATE_RE = re.compile(
    r"\b(?:know|realize|recognise|recognize|remember|forget|discover|learn|"
    r"notice|find\s+out)\b[^.!?;:]{0,80}\b(?:that|what|who|whom|whose|where|"
    r"when|why|how|whether|if)\b"
    r"|\b(?:regret|remember|forget)\s+\w+ing\b"
    r"|\b(?:is|are|was|were|am|be|been|being)\s+"
    r"(?:aware|conscious|sorry|surprised|amazed|proud|ashamed|glad|happy|"
    r"sad|disappointed|interesting|relevant|important|significant|odd|"
    r"strange|tragic|unfortunate|fortunate|true|false|obvious|evident|"
    r"apparent|well[- ]known|documented|established|confirmed)\s+"
    r"(?:that|of|about)\b",
    re.I,
)
FACTIVE_NOMINAL_RE = re.compile(
    r"\bthe\s+(?:fact|truth|discovery|realization|realisation|knowledge|"
    r"awareness|news|revelation|finding|observation)\s+that\b",
    re.I,
)
ASSUMPTION_VERB_RE = re.compile(
    r"\b(?:assum(?:e|es|ed|ing)|hypothes(?:ize|izes|ized|izing|ise|ises|ised|ising)|"
    r"believ(?:e|es|ed|ing)|impl(?:y|ies|ied|ying)|expect(?:s|ed|ing)?|"
    r"think(?:s|ing)?|thought|suppos(?:e|es|ed|ing)|"
    r"presuppos(?:e|es|ed|ing)|entail(?:s|ed|ing)?|"
    r"premis(?:e|es|ed|ing)|suggest(?:s|ed|ing)?|"
    r"indicat(?:e|es|ed|ing)|mean(?:s|ing)?|meant|"
    r"presum(?:e|es|ed|ing)|posit(?:s|ed|ing)?|"
    r"postulat(?:e|es|ed|ing)|conjectur(?:e|es|ed|ing)|"
    r"surmis(?:e|es|ed|ing)|theor(?:ize|izes|ized|izing|ise|ises|ised|ising)|"
    r"speculat(?:e|es|ed|ing)|infer(?:s|red|ring)?|"
    r"deduc(?:e|es|ed|ing)|gather(?:s|ed|ing)?|reckon(?:s|ed|ing)?)\b",
    re.I,
)
ASSUMPTION_COMPLEMENT_RE = re.compile(
    r"^\s*(?:that\s+)?(?:I|you|he|she|it|we|they|this|that|these|those|"
    r"the|a|an|his|her|their|our|my|your)\b",
    re.I,
)
ASSUMPTION_PREP_RE = re.compile(
    r"^\s*(?:to|in|of|for|on|about|with|by|from|at|into|onto)\b", re.I)
ASSUMPTION_AUX_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|has|have|had)\s+$", re.I)
ASSUMPTION_DETERMINER_RE = re.compile(
    r"\b(?:the|a|an|my|his|her|their|our|your)\s+$", re.I)
THAT_COMPLEMENT_VERBS = {
    "imply", "implies", "implied", "implying",
    "suggest", "suggests", "suggested", "suggesting",
    "indicate", "indicates", "indicated", "indicating",
    "mean", "means", "meant", "meaning",
}
CLEFT_RE = re.compile(
    r"\b(?:it\s+(?:is|was)\s+[^,.;]{1,40}\s+(?:that|who|which)\b"
    r"|\bwhat\s+[^,.;]{1,40}\s+(?:is|was)\b)",
    re.I,
)
CHANGE_OF_STATE_RE = re.compile(
    r"\b(?:stop|cease|quit|start|begin|continue|keep|resume)\s+\w+ing\b"
    r"|\b(?:leave|arrive|return|come\s+back|go\s+back|die|open|close|break|"
    r"fix|build|destroy|change|become|grow|increase|decrease|rise|fall|"
    r"improve|worsen|recover|heal|graduate|marry|divorce|retire|resign|"
    r"join)\b(?![-–—]\w)",
    re.I,
)
ITERATIVE_ADDITIVE_RE = re.compile(
    r"\b(?:again|another|too|also|either|even|only|still|yet|already|back|"
    r"repeat|return|restore|renew|reopen|rebuild)\b",
    re.I,
)
TEMPORAL_CLAUSE_RE = re.compile(
    r"\b(?:after|before|when|once|until|as\s+soon\s+as|by\s+the\s+time|"
    r"while|since)\b",
    re.I,
)

TRIGGER_PATTERNS = [
    ("factive_predicate", FACTIVE_PREDICATE_RE, 1.0),
    ("factive_nominal", FACTIVE_NOMINAL_RE, 1.0),
    ("cleft", CLEFT_RE, 1.0),
    ("change_of_state", CHANGE_OF_STATE_RE, 1.0),
    ("iterative_additive", ITERATIVE_ADDITIVE_RE, 0.7),
    ("temporal_clause", TEMPORAL_CLAUSE_RE, 0.5),
]


def detect_assumption_predicates(text: str):
    """Return assumption-predicate phrases with a real clausal complement."""
    phrases: list[str] = []
    for match in ASSUMPTION_VERB_RE.finditer(text):
        word = match.group(0).lower()
        before = text[max(0, match.start() - 30):match.start()]
        after = text[match.end():match.end() + 120]
        if ASSUMPTION_AUX_RE.search(before):
            continue
        if ASSUMPTION_DETERMINER_RE.search(before):
            continue
        if ASSUMPTION_PREP_RE.match(after):
            continue
        if word in THAT_COMPLEMENT_VERBS:
            if not re.match(r"^\s*that\b", after, re.I):
                continue
        elif not ASSUMPTION_COMPLEMENT_RE.match(after):
            continue
        if not has_finite_verb(after):
            continue
        phrase = re.sub(r"\s+", " ", match.group(0) + after[:80]).strip()
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    return phrases


def detect_presupposition(premise: str):
    types: list[str] = []
    phrases: list[str] = []
    strength = 0.0
    for name, pattern, weight in TRIGGER_PATTERNS:
        for match in pattern.finditer(premise):
            phrase = re.sub(r"\s+", " ", match.group(0)).strip()
            if phrase and phrase not in phrases:
                phrases.append(phrase)
                types.append(name)
            strength = max(strength, weight)
    assumption_phrases = detect_assumption_predicates(premise)
    if assumption_phrases:
        strength = max(strength, 0.8)
        for phrase in assumption_phrases:
            if phrase not in phrases:
                phrases.append(phrase)
                types.append("assumption_predicate")
    return types, phrases, strength


NEG_RE = re.compile(
    r"\b(?:not|no|never|none|nobody|nothing|neither|nor|cannot|can't|won't|"
    r"isn't|aren't|wasn't|weren't|doesn't|don't|didn't|hasn't|haven't|"
    r"hadn't|shouldn't|wouldn't|couldn't)\b",
    re.I,
)
MODAL_RE = re.compile(r"\b(?:may|might|could|would|should|must|can|will|shall)\b", re.I)
CONCLUSION_CUE_RE = re.compile(
    r"\b(?:therefore|thus|hence|consequently|must|should|cannot|can't|"
    r"suggests?|shows?|indicates?|proves?|demonstrates?|closed|cancelled|"
    r"canceled|rejected|acquitted|failed|increased|decreased|rose|fell|"
    r"improved|worsened)\b",
    re.I,
)
PERFECT_RE = re.compile(
    r"\b(?:have|has|had)\s+(?:(?:never|ever|always|not|just|only|since)\s+)*"
    r"\w+(?:ed|en)\b",
    re.I,
)
TEMPORAL_CONCLUSION_RE = re.compile(
    r"\b(?:first|then|ever|now|today|yesterday|ago|after|before|when|while|"
    r"from)\b",
    re.I,
)


def projection_context(conclusion: str, sentence: str) -> bool:
    return bool(
        NEG_RE.search(conclusion)
        or "?" in sentence
        or MODAL_RE.search(conclusion)
    )


# --------------------------------------------------------------------------- #
# Candidate extraction
# --------------------------------------------------------------------------- #

@dataclass
class Candidate:
    discourse_pattern: str
    order: str
    connector: str
    connector_kind: str
    conclusion: str
    premise: str
    sentence: str
    conclusion_char_span: list[int]
    premise_char_span: list[int]
    connector_char_span: list[int]
    sentence_char_span: list[int]
    sentence_index: int
    presupposition_trigger_types: list[str]
    presupposition_trigger_phrases: list[str]
    presupposition_source: str
    embedded_trigger_strength: float
    projection_context: bool
    conclusion_cue: bool
    conclusion_complete: bool
    premise_complete: bool
    support_score: float
    support_label: str
    keep: bool
    rejection_reason: str


def _trim_span(text: str, start: int, end: int):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1] in " \t\r\n,;:–—-=\"'“”‘’()[]":
        end -= 1
    return start, end


def _previous_sentence(sentences, index):
    if index <= 0:
        return None
    prev = sentences[index - 1]
    text = prev[2].strip()
    if not text or text.endswith("?"):
        return None
    if len(re.findall(r"[A-Za-z]+", text)) < 4:
        return None
    first = re.split(r"\W+", text, maxsplit=1)[0].lower()
    if first in DISCOURSE_MARKERS:
        return None
    if not is_complete_conclusion(text):
        return None
    return prev


def extract_candidates(text: str):
    normalized, spans = complete_sentence_spans(text)
    sentences = [
        (start, end, normalized[start:end].strip())
        for start, end in spans
        if end > start
    ]
    candidates: list[Candidate] = []
    seen: set[tuple] = set()

    for idx, (sent_start, sent_end, sentence) in enumerate(sentences):
        if len(sentence) > MAX_SENTENCE_CHARS:
            continue
        for conn_start, conn_end, connector, pre_clean, is_sentence_initial, is_this_is in _iter_connector_matches(sentence):
            pre_text = sentence[:conn_start]
            after = sentence[conn_end:]
            if not connector_is_valid(connector, after, pre_text):
                continue

            conclusion = ""
            premise = ""
            conclusion_span = (0, 0)
            premise_span = (0, 0)
            full_sentence = sentence
            full_span = (sent_start, sent_end)
            pattern = ""

            if is_this_is or is_sentence_initial:
                # P1 cross-sentence: [conclusion]. Because [premise].
                # P1r ("Because [premise], [conclusion]") is excluded by the
                # direction requirement.  Some sentence-initial connectors
                # (notably "now that", "as", "for") are overwhelmingly P1r or
                # temporal in this corpus, so they are not used cross-sentence.
                if (not is_this_is
                        and connector.lower() in CROSS_SENTENCE_BLOCKED):
                    continue
                if not is_this_is and split_clause_pair(after) is not None:
                    continue
                if not is_this_is and POST_COMMA_CLAUSE_RE.search(after):
                    continue
                second_clause = SECOND_CLAUSE_RE.search(after)
                if second_clause and second_clause.start() > 0:
                    continue
                prev = _previous_sentence(sentences, idx)
                if prev is None:
                    continue
                prev_start, prev_end, prev_text = prev
                conclusion = prev_text
                premise = after
                conclusion_span = (prev_start, prev_end)
                premise_span = _trim_span(
                    normalized, sent_start + conn_end, sent_end)
                full_sentence = prev_text + " " + sentence
                full_span = (prev_start, sent_end)
                pattern = "P1_this_is" if is_this_is else "P1_cross_sentence"
            else:
                # P1 intra-sentence: [conclusion], because [premise].
                conclusion = pre_text
                premise = after
                conclusion_span = _trim_span(
                    normalized, sent_start, sent_start + conn_start)
                premise_span = _trim_span(
                    normalized, sent_start + conn_end, sent_end)
                pattern = "P1"

            raw_conclusion = conclusion.strip()
            raw_premise = premise.strip()
            conclusion = clean_clause(conclusion)
            premise = clean_clause(premise)
            conclusion_ok = is_complete_conclusion(conclusion)
            premise_ok = is_complete_premise(premise)
            if (raw_conclusion.endswith((":", ";", ","))
                    or "?" in raw_conclusion
                    or (raw_conclusion.count('"') + raw_conclusion.count("“")
                        + raw_conclusion.count("”")) % 2 == 1):
                conclusion_ok = False
            if (raw_premise.endswith((":", ";", ","))
                    or "?" in raw_premise
                    or (raw_premise.count('"') + raw_premise.count("“")
                        + raw_premise.count("”")) % 2 == 1):
                premise_ok = False
            if connector.lower() in {"in that", "since"}:
                first_segment = re.split(r"[;,]|--|—", premise, maxsplit=1)[0].strip()
                if not has_finite_verb(first_segment):
                    premise_ok = False
            if "?" in full_sentence and re.search(
                r"\b(?:what|who|where|when|why|how|which)\b", conclusion, re.I
            ):
                conclusion_ok = False
            if not conclusion_ok or not premise_ok:
                rejection = "incomplete_conclusion" if not conclusion_ok else "incomplete_premise"
                score = 0.0
                label = "rejected_incomplete_clause"
                keep = False
                trigger_types, trigger_phrases, strength = detect_presupposition(premise)
                source = "none"
                projection = False
                cue = False
            else:
                trigger_types, trigger_phrases, strength = detect_presupposition(premise)
                connector_l = connector.lower()
                connector_kind = (
                    "factive_causal" if connector_l in FACTIVE_CAUSAL
                    else "assertive_causal"
                )
                source = "factive_connector" if connector_kind == "factive_causal" else (
                    "embedded_trigger" if strength >= 0.7 else "none"
                )
                projection = projection_context(conclusion, full_sentence)
                cue = bool(CONCLUSION_CUE_RE.search(conclusion))
                connector_score = 1.0 if connector_kind == "factive_causal" else 0.5
                support_score = (
                    0.65 * connector_score
                    + 0.20 * strength
                    + 0.10 * bool(projection)
                    + 0.05 * bool(cue)
                )
                support_score = round(support_score, 4)

                if connector_kind == "factive_causal":
                    keep = True
                    label = "factive_causal_support"
                    rejection = ""
                    if connector_l == "since":
                        # "since" is heavily ambiguous with temporal "from the
                        # time that".  Keep only clear causal uses: a conclusion
                        # cue, no perfect-tense frame, and no temporal adverb in
                        # the conclusion.
                        keep = (
                            cue
                            and not PERFECT_RE.search(conclusion)
                            and not TEMPORAL_CONCLUSION_RE.search(conclusion)
                        )
                        label = "since_causal_support" if keep else "rejected_ambiguous_since"
                        if not keep:
                            rejection = "ambiguous_temporal_since"
                else:
                    keep = strength >= 0.8 and (projection or cue)
                    label = "asserted_causal_support" if keep else "rejected_weak_presupposition"
                    if not keep:
                        if strength < 0.8:
                            rejection = "weak_or_no_embedded_presupposition"
                        else:
                            rejection = "no_projection_or_conclusion_cue"
                    else:
                        rejection = ""

                if connector_l in {"as", "for"} and not cue:
                    # "as"/"for" are valid causal connectors in the discourse
                    # scheme, but in raw prose they are dominated by temporal,
                    # comparative and prepositional uses.  Keep only cases with
                    # an explicit conclusion cue.
                    keep = False
                    label = "rejected_ambiguous_as_for"
                    rejection = "ambiguous_as_for_without_conclusion_cue"

                if keep and support_score < 0.60:
                    keep = False
                    label = "rejected_low_support_score"
                    rejection = "support_score_below_0.60"

            key = (
                tuple(conclusion_span), tuple(premise_span),
                connector.lower(), pattern,
            )
            if key in seen:
                continue
            seen.add(key)
            candidates.append(Candidate(
                discourse_pattern=pattern,
                order="conclusion_then_premise",
                connector=connector,
                connector_kind=(
                    "factive_causal" if connector.lower() in FACTIVE_CAUSAL
                    else "assertive_causal"
                ),
                conclusion=conclusion,
                premise=premise,
                sentence=full_sentence,
                conclusion_char_span=list(conclusion_span),
                premise_char_span=list(premise_span),
                connector_char_span=(
                    [sent_start + conn_start, sent_start + conn_end]
                    if not (is_this_is or is_sentence_initial)
                    else [sent_start + conn_start, sent_start + conn_end]
                ),
                sentence_char_span=list(full_span),
                sentence_index=idx,
                presupposition_trigger_types=trigger_types,
                presupposition_trigger_phrases=trigger_phrases,
                presupposition_source=source,
                embedded_trigger_strength=strength,
                projection_context=projection,
                conclusion_cue=cue,
                conclusion_complete=conclusion_ok,
                premise_complete=premise_ok,
                support_score=score if not conclusion_ok or not premise_ok else support_score,
                support_label=label,
                keep=keep,
                rejection_reason=rejection,
            ))
    return candidates, len(spans)


# --------------------------------------------------------------------------- #
# Shard / output helpers
# --------------------------------------------------------------------------- #

def resolve_shards(manifest: Path, data_dir: Path, max_shards: int):
    paths = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        name = line.rsplit("/", 1)[-1]
        path = Path(name)
        if not path.is_absolute():
            path = data_dir / name
        paths.append(path)
    return paths[:max_shards] if max_shards else paths


def write_xlsx(path: Path, kept, rejected_samples, summary):
    wb = openpyxl.Workbook()
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF", size=11)
    body_font = Font(name="Microsoft YaHei", size=10)
    zebra_a = PatternFill("solid", fgColor="FFFFFF")
    zebra_b = PatternFill("solid", fgColor="F7F9FC")
    thin = Side(style="thin", color="D9DEE7")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style(ws, wrap_cols, widths):
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(1, c)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = border
        ws.row_dimensions[1].height = 28
        for i in range(2, ws.max_row + 1):
            for c in range(1, ws.max_column + 1):
                cell = ws.cell(i, c)
                cell.font = body_font
                cell.fill = zebra_a if i % 2 == 0 else zebra_b
                cell.border = border
                cell.alignment = Alignment(vertical="top", wrap_text=c in wrap_cols)
            ws.row_dimensions[i].height = 48
        for idx, width in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(idx)].width = width
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"

    ws = wb.active
    ws.title = "Candidates"
    headers = [
        "discourse_pattern", "连接词", "连接词类型", "原句",
        "结论（连接词前）", "预设从句（连接词后）",
        "预设来源", "预设触发类型", "触发词",
        "投影语境", "结论线索", "support_score", "support_label",
        "quality_flag", "source", "record_id", "conclusion_char_span",
        "premise_char_span", "connector_char_span",
    ]
    ws.append(headers)
    for row in kept:
        ws.append([
            row["discourse_pattern"], row["connector"], row["connector_kind"],
            row["sentence"], row["conclusion"], row["premise"],
            row["presupposition_source"],
            ", ".join(row["presupposition_trigger_types"]),
            " | ".join(row["presupposition_trigger_phrases"]),
            "是" if row["projection_context"] else "否",
            "是" if row["conclusion_cue"] else "否",
            row["support_score"], row["support_label"],
            row.get("quality_flag", ""), row["source"], row["record_id"],
            str(row["conclusion_char_span"]), str(row["premise_char_span"]),
            str(row["connector_char_span"]),
        ])
    style(ws, {4, 5, 6, 9}, [18, 16, 16, 100, 55, 70, 20, 28, 40, 10, 10, 12, 26, 16, 16, 26, 18, 18, 18])

    ws_g = wb.create_sheet("Gutenberg")
    ws_g.append(headers)
    for row in kept:
        if row.get("quality_flag") != "gutenberg":
            continue
        ws_g.append([
            row["discourse_pattern"], row["connector"], row["connector_kind"],
            row["sentence"], row["conclusion"], row["premise"],
            row["presupposition_source"],
            ", ".join(row["presupposition_trigger_types"]),
            " | ".join(row["presupposition_trigger_phrases"]),
            "是" if row["projection_context"] else "否",
            "是" if row["conclusion_cue"] else "否",
            row["support_score"], row["support_label"],
            row.get("quality_flag", ""), row["source"], row["record_id"],
            str(row["conclusion_char_span"]), str(row["premise_char_span"]),
            str(row["connector_char_span"]),
        ])
    style(ws_g, {4, 5, 6, 9}, [18, 16, 16, 100, 55, 70, 20, 28, 40, 10, 10, 12, 26, 16, 16, 26, 18, 18, 18])

    ws2 = wb.create_sheet("Summary")
    ws2.append([
        "连接词", "总候选", "保留", "保留率", "平均分", "主要结构",
        "主要预设来源", "主要触发类型",
    ])
    for item in sorted(summary["by_connector"].values(), key=lambda x: -x["kept"]):
        ws2.append([
            item["connector"], item["hits"], item["kept"],
            round(item["kept"] / item["hits"], 3) if item["hits"] else 0,
            round(item["avg_score"], 4),
            ", ".join(f"{k}:{v}" for k, v in sorted(item["patterns"].items(), key=lambda kv: -kv[1])[:3]),
            ", ".join(f"{k}:{v}" for k, v in sorted(item["sources"].items(), key=lambda kv: -kv[1])[:3]),
            ", ".join(f"{k}:{v}" for k, v in sorted(item["triggers"].items(), key=lambda kv: -kv[1])[:4]),
        ])
    style(ws2, {6, 7, 8}, [22, 10, 10, 10, 10, 32, 28, 38])

    ws3 = wb.create_sheet("RejectedSamples")
    ws3.append([
        "discourse_pattern", "连接词", "原句", "结论", "预设从句",
        "去掉原因", "support_score", "预设来源", "触发类型", "record_id",
    ])
    for row in rejected_samples:
        ws3.append([
            row["discourse_pattern"], row["connector"], row["sentence"],
            row["conclusion"], row["premise"], row["rejection_reason"],
            row["support_score"], row["presupposition_source"],
            ", ".join(row["presupposition_trigger_types"]), row["record_id"],
        ])
    style(ws3, {3, 4, 5}, [18, 16, 100, 55, 70, 38, 12, 20, 30, 26])

    ws4 = wb.create_sheet("说明")
    ws4.append(["项目", "说明"])
    notes = [
        ["discourse structure", "P1 = [结论], because/since/given that/... [前提]；本表只保留 P1（含跨句变体）。"],
        ["P1r", "Because [前提], [结论]：结论在连接词后，方向相反，排除。"],
        ["P2", "[结论], if [假设]：if 从句是条件，不是事实性预设，排除。"],
        ["P3", "[假设], therefore [结论]：therefore 后是结论，排除。"],
        ["保留条件 1", "句子必须是完整句；结论和前提都必须是完整小句。"],
        ["保留条件 2", "连接词后必须有预设：事实性连接词本身触发，或从句内有独立预设触发词。"],
        ["保留条件 3", "预设必须作为连接词前结论的支撑；P1 的因果/根据结构保证这一方向。"],
        ["assertive causal", "because/as/for 等不是事实性触发词，必须从句内有强预设触发词，且主句有投影语境或结论线索。"],
        ["projection", "投影语境 = 结论含否定/情态，或整句为疑问；这是预设的诊断线索，不是唯一条件。"],
        ["support_score", "0.65×连接词分 + 0.20×从句预设强度 + 0.10×投影 + 0.05×结论线索；仅用于排序/辅助，最终保留由规则判定。"],
        ["Gutenberg 表", "只保留 source = gutenberg 的候选，适合作为高质量人工标注种子。"],
        ["已排除的高歧义连接词", "now that / being that / cause / cos / cuz / coz；这些形式在原始语料中大量是时间、补语化或口语用法。"],
        ["已恢复但加门槛的连接词", "as / for / in that / inasmuch as / in as much as / insofar as / in so far as：前面必须有逗号、分号或破折号，且后面是含有限动词的完整小句；as/for 还必须有明确的结论线索。"],
        ["assumption predicate", "assume / believe / suppose / think / expect / imply / suggest 等假设谓词作为 0.8 强度的预设触发词。"],
        ["注意", "这是候选筛选器，不是语义验证器；仍需人工复核。"],
    ]
    for row in notes:
        ws4.append(row)
    style(ws4, {2}, [24, 120])

    wb.save(path)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="P1 discourse-structured presupposition-support filter")
    parser.add_argument("--shards", default=str(REPO / "filter" / "sources" / "data_shards_103.txt"))
    parser.add_argument("--data-dir", default=str(REPO / "data"))
    parser.add_argument("--max-shards", type=int, default=1)
    parser.add_argument("--max-docs", type=int, default=20000)
    parser.add_argument("--output", default=str(REPO / "results" / "presupposition_discourse_p1_20k"))
    parser.add_argument("--max-rejected-samples", type=int, default=1000)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    shard_paths = resolve_shards(Path(args.shards), Path(args.data_dir), args.max_shards)
    if not shard_paths:
        raise SystemExit("No shards resolved")

    docs = 0
    sentences = 0
    candidates_total = 0
    kept: list[dict] = []
    rejected_samples: list[dict] = []
    rejection_reasons = Counter()
    by_connector = defaultdict(lambda: {
        "connector": "", "hits": 0, "kept": 0, "score_sum": 0.0,
        "patterns": Counter(), "sources": Counter(), "triggers": Counter(),
    })
    by_pattern = Counter()
    by_trigger = Counter()
    source_counter = Counter()

    for shard_path in shard_paths:
        with gzip.open(shard_path, "rb") as src:
            for line_number, line in enumerate(src, 1):
                docs += 1
                if args.max_docs and docs > args.max_docs:
                    docs -= 1
                    break
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = doc.get("text") or ""
                if not isinstance(text, str):
                    continue
                findings, n_sentences = extract_candidates(text)
                sentences += n_sentences
                for candidate in findings:
                    candidates_total += 1
                    row = asdict(candidate)
                    row.update({
                        "dataset": "allenai/dolma",
                        "dataset_version": "v1_5r2",
                        "document_id": doc.get("id"),
                        "source": doc.get("source", "unknown"),
                        "shard": shard_path.name,
                        "shard_index": 0,
                        "line_number": line_number,
                    })
                    row["record_id"] = hashlib.sha256(
                        f"{doc.get('id')}:{row['sentence_char_span']}:"
                        f"{row['connector_char_span']}:{row['connector']}:"
                        f"{row['discourse_pattern']}".encode()
                    ).hexdigest()[:24]
                    row["quality_flag"] = (
                        "gutenberg" if row["source"] == "gutenberg"
                        else "other_source"
                    )
                    connector_l = row["connector"].lower()
                    conn_stats = by_connector[connector_l]
                    conn_stats["connector"] = connector_l
                    conn_stats["hits"] += 1
                    conn_stats["score_sum"] += row["support_score"]
                    conn_stats["patterns"][row["discourse_pattern"]] += 1
                    conn_stats["sources"][row["presupposition_source"]] += 1
                    for trigger in row["presupposition_trigger_types"]:
                        conn_stats["triggers"][trigger] += 1
                        by_trigger[trigger] += 1
                    by_pattern[row["discourse_pattern"]] += 1
                    source_counter[row["presupposition_source"]] += 1

                    if row["keep"]:
                        conn_stats["kept"] += 1
                        kept.append(row)
                    else:
                        rejection_reasons[row["rejection_reason"] or "unknown"] += 1
                        if len(rejected_samples) < args.max_rejected_samples:
                            rejected_samples.append(row)

    kept.sort(key=lambda row: (
        row["source"] != "gutenberg",
        -row["support_score"],
        row["connector"],
        row["sentence"],
    ))
    summary = {
        "corpus": {
            "documents": docs,
            "sentences": sentences,
            "shards": [path.name for path in shard_paths],
        },
        "counts": {
            "candidates": candidates_total,
            "kept": len(kept),
            "rejected": candidates_total - len(kept),
        },
        "by_pattern": dict(by_pattern),
        "by_trigger_type": dict(by_trigger),
        "by_presupposition_source": dict(source_counter),
        "rejection_reasons": dict(rejection_reasons),
        "by_connector": {
            conn: {
                "connector": item["connector"],
                "hits": item["hits"],
                "kept": item["kept"],
                "avg_score": round(item["score_sum"] / item["hits"], 4) if item["hits"] else 0,
                "patterns": dict(item["patterns"]),
                "sources": dict(item["sources"]),
                "triggers": dict(item["triggers"]),
            }
            for conn, item in by_connector.items()
        },
    }

    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "filtered_hits.jsonl").open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "ranking.tsv").open("w", encoding="utf-8") as fh:
        fh.write("connector\thits\tkept\tkeep_rate\tavg_score\tpatterns\tsources\ttriggers\n")
        for conn, item in sorted(
            summary["by_connector"].items(), key=lambda kv: -kv[1]["kept"]
        ):
            fh.write(
                f"{conn}\t{item['hits']}\t{item['kept']}\t"
                f"{round(item['kept'] / item['hits'], 3) if item['hits'] else 0}\t"
                f"{item['avg_score']}\t"
                f"{json.dumps(item['patterns'], ensure_ascii=False)}\t"
                f"{json.dumps(item['sources'], ensure_ascii=False)}\t"
                f"{json.dumps(item['triggers'], ensure_ascii=False)}\n"
            )
    write_xlsx(out / "filtered_candidates.xlsx", kept, rejected_samples, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
