"""Mine Dolma pretraining shards for conjunction words that can express presupposition.

The script is CPU-only and makes no model calls.  It extracts every occurrence of a
curated conjunction/connective, disambiguates its sense, and records features that
matter for the annotation diagnostic in the task definition:

* projection context: matrix negation / interrogation / modal embedding;
* backgrounding cues: sentence-initial subordinate clause, clause-likeness, and
  independent presupposition triggers inside the connective's complement;
* the complement and the matrix clause, so the candidate can be manually checked.

The output is a candidate list, not a claim of semantic validation.  See
``summary.json`` for rates and ``limits``.
"""

from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import gzip
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "filter"))
from sentence_windows import sentence_spans  # noqa: E402

MAX_SENTENCE_CHARS = 2000
HARD_WRAP = re.compile(r"(?<!\r)(?<!\n)\r?\n(?!\r?\n)")
TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
FINITE = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being|have|has|had|do|does|did|"
    r"will|would|can|could|shall|should|may|might|must|ought|need|needs|"
    r"isn't|aren't|wasn't|weren't|don't|doesn't|didn't|won't|wouldn't|"
    r"can't|couldn't|shouldn't|hasn't|haven't|hadn't)\b", re.I)
PAST_ING = re.compile(r"\b[a-z]{3,}(?:ed|ing)\b", re.I)
SUBJECT = re.compile(r"\b(?:i|you|he|she|it|we|they|who|that|which)\b", re.I)
NEGATION = re.compile(
    r"\b(?:not|never|no|none|nobody|nothing|neither|nor|nowhere|hardly|"
    r"barely|scarcely|without|refuse|refuses|refused|deny|denies|denied|"
    r"doubt|doubts|doubted|isn't|aren't|wasn't|weren't|don't|doesn't|didn't|"
    r"can't|cannot|couldn't|won't|wouldn't|shouldn't|hasn't|haven't|hadn't)\b"
    r"|\b\w+n't\b", re.I)
MODAL = re.compile(
    r"\b(?:may|might|could|would|should|must|can|perhaps|possibly|probably|"
    r"likely|maybe)\b", re.I)
QUESTION_START = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|can|could|will|would|should|have|has|"
    r"had|may|might|must|what|who|whom|whose|which|where|when|why|how)\b", re.I)
DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "his", "her",
               "their", "its", "my", "our", "your", "any", "no", "every", "some",
               "all", "both", "each", "either", "neither", "many", "most", "few"}
PREPOSITIONS = {"of", "in", "on", "at", "to", "for", "with", "by", "from", "about",
                "as", "into", "over", "after", "before", "under", "between", "during",
                "without", "within", "against", "among", "through", "across", "behind",
                "beyond", "toward", "towards", "upon", "via", "per", "than"}
IRREGULAR_PAST = {
    "left", "went", "came", "saw", "said", "made", "took", "gave", "found", "thought",
    "told", "became", "began", "brought", "bought", "caught", "chose", "did", "drank",
    "drove", "ate", "fell", "felt", "fought", "flew", "forgot", "got", "grew", "heard",
    "held", "kept", "knew", "led", "lost", "meant", "met", "paid", "ran", "read",
    "rose", "sent", "set", "shook", "shot", "sang", "sat", "slept", "spoke", "spent",
    "stood", "stole", "swam", "taught", "tore", "threw", "understood", "woke", "wore",
    "won", "wrote", "died", "married", "arrived", "returned", "started", "stopped",
}
EMBEDDED = {
    "factive_predicate": re.compile(
        r"\b(?:know|knows|knew|known|realize|realizes|realized|regret|regrets|"
        r"regretted|forget|forgets|forgot|forgotten|remember|remembers|remembered|"
        r"notice|notices|noticed|discover|discovers|discovered|learn|learned|learnt|"
        r"find|finds|found|be aware|is aware|was aware|aware that|surprised that|"
        r"sad that|happy that|glad that|annoyed that|proud that|ashamed that)\b", re.I),
    "change_of_state": re.compile(
        r"\b(?:stop|stops|stopped|start|starts|started|begin|begins|began|continue|"
        r"continues|continued|finish|finishes|finished|leave|leaves|left|arrive|"
        r"arrives|arrived|die|dies|died|marry|marries|married|divorce|divorced|"
        r"become|becomes|became|change|changes|changed|return|returns|returned|"
        r"resume|resumed|quit|resigned|retire|retired|grow|grew|grown|increase|"
        r"increased|decrease|decreased|rise|rose|risen|fall|fell|fallen|open|opened|"
        r"close|closed|break|broke|broken|fix|fixed|build|built|destroy|destroyed)\b", re.I),
    "iterative": re.compile(r"\b(?:again|once more|another time|yet again)\b", re.I),
    "additive": re.compile(r"\b(?:too|also|as well|either)\b", re.I),
    "scalar": re.compile(r"\b(?:even|only|merely|just)\b", re.I),
    "cleft": re.compile(r"\b(?:it (?:was|is) .{0,80}? that|what .{0,80}? (?:was|is))\b", re.I),
    "factive_nominal": re.compile(r"\bthe fact that\b", re.I),
}
TEMPORAL_SINCE = re.compile(
    r"\b(?:then|yesterday|today|tonight|last\s+(?:night|week|month|year|summer|"
    r"winter|spring|fall|autumn)|ago|previously|earlier|recently|childhood|"
    r"for\s+\d+\s+(?:years?|months?|weeks?|days?)|have\s+been|has\s+been|"
    r"had\s+been|was\s+born|were\s+born)\b", re.I)
MONTH = re.compile(
    r"^\s*(?:in\s+)?(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\b", re.I)
YEAR = re.compile(r"^\s*(?:in\s+)?(?:the\s+)?(?:1[6-9]\d{2}|20\d{2})s?\b", re.I)
HAVE_PERFECT = re.compile(
    r"\b(?:have|has|had)\s+(?:not\s+)?(?:\w+ed|\w+en|been)\b", re.I)
CONCESSIVE_ADJ = re.compile(
    r"\b(?:is|are|was|were)\s+(?:rich|poor|tall|short|young|old|smart|intelligent|"
    r"kind|nice|good|bad|happy|sad|strong|weak|right|wrong|true|false|important|"
    r"difficult|easy|possible|necessary|able|unable|aware|alive|dead|beautiful|"
    r"ugly|expensive|cheap|safe|dangerous)\b", re.I)
CONTRAST = re.compile(r"\b(?:but|however|yet|still|nevertheless|nonetheless)\b", re.I)
PROGRESSIVE = re.compile(
    r"\b(?:am|is|are|was|were|has been|have been|had been)\s+\w+ing\b", re.I)


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("\u2019", "'").split())


def join_hard_wrapped_lines(text: str) -> str:
    """Turn a single newline into a space, preserving blank-line paragraph breaks.

    The replacement keeps the character length unchanged, so every offset
    returned by ``sentence_spans`` still points into the original document.
    """
    return HARD_WRAP.sub(lambda match: " " * len(match.group(0)), text)


def clause_like(text: str) -> bool:
    tokens = TOKEN.findall(text)
    if len(tokens) < 2:
        return False
    if FINITE.search(text):
        return True
    if PAST_ING.search(text) and (SUBJECT.search(text) or re.search(r"\bthe\b", text, re.I)):
        return True
    if re.match(r"^\s*(?:i|you|he|she|it|we|they|who|that|which)\b", text, re.I):
        return True
    m = re.match(r"^\s*([A-Z][a-z]+)\s+([a-z]+)\b", text)
    if m and m.group(2) not in DETERMINERS and m.group(2) not in PREPOSITIONS:
        return True
    if len(tokens) >= 3 and tokens[-1].lower() in IRREGULAR_PAST:
        return True
    return False


def split_clauses(sentence: str, start: int, end: int):
    prefix, suffix = sentence[:start], sentence[end:]
    initial = not re.search(r"[A-Za-z0-9]", prefix)
    if initial:
        sep = re.search(r"[,;:]", suffix)
        if sep:
            comp, main = suffix[:sep.start()], suffix[sep.end():]
            reliable = bool(TOKEN.findall(main))
        else:
            comp, main, reliable = suffix, "", False
    else:
        comp, main = suffix, prefix
        reliable = bool(TOKEN.findall(prefix))
    return comp.strip(), main.strip(), initial, reliable


def matrix_features(main: str, sentence: str, reliable: bool):
    negated = bool(NEGATION.search(main)) if reliable else False
    interrogative = sentence.strip().endswith("?")
    modal = bool(MODAL.search(main)) if reliable else False
    return negated, interrogative, modal


def embedded_features(comp: str):
    kinds = [kind for kind, pattern in EMBEDDED.items() if pattern.search(comp)]
    return kinds


def classify_since(sentence: str, start: int, end: int, comp: str, main: str) -> str:
    following = sentence[end:end + 140]
    if YEAR.match(following) or MONTH.match(following):
        return "temporal"
    if TEMPORAL_SINCE.search(following[:100]):
        return "temporal"
    if re.search(r"\bever\s*$", sentence[:start], re.I):
        return "temporal"
    if re.search(r"\b(?:years?|months?|weeks?|days?|hours?|decades?|centuries?)\s+since\b",
                 sentence[max(0, start - 30):end], re.I):
        return "temporal"
    # "since I was a child" / "since the war" are time points; "since the war
    # ended" is a reason clause.  A following verb marks the reason reading.
    if re.match(r"^\s*(?:i|he|she|we|they|you)\s+(?:was|were)\b", following, re.I):
        return "temporal"
    if (re.match(r"^\s*(?:a|an|the)\s+\w+", following, re.I)
            and not re.search(r"\b\w+(?:ed|ing)\b", following[:50])):
        return "temporal"
    # "since my first visit" is a time point; "since his voice was ..." is causal.
    possessive = re.match(r"^\s*(?:my|his|her|their|our|your|its)\s+\w+(?:\s+\w+){0,3}",
                          following, re.I)
    if possessive and not re.search(
            r"\b(?:is|are|was|were|has|have|had|will|would|can|could|do|does|did)\b",
            possessive.group(), re.I):
        return "temporal"
    return "causal"


def classify_while(comp: str, main: str) -> str:
    if PROGRESSIVE.search(comp):
        return "temporal"
    if CONTRAST.search(main) or CONCESSIVE_ADJ.search(comp):
        return "concessive"
    return "temporal"


def classify_as(sentence: str, start: int, end: int, comp: str, main: str):
    suffix = sentence[end:end + 50]
    before = sentence[max(0, start - 14):start].lower()
    blockers = re.match(
        r"^\s*(?:well|if|though|to|for|of|regards|far|long|soon|much|many|usual|"
        r"always|before|a result|well as)\b", suffix, re.I)
    if re.search(r"\b(?:such|same)\s+$", before) or blockers:
        return "prepositional"
    if re.search(r"\bas\s+(?:\w+)\s+as\b", sentence[start:start + 50], re.I):
        return "comparative"
    if not clause_like(comp):
        return "prepositional"
    if re.search(r"\b(?:was|were|is|are|am)\s+(?:tired|unable|able|happy|sad|angry|"
                 r"sick|ill|late|ready|willing|reluctant|afraid|aware|sure|certain|"
                 r"concerned|worried|surprised|shocked|disappointed|pleased|proud|"
                 r"ashamed|busy|free|young|old|poor|rich)\b", comp, re.I):
        return "causal"
    if re.search(r"\b(?:knew|realized|thought|believed|wanted|needed|hoped|felt|"
                 r"had to|was going to)\b", comp, re.I):
        return "causal"
    return "temporal"


def classify_trigger(entry, sentence: str, start: int, end: int, comp: str, main: str):
    trigger = entry["trigger"]
    if trigger == "since":
        return classify_since(sentence, start, end, comp, main)
    if trigger == "while":
        return classify_while(comp, main)
    if trigger == "as":
        return classify_as(sentence, start, end, comp, main)
    return entry["senses"][0]


def exclusion_reason(entry, sentence: str, start: int, end: int, comp: str, main: str, sense: str):
    trigger = entry["trigger"]
    suffix = sentence[end:]
    if not TOKEN.findall(comp):
        return "empty_complement"
    if trigger == "as":
        if sense == "prepositional":
            return "prepositional"
    if trigger == "for":
        before = sentence[:start].rstrip()
        if not before.endswith((",", ";")):
            return "prepositional"
        if re.match(r"^\s*(?:example|instance|the first time|now|once|all|good|sure|"
                    r"real|free|fun|a while|years|the sake of|the purpose of|"
                    r"this reason|these reasons|some reason|one thing|that matter|"
                    r"the most part|the time being|a change|better or worse)\b", suffix, re.I):
            return "idiomatic"
        if not clause_like(comp):
            return "prepositional"
    if trigger == "in that":
        # Factive "in that" takes a clause.  Demonstrative/prepositional uses
        # ("in that case", "in that building", "in that, ...") do not start with
        # a clause subject, so require a pronoun/determiner/expletive right after.
        if not re.match(r"^\s*(?:i|you|he|she|it|we|they|the|a|an|this|that|"
                        r"these|those|there)\b", suffix, re.I):
            return "prepositional"
        if not clause_like(comp):
            return "prepositional"
    if trigger == "notwithstanding":
        if not re.match(r"^\s*(?:that|i|you|he|she|it|we|they)\b", suffix, re.I):
            return "prepositional"
    if trigger == "once":
        if re.search(r"\b(?:once again|once more|at once|once upon a time|once a "
                     r"(?:week|month|year|day)|once every|once in a while|all at once|"
                     r"once and for all)\b", sentence, re.I):
            return "adverbial"
        if not clause_like(comp):
            return "prepositional"
    if trigger == "though":
        if not TOKEN.findall(suffix.replace(",", " ").strip()):
            return "sentence_final_adverb"
        if not clause_like(comp):
            return "nonclausal"
    if trigger == "if":
        if re.match(r"^\s*(?:any|not|so|needed|necessary|possible|applicable|you\s+"
                    r"(?:like|will|ask|know|want|see|mean)|i(?:'m|\s+am)\s+not\s+"
                    r"mistaken|i\s+(?:recall|remember|may\s+say)|at\s+all|ever|only|"
                    r"just|still|even|then|also|the\s+(?:case|contrary|alternative))\b",
                    suffix, re.I):
            return "idiomatic_fragment"
        if not clause_like(comp):
            return "idiomatic_fragment"
    if trigger == "because":
        if re.match(r"^\s*of\b", suffix, re.I):
            return "prepositional"
        if not clause_like(comp):
            return "prepositional"
    if trigger == "since" and sense == "temporal" and not clause_like(comp):
        return "prepositional"
    if trigger in {"before", "after", "until", "when", "whenever", "as soon as",
                   "by the time", "provided that", "as long as",
                   "so long as", "on condition that", "in case", "lest", "so that",
                   "in order that", "although", "even though", "much as", "whereas",
                   "given that", "seeing that", "seeing as", "now that", "inasmuch as",
                   "in as much as", "insofar as", "in so far as", "considering that",
                   "knowing that", "being that", "due to the fact that",
                   "owing to the fact that", "in view of the fact that",
                   "on account of the fact that", "on the grounds that",
                   "for the reason that", "despite the fact that",
                   "in spite of the fact that", "unless", "even if", "as though",
                   "as if"}:
        if not clause_like(comp):
            return "prepositional"
    if trigger == "in case" and re.match(r"^\s*of\b", suffix, re.I):
        return "prepositional"
    if trigger == "much less":
        before = sentence[:start].rstrip()
        if not before.endswith(",") and not NEGATION.search(before):
            return "comparative"
    if trigger == "when":
        if sentence.strip().endswith("?") and re.match(r"^\s*when\b", sentence, re.I):
            return "interrogative"
    return None


def background_score(initial: bool, comp: str, main: str, reliable: bool, kinds):
    score = 0.0
    if initial:
        score += 0.30
    if kinds:
        score += 0.35
    if clause_like(comp):
        score += 0.20
    if reliable and len(TOKEN.findall(main)) >= 2:
        score += 0.15
    return min(score, 1.0)


def hit_status(prior: float, projection: bool, background: float) -> str:
    if prior >= 1 and projection and background >= 0.5:
        return "likely_presupposition"
    if prior >= 1:
        return "candidate_presupposition"
    if prior == 0:
        return "ambiguous_control"
    return "non_presuppositional_control"


def build_matcher(lexicon):
    phrases = {}
    alternatives = []
    for entry in lexicon["triggers"]:
        phrase = entry["trigger"]
        phrases[phrase] = entry
        alternatives.append(re.escape(phrase).replace(r"\ ", r"\s+"))
    alternatives.sort(key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(alternatives) + r")\b", re.I)
    return pattern, phrases


def sentence_hits(sentence: str, matcher, phrases):
    pattern, _ = matcher, phrases
    out = []
    for match in pattern.finditer(sentence):
        raw = normalize(match.group())
        entry = phrases.get(raw)
        if entry is None:
            continue
        start, end = match.start(), match.end()
        comp, main, initial, reliable = split_clauses(sentence, start, end)
        sense = classify_trigger(entry, sentence, start, end, comp, main)
        reason = exclusion_reason(entry, sentence, start, end, comp, main, sense)
        if reason:
            out.append({"trigger": entry["trigger"], "excluded": reason, "sentence": sentence})
            continue
        prior = float(entry.get("sense_priors", {}).get(sense, entry.get("prior", 0)))
        negated, interrogative, modal = matrix_features(main, sentence, reliable)
        kinds = embedded_features(comp)
        background = background_score(initial, comp, main, reliable, kinds)
        projection = negated or interrogative or modal
        out.append({
            "trigger": entry["trigger"],
            "group": entry["group"],
            "trigger_class": entry["class"],
            "sense": sense,
            "presupposition_prior": prior,
            "trigger_char_span": [start, end],
            "complement": comp,
            "main_clause": main,
            "sentence_initial": initial,
            "main_clause_reliable": reliable,
            "matrix_negated": negated,
            "matrix_interrogative": interrogative,
            "matrix_modal": modal,
            "projection_context": projection,
            "embedded_trigger_kinds": kinds,
            "embedded_trigger": bool(kinds),
            "clause_like_complement": clause_like(comp),
            "background_score": round(background, 3),
            "presupposition_status": hit_status(prior, projection, background),
        })
    return out


def extract_document_hits(text: str, matcher, phrases):
    text = join_hard_wrapped_lines(text)
    if not matcher.search(text):
        return [], 0
    spans = sentence_spans(text)
    if not spans:
        return [], 0
    records = []
    for index, (start, end) in enumerate(spans):
        if end - start > MAX_SENTENCE_CHARS:
            continue
        sentence = text[start:end]
        for hit in sentence_hits(sentence, matcher, phrases):
            if hit.get("excluded"):
                continue
            record = {
                **hit,
                "sentence": sentence,
                "sentence_index": index,
                "sentence_document_char_span": [start, end],
                "context_before": text[spans[index - 1][0]:spans[index - 1][1]] if index else "",
                "context_after": text[spans[index + 1][0]:spans[index + 1][1]]
                if index + 1 < len(spans) else "",
            }
            records.append(record)
    return records, len(spans)


def write_json(path: Path, obj, retries: int = 10) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".part")
    for _ in range(retries):
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.5)
    path.write_text(text, encoding="utf-8")


def load_lexicon(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    triggers = data.get("triggers") or []
    if not triggers:
        raise ValueError(f"No triggers in lexicon: {path}")
    for entry in triggers:
        if not entry.get("trigger"):
            raise ValueError("Every trigger needs a 'trigger' field")
        entry.setdefault("sense_priors", {entry["trigger"]: entry.get("prior", 0)})
    return data


def process_shard(args):
    index, shard_path, out_root, max_docs, lexicon_path, sample_hits = args
    started = time.time()
    path = Path(shard_path)
    out = Path(out_root) / "shards" / f"{index:04d}"
    done = out / "stats.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    lexicon = load_lexicon(Path(lexicon_path))
    matcher, phrases = build_matcher(lexicon)

    counts = Counter()
    triggers = Counter()
    sources = Counter()
    written = Counter()
    detail = defaultdict(lambda: {
        "senses": Counter(), "status": Counter(), "projection": 0, "negated": 0,
        "interrogative": 0, "modal": 0, "embedded": 0, "initial": 0,
        "clause_like": 0, "bg_sum": 0.0, "prior_sum": 0.0,
    })
    with gzip.open(path, "rb") as src, (out / "hits.jsonl.part").open("wb") as dst:
        for line_number, line in enumerate(src, 1):
            counts["documents"] += 1
            if max_docs and counts["documents"] > max_docs:
                counts["documents"] -= 1
                break
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                counts["invalid_json"] += 1
                continue
            text = doc.get("text") or ""
            if not isinstance(text, str):
                counts["documents_without_text"] += 1
                continue
            counts["text_characters"] += len(text)
            records, sentence_count = extract_document_hits(text, matcher, phrases)
            counts["sentences_scanned"] += sentence_count
            if not records:
                continue
            counts["documents_with_hits"] += 1
            counts["hits"] += len(records)
            source = doc.get("source", "unknown")
            sources[source] += 1
            meta = doc.get("metadata") or {}
            for record in records:
                trigger = record["trigger"]
                triggers[trigger] += 1
                item = detail[trigger]
                item["senses"][record["sense"]] += 1
                item["status"][record["presupposition_status"]] += 1
                item["projection"] += int(record["projection_context"])
                item["negated"] += int(record["matrix_negated"])
                item["interrogative"] += int(record["matrix_interrogative"])
                item["modal"] += int(record["matrix_modal"])
                item["embedded"] += int(record["embedded_trigger"])
                item["initial"] += int(record["sentence_initial"])
                item["clause_like"] += int(record["clause_like_complement"])
                item["bg_sum"] += record["background_score"]
                item["prior_sum"] += record["presupposition_prior"]
                if written[trigger] >= sample_hits:
                    continue
                written[trigger] += 1
                record_id = hashlib.sha256(
                    f"{index}:{line_number}:{record['sentence_index']}:"
                    f"{trigger}:{record['trigger_char_span'][0]}".encode()
                ).hexdigest()[:24]
                payload = {
                    "record_id": record_id,
                    "dataset": "allenai/dolma",
                    "dataset_version": "v1_5r2",
                    "document_id": doc.get("id"),
                    "source": source,
                    "shard": path.name,
                    "shard_index": index,
                    "line_number": line_number,
                    "source_provenance": meta.get("provenance"),
                    "source_url": meta.get("url", meta.get("warc_url")),
                    **record,
                }
                dst.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))

    (out / "hits.jsonl.part").replace(out / "hits.jsonl")
    stats = {
        "index": index,
        "shard": path.name,
        "counts": dict(counts),
        "triggers": dict(triggers),
        "trigger_detail": {
            trigger: {
                "hits": triggers[trigger],
                **{key: value for key, value in item.items()
                   if key not in {"senses", "status"}},
                "senses": dict(item["senses"]),
                "status": dict(item["status"]),
            }
            for trigger, item in detail.items()
        },
        "sampled_hits": sum(written.values()),
        "sources": dict(sources),
        "seconds": round(time.time() - started, 2),
        "complete_gzip_read": not (max_docs and counts["documents"] >= max_docs),
    }
    write_json(done, stats)
    return stats


def run_self_test(lexicon):
    assert join_hard_wrapped_lines("a\nb\n\nc") == "a b\n\nc"
    assert join_hard_wrapped_lines("a\r\nb\r\n\r\nc") == "a  b\r\n\r\nc"
    matcher, phrases = build_matcher(lexicon)
    cases = [
        ("Although it rained, the festival was not cancelled.", "although", "concessive", True, False),
        ("Since the war ended, the economy has not recovered.", "since", "causal", True, False),
        ("Since I was a child, I have not been able to sleep.", "since", "temporal", True, False),
        ("Since 2010, the company has grown.", "since", None, False, True),
        ("When the war ended, the city was not rebuilt.", "when", "temporal", True, False),
        ("If it rains, the match will be cancelled.", "if", "conditional", False, False),
        ("The match was cancelled because it rained.", "because", "causal", False, False),
        ("While the war continued, the economy collapsed.", "while", "temporal", False, False),
        ("While John is rich, he is not happy.", "while", "concessive", True, False),
        ("As the sun rose, the fog lifted.", "as", "temporal", False, False),
        ("As he was tired, he left early.", "as", "causal", False, False),
        ("He is as tall as his brother.", "as", "comparative", False, False),
        ("John stayed home, for the roads were icy.", "for", "causal", False, False),
        ("He could not read the letter, let alone write a reply.", "let alone", "scalar", True, False),
        ("She left early so that she could catch the train.", "so that", "purpose", False, False),
        ("Once the war ended, the city was not rebuilt.", "once", "temporal", True, False),
        ("Once again, the team lost.", "once", None, False, True),
        ("In that he is a minor, he cannot vote.", "in that", "causal", True, False),
        ("In that case, we should leave.", "in that", None, False, True),
    ]
    failures = 0
    for sentence, trigger, sense, projection, excluded in cases:
        hits = [h for h in sentence_hits(sentence, matcher, phrases)
                if h["trigger"] == trigger]
        if excluded:
            ok = bool(hits) and all(h.get("excluded") for h in hits)
        else:
            kept = [h for h in hits if not h.get("excluded")]
            ok = bool(kept) and any(h["sense"] == sense for h in kept)
            if ok and projection:
                ok = any(h["projection_context"] for h in kept if h["sense"] == sense)
        print(("PASS" if ok else "FAIL"), trigger, sense, "|", sentence)
        failures += 0 if ok else 1
    if failures:
        raise SystemExit(f"{failures} self-test case(s) failed")
    print(f"All {len(cases)} self-test cases passed")


def merge_and_summarize(out_root: Path, shard_paths, lexicon, args):
    pattern, phrases = build_matcher(lexicon)
    states = defaultdict(lambda: {
        "hits": 0, "senses": Counter(), "status": Counter(), "projection": 0,
        "negated": 0, "interrogative": 0, "modal": 0, "embedded": 0,
        "initial": 0, "clause_like": 0, "bg_sum": 0.0, "prior_sum": 0.0,
        "examples": [], "seen": set(),
    })
    corpus = Counter()
    combined = out_root / "hits.jsonl"
    with combined.with_suffix(".jsonl.part").open("wb") as dst:
        for index in range(len(shard_paths)):
            shard_dir = out_root / "shards" / f"{index:04d}"
            hits_path = shard_dir / "hits.jsonl"
            stats_path = shard_dir / "stats.json"
            if stats_path.exists():
                stats = json.loads(stats_path.read_text(encoding="utf-8"))
                corpus.update(stats.get("counts", {}))
                for trigger, detail in (stats.get("trigger_detail") or {}).items():
                    state = states[trigger]
                    state["hits"] += detail.get("hits", 0)
                    state["senses"].update(detail.get("senses") or {})
                    state["status"].update(detail.get("status") or {})
                    for key in ("projection", "negated", "interrogative", "modal",
                                "embedded", "initial", "clause_like"):
                        state[key] += detail.get(key, 0)
                    state["bg_sum"] += detail.get("bg_sum", 0.0)
                    state["prior_sum"] += detail.get("prior_sum", 0.0)
            if not hits_path.exists():
                continue
            with hits_path.open("rb") as src:
                for line in src:
                    dst.write(line)
                    record = json.loads(line)
                    state = states[record["trigger"]]
                    key = normalize(record["sentence"])[:160]
                    if key in state["seen"]:
                        continue
                    example_score = (
                        2 * int(record["presupposition_status"] == "likely_presupposition")
                        + int(record["projection_context"])
                        + int(record["embedded_trigger"])
                        + 0.5 * int(record["sentence_initial"])
                        + record["background_score"]
                    )
                    examples = state["examples"]
                    if len(examples) < 8:
                        examples.append([example_score, record])
                        state["seen"].add(key)
                    else:
                        worst = min(range(len(examples)), key=lambda i: examples[i][0])
                        if example_score > examples[worst][0]:
                            state["seen"].discard(normalize(examples[worst][1]["sentence"])[:160])
                            examples[worst] = [example_score, record]
                            state["seen"].add(key)
    combined.with_suffix(".jsonl.part").replace(combined)

    ranking = []
    for trigger, state in states.items():
        entry = phrases[trigger]
        prior = max(float(v) for v in entry["sense_priors"].values())
        hits = state["hits"]
        rates = {
            "projection_context": state["projection"] / hits,
            "matrix_negated": state["negated"] / hits,
            "matrix_interrogative": state["interrogative"] / hits,
            "matrix_modal": state["modal"] / hits,
            "embedded_trigger": state["embedded"] / hits,
            "sentence_initial": state["initial"] / hits,
            "clause_like_complement": state["clause_like"] / hits,
        }
        background_mean = state["bg_sum"] / hits
        score = 0.5 * int(prior > 0) + 0.3 * rates["projection_context"] + 0.2 * background_mean
        if prior > 0:
            if hits < args.min_hits:
                verdict = "insufficient_evidence"
            elif score >= args.min_score:
                verdict = "supported_presupposition_trigger"
            else:
                verdict = "candidate_needs_review"
        elif prior == 0:
            verdict = "ambiguous_control"
        else:
            verdict = "non_presuppositional_control"
        examples = sorted(state["examples"], key=lambda pair: pair[0], reverse=True)
        ranking.append({
            "trigger": trigger,
            "group": entry["group"],
            "trigger_class": entry["class"],
            "prior": prior,
            "hits": hits,
            "senses": dict(state["senses"]),
            "status_counts": dict(state["status"]),
            "rates": {key: round(value, 4) for key, value in rates.items()},
            "background_score_mean": round(background_mean, 4),
            "evidence_score": round(score, 4),
            "verdict": verdict,
            "examples": [
                {
                    "sentence": record["sentence"],
                    "complement": record["complement"],
                    "main_clause": record["main_clause"],
                    "sense": record["sense"],
                    "matrix_negated": record["matrix_negated"],
                    "matrix_interrogative": record["matrix_interrogative"],
                    "matrix_modal": record["matrix_modal"],
                    "projection_context": record["projection_context"],
                    "embedded_trigger_kinds": record["embedded_trigger_kinds"],
                    "background_score": record["background_score"],
                    "source": record["source"],
                    "document_id": record["document_id"],
                }
                for _, record in examples
            ],
        })
    ranking.sort(key=lambda item: (item["evidence_score"], item["hits"]), reverse=True)

    summary = {
        "status": "complete",
        "config": {
            "dataset": "allenai/dolma",
            "dataset_version": "v1_5r2",
            "shards": [path.name for path in shard_paths],
            "max_docs_per_shard": args.max_docs,
            "min_hits": args.min_hits,
            "min_evidence_score": args.min_score,
            "sample_hits_per_trigger_per_shard": args.sample_hits,
            "lexicon": Path(args.lexicon).name,
            "lexicon_sha256": hashlib.sha256(Path(args.lexicon).read_bytes()).hexdigest(),
            "feature_version": "conjunction-presupposition-v1",
        },
        "corpus": dict(corpus),
        "trigger_ranking": ranking,
        "supported_triggers": [
            item["trigger"] for item in ranking
            if item["verdict"] == "supported_presupposition_trigger"
        ],
        "candidate_triggers": [
            item["trigger"] for item in ranking
            if item["verdict"] in {"candidate_needs_review", "insufficient_evidence"}
        ],
        "ambiguous_controls": [
            item["trigger"] for item in ranking if item["verdict"] == "ambiguous_control"
        ],
        "non_presuppositional_controls": [
            item["trigger"] for item in ranking
            if item["verdict"] == "non_presuppositional_control"
        ],
        "out_of_scope": [
            "Focus particles (even, only, too, also, again) are classic presupposition triggers but are not conjunctions.",
            "Cleft constructions and factive verbs are used only as embedded-trigger cues inside the connective's complement.",
        ],
        "limits": [
            "Projection context is a distributional proxy (matrix negation/interrogation/modal), not a proof that the complement survives.",
            "Sense disambiguation for since/as/while is heuristic; inspect the retained examples before annotation.",
            "Background score combines sentence-initial position, clause-likeness, and embedded triggers; it is not a semantic label.",
            "Counts cover only the processed Dolma shards (or the max_docs sample), not the full pretraining corpus.",
            "Candidates still require manual semantic validation against the projection and cancellability diagnostics.",
        ],
    }
    write_json(out_root / "summary.json", summary)
    with (out_root / "ranking.tsv").open("w", encoding="utf-8") as handle:
        handle.write("trigger\tgroup\tclass\tprior\thits\tprojection_rate\t"
                     "negated_rate\tinterrogative_rate\tmodal_rate\tembedded_rate\t"
                     "initial_rate\tbackground_mean\tevidence_score\tverdict\n")
        for item in ranking:
            rates = item["rates"]
            handle.write(
                f"{item['trigger']}\t{item['group']}\t{item['trigger_class']}\t"
                f"{item['prior']:g}\t{item['hits']}\t{rates['projection_context']:.4f}\t"
                f"{rates['matrix_negated']:.4f}\t{rates['matrix_interrogative']:.4f}\t"
                f"{rates['matrix_modal']:.4f}\t{rates['embedded_trigger']:.4f}\t"
                f"{rates['sentence_initial']:.4f}\t{item['background_score_mean']:.4f}\t"
                f"{item['evidence_score']:.4f}\t{item['verdict']}\n"
            )
    return summary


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


def main():
    parser = argparse.ArgumentParser(
        description="Mine conjunction/connective presupposition candidates from Dolma shards")
    parser.add_argument("--lexicon", default=str(ROOT / "conjunctions.json"))
    parser.add_argument("--shards", default=str(REPO / "filter" / "sources" / "data_shards_103.txt"),
                        help="Newline-separated shard filenames or URLs")
    parser.add_argument("--data-dir", default=str(REPO / "data"))
    parser.add_argument("--output", default=str(REPO / "results" / "presupposition_conjunctions"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=0,
                        help="Documents per shard; 0 means the whole shard")
    parser.add_argument("--min-hits", type=int, default=10)
    parser.add_argument("--min-score", type=float, default=0.60)
    parser.add_argument("--sample-hits", type=int, default=20,
                        help="Maximum sampled records per trigger per shard")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    lexicon_path = Path(args.lexicon).resolve()
    lexicon = load_lexicon(lexicon_path)
    if args.self_test:
        run_self_test(lexicon)
        return

    shard_paths = resolve_shards(Path(args.shards), Path(args.data_dir), args.max_shards)
    missing = [str(path) for path in shard_paths if not path.exists()]
    if missing:
        raise SystemExit(f"Missing shard(s): {missing[:3]} ... ({len(missing)} total)")

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": "allenai/dolma",
        "dataset_version": "v1_5r2",
        "shards": [path.name for path in shard_paths],
        "max_docs_per_shard": args.max_docs,
        "sample_hits_per_trigger_per_shard": args.sample_hits,
        "lexicon_sha256": hashlib.sha256(lexicon_path.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "feature_version": "conjunction-presupposition-v1",
    }
    config_path = out_root / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old != config:
            raise RuntimeError("Existing output has a different configuration; choose a new output directory")
    write_json(config_path, config)

    began = time.time()
    items = [(index, str(path), str(out_root), args.max_docs, str(lexicon_path),
              args.sample_hits)
             for index, path in enumerate(shard_paths)]
    completed = []

    def record(stats):
        completed.append(stats)
        aggregate = Counter()
        for item in completed:
            aggregate.update(item["counts"])
        progress = {
            "status": "running",
            "completed_shards": len(completed),
            "total_shards": len(shard_paths),
            "elapsed_seconds": round(time.time() - began),
            "counts": dict(aggregate),
        }
        write_json(out_root / "progress.json", progress)
        print(json.dumps(progress), flush=True)

    if args.workers <= 1:
        for item in items:
            record(process_shard(item))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process_shard, item) for item in items]
            for future in concurrent.futures.as_completed(futures):
                record(future.result())

    summary = merge_and_summarize(out_root, shard_paths, lexicon, args)
    summary["elapsed_seconds"] = round(time.time() - began)
    write_json(out_root / "summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "output": str(out_root),
        "supported_triggers": summary["supported_triggers"],
        "candidate_triggers": summary["candidate_triggers"],
        "corpus": summary["corpus"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
