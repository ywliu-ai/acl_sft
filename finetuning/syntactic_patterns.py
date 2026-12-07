# -*- coding: utf-8 -*-
"""
syntactic_patterns.py — 三类论辩句法结构的识别核心
==================================================

P1  [结论], because/as/since/given that/... [主体] assumes/... [假设]
P2  [结论], if [假设]
P3  [假设], therefore [结论]

识别在 ``原文段落`` 上先断句、再按小句分析，不依赖表中已有的
``premise`` / ``conclusion`` 切分（那两列只覆盖 because 类连接词，且常跨句混入噪声）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# 词表
# --------------------------------------------------------------------------- #

#: P1 的原因连接词（长词优先）
BECAUSE_CONNECTORS = [
    # 一档：安全扩充
    "in view of the fact that",
    "on account of the fact that",
    "owing to the fact that",
    "due to the fact that",
    "on the grounds that",
    "for the reason that",
    "in as much as",
    "insofar as",
    "in so far as",
    "inasmuch as",
    "considering that",
    "knowing that",
    "seeing that",
    "seeing as",
    "being that",
    "by reason of",
    "given that",
    "in that",
    "now that",
    "because",
    "since",
    "as",
    # 二档：口语/宽松用法（在 match_p1 中另有额外约束）
    "cause",
    "cos",
    "cuz",
    "coz",
    "for",
]

#: 假设义动词 -> 屈折变化
ASSUME_VERBS = {
    # 原有
    "assume": r"assum(?:e|es|ed|ing)",
    "hypothesize": r"hypothes(?:ize|izes|ized|izing|ise|ises|ised|ising)",
    "believe": r"believ(?:e|es|ed|ing)",
    "imply": r"impl(?:y|ies|ied|ying)",
    "expect": r"expect(?:s|ed|ing)?",
    "think": r"think(?:s|ing)?|thought",
    "suppose": r"suppos(?:e|es|ed|ing)",
    "presuppose": r"presuppos(?:e|es|ed|ing)",
    "entail": r"entail(?:s|ed|ing)?",
    "premise": r"premis(?:e|es|ed|ing)",
    "suggest": r"suggest(?:s|ed|ing)?",
    "indicate": r"indicat(?:e|es|ed|ing)",
    "mean": r"mean(?:s|ing)?|meant",
    "presume": r"presum(?:e|es|ed|ing)",
    # 一档：明示假设/推测/归因
    "posit": r"posit(?:s|ed|ing)?",
    "postulate": r"postulat(?:e|es|ed|ing)",
    "conjecture": r"conjectur(?:e|es|ed|ing)",
    "surmise": r"surmis(?:e|es|ed|ing)",
    "theorize": r"theor(?:ize|izes|ized|izing|ise|ises|ised|ising)",
    "speculate": r"speculat(?:e|es|ed|ing)",
    "infer": r"infer(?:s|red|ring)?",
    "deduce": r"deduc(?:e|es|ed|ing)",
    "gather": r"gather(?:s|ed|ing)?",
    "reckon": r"reckon(?:s|ed|ing)?",
    "claim": r"claim(?:s|ed|ing)?",
    "assert": r"assert(?:s|ed|ing)?",
    "contend": r"contend(?:s|ed|ing)?",
    "maintain": r"maintain(?:s|ed|ing)?",
    "hold": r"hold(?:s|ing)?|held",
    "allege": r"alleg(?:e|es|ed|ing)",
    "deem": r"deem(?:s|ed|ing)?",
    "consider": r"consider(?:s|ed|ing)?",
    "regard": r"regard(?:s|ed|ing)?",
    "view": r"view(?:s|ed|ing)?",
    "interpret": r"interpret(?:s|ed|ing)?",
    "construe": r"constru(?:e|es|ed|ing)",
    "signal": r"signal(?:s|ed|led|ing|ling)?",
    "intimate": r"intimat(?:e|es|ed|ing)",
    "connote": r"connot(?:e|es|ed|ing)",
    "denote": r"denot(?:e|es|ed|ing)",
    "signify": r"signif(?:y|ies|ied|ying)",
    "attest": r"attest(?:s|ed|ing)?",
    "demonstrate": r"demonstrat(?:e|es|ed|ing)",
    "show": r"show(?:s|ed|ing)?|shown",
    "reveal": r"reveal(?:s|ed|ing)?",
    "establish": r"establish(?:es|ed|ing)?",
    "confirm": r"confirm(?:s|ed|ing)?",
    "corroborate": r"corroborat(?:e|es|ed|ing)",
    "substantiate": r"substantiat(?:e|es|ed|ing)",
    "support": r"support(?:s|ed|ing)?",
    # 二档：更泛的陈述/解读（噪声较高）
    "say": r"say(?:s|ing)?|said",
    "state": r"stat(?:e|es|ed|ing)",
    "write": r"writ(?:e|es|ing)|wrote|written",
    "note": r"not(?:e|es|ed|ing)",
    "observe": r"observ(?:e|es|ed|ing)",
    "remark": r"remark(?:s|ed|ing)?",
    "comment": r"comment(?:s|ed|ing)?",
    "explain": r"explain(?:s|ed|ing)?",
    "argue": r"argu(?:e|es|ed|ing)",
    "guess": r"guess(?:es|ed|ing)?",
    "suspect": r"suspect(?:s|ed|ing)?",
    "read": r"read(?:s|ing)?",
    "take": r"tak(?:e|es|en|ing)|took",
    "understand": r"understand(?:s|ing)?|understood",
    "prove": r"prov(?:e|es|en|ing)|proved",
    "validate": r"validat(?:e|es|ed|ing)",
    "verify": r"verif(?:y|ies|ied|ying)",
    "evidence": r"evidenc(?:e|es|ed|ing)",
    "point to": r"point(?:s|ed|ing)?\s+to",
    "hint": r"hint(?:s|ed|ing)?",
    "insinuate": r"insinuat(?:e|es|ed|ing)",
    "avow": r"avow(?:s|ed|ing)?",
    "profess": r"profess(?:es|ed|ing)?",
    "declare": r"declar(?:e|es|ed|ing)",
    "conclude": r"conclud(?:e|es|ed|ing)",
}

#: 假设义名词（只在带 that 从句时算命中）
ASSUME_NOUNS = {
    # 原有
    "assumption": r"assumptions?",
    "hypothesis": r"hypothes(?:is|es)",
    "belief": r"beliefs?",
    "presupposition": r"presuppositions?",
    "premise": r"premises?",
    "presumption": r"presumptions?",
    "supposition": r"suppositions?",
    "suggestion": r"suggestions?",
    "indication": r"indications?",
    "expectation": r"expectations?",
    # 扩充
    "contention": r"contentions?",
    "claim": r"claims?",
    "assertion": r"assertions?",
    "argument": r"arguments?",
    "position": r"positions?",
    "notion": r"notions?",
    "idea": r"ideas?",
    "theory": r"theory|theories",
    "thesis": r"thesis|theses",
    "proposal": r"proposals?",
    "proposition": r"propositions?",
    "postulate": r"postulates?",
    "conjecture": r"conjectures?",
    "speculation": r"speculations?",
    "inference": r"inferences?",
    "implication": r"implications?",
    "interpretation": r"interpretations?",
    "understanding": r"understandings?",
    "perception": r"perceptions?",
    "finding": r"findings?",
    "sign": r"signs?",
    "signal": r"signals?",
    "hint": r"hints?",
}

#: 可带 that / to 补足语的动词
CLAUSE_VERBS = {
    "assume", "hypothesize", "believe", "suppose", "presuppose",
    "think", "expect", "presume", "suggest", "indicate", "mean",
    "imply", "entail", "premise",
    # 扩充
    "posit", "postulate", "conjecture", "surmise", "theorize", "speculate",
    "infer", "deduce", "gather", "reckon", "claim", "assert", "contend",
    "maintain", "hold", "allege", "deem", "consider", "regard", "view",
    "interpret", "construe", "signal", "intimate", "connote", "denote",
    "signify", "attest", "demonstrate", "show", "reveal", "establish",
    "confirm", "corroborate", "substantiate", "support", "say", "state",
    "write", "note", "observe", "remark", "comment", "explain", "argue",
    "guess", "suspect", "read", "take", "understand", "prove", "validate",
    "verify", "evidence", "hint", "insinuate", "avow", "profess",
    "declare", "conclude",
}

#: ``as`` 后接这些词时不是原因连接词
AS_BLOCKERS = {
    "if", "though", "well", "long", "soon", "much", "far", "many",
    "a", "an", "the", "to", "for", "such", "of", "opposed", "regards",
    "against", "usual", "always", "yet", "stands", "things", "matters",
}

#: ``for`` 作介词时的常见搭配（不是原因连词）
FOR_BLOCKER_RE = re.compile(
    r"^(?:example|instance|now|once|sure|all|good|free|the\s+first|"
    r"a\s+(?:while|moment|long|few)|years?|months?|days?|weeks?|hours?|"
    r"minutes?|him|her|them|us|me|you|it)\b",
    re.I,
)

#: ``in that`` 多为「在那个……方面」的介词短语
IN_THAT_BLOCKER_RE = re.compile(
    r"^(?:case|way|sense|respect|regard|context|area|field|region|part|"
    r"country|city|period|year|time|instance|matter|situation)\b",
    re.I,
)

#: 无人称被动/存在句：「it is assumed that」「there is an assumption that」
IMPERSONAL_BE_RE = re.compile(
    r"\b(?:it|there)\s+(?:is|was|has\s+been|had\s+been|can\s+be|could\s+be|"
    r"may\s+be|might\s+be|must\s+be|should\s+be)\s+"
    r"(?:(?:often|widely|generally|commonly|usually|sometimes|also|still|"
    r"frequently|typically)\s+)?(?:an?\s+|the\s+|no\s+|any\s+)?$",
    re.I,
)

#: 普通被动（women are assumed to ...）不算 [主体] assumes；仅用于判定是否要跳过
BE_BEFORE_RE = re.compile(
    r"\b(?:is|are|was|were|am|be|been|being|isn't|aren't|"
    r"wasn't|weren't)\s+(?:\w+\s+){0,2}$",
    re.I,
)

#: ``, if`` 后接这些短语时不是条件假设（短语级）
IF_BLOCKER_RE = re.compile(
    r"^(?:"
    r"you\s+(?:like|will|ask|know|want|see|mean)|"
    r"i(?:'m|\s+am)\s+not\s+mistaken|i\s+(?:recall|remember|may\s+say)|"
    r"anything|any\b|not\b|only|ever|at\s+all|so\b|needed|necessary|"
    r"possible|applicable|given|taken|done|made|true|false|then|also|"
    r"just|still|even|well\b|passed|"
    r"that(?:\s+is|'s)?\s+(?:makes?\s+sense|true|right|correct|the\s+case)|"
    r"the\s+(?:case|contrary|alternative)"
    r")",
    re.I,
)

#: 结论小句不能以这些成分开头（多为状语/从属句片段）
FRAGMENT_START = {
    "in", "on", "at", "for", "with", "by", "after", "before", "when",
    "while", "even", "although", "though", "whereas", "and", "but",
    "or", "so", "yet", "if", "such", "like", "unlike", "despite",
}

#: 结论小句不能以这些成分结尾（说明话没说完）
FRAGMENT_END = {
    "is", "are", "was", "were", "be", "been", "am", "and", "but", "or",
    "to", "of", "that", "which", "who", "whom", "whose", "the", "a",
    "an", "not", "very", "more", "most", "also", "only", "just",
}

#: 有限动词 / 情态动词线索
FINITE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|am|has|have|had|does|do|did|"
    r"can|could|will|would|shall|should|may|might|must|ought|need|needs|"
    r"seems?|appears?|remains?|becomes?|"
    r"\w+(?:s|ed))\b",
    re.I,
)

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc",
    "e.g", "i.e", "no", "inc", "ltd", "co", "u.s", "u.k", "a.m", "p.m",
    "fig", "al", "rev", "gen", "col", "capt", "lt", "sgt",
}

MAX_SENTENCE_CHARS = 1200

BE_FORMS = {
    "is", "are", "was", "were", "am", "be", "been", "being",
    "isn't", "aren't", "wasn't", "weren't", "ain't",
}

DETERMINERS = {
    "the", "a", "an", "this", "that", "these", "those", "his", "her",
    "their", "its", "any", "no", "every", "my", "our", "your",
}

#: P3 的「结论」应以主语性成分开头
SUBJECT_START_RE = re.compile(
    r"^(?:it|they|we|you|he|she|i|this|that|these|those|there|"
    r"the|a|an|his|her|their|its|my|our|your|"
    r"many|most|some|all|every|no|women|men|people|one|two|three)\b",
    re.I,
)

#: 出现在上一句开头时，上一句不宜当结论
DISCOURSE_MARKERS = {
    "however", "therefore", "thus", "hence", "so", "but", "and", "yet",
    "also", "moreover", "furthermore", "nevertheless", "still", "then",
}

#: 转写稿噪声（连续破折号停顿时直接跳过）
TRANSCRIPT_NOISE = re.compile(r"\s--\s", re.I)


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #

@dataclass
class Match:
    pattern: str            # P1 / P2 / P3
    pattern_name: str
    order: str              # conclusion_then_premise / premise_then_conclusion
    connector: str
    connector_kind: str     # because_family / if / therefore
    predicate: str          # 命中的假设义谓词
    lemma: str
    predicate_type: str     # verb / noun
    strength: str           # strong / medium / weak
    conclusion: str
    hypothesis: str
    evidence: str
    sentence_index: int


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #

def normalize(text: str) -> str:
    """统一空白与引号，便于正则处理。"""
    if not text:
        return ""
    text = text.replace("\u00a0", " ")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


def _ends_with_abbreviation(text: str) -> bool:
    tokens = text.rstrip("\"'”“)]").split()
    if not tokens:
        return False
    last = tokens[-1].lower().strip(".,;:!?")
    return last in ABBREVIATIONS or (len(last) == 1 and last.isalpha())


def split_sentences(text: str) -> list[str]:
    """轻量英文断句，并合并缩写造成的误断。"""
    text = normalize(text)
    if not text:
        return []
    raw = re.split(r"(?<=[.!?])[\"'”“)\]]?\s+(?=[\"'“”(\[*]?[A-Z0-9])", text)
    sentences: list[str] = []
    for chunk in raw:
        chunk = chunk.strip()
        if not chunk:
            continue
        if sentences and _ends_with_abbreviation(sentences[-1]):
            sentences[-1] = sentences[-1] + " " + chunk
        else:
            sentences.append(chunk)
    out: list[str] = []
    for s in sentences:
        if len(s) <= MAX_SENTENCE_CHARS:
            out.append(s)
        else:
            out.extend(s[i:i + MAX_SENTENCE_CHARS] for i in range(0, len(s), MAX_SENTENCE_CHARS))
    return out


def looks_like_clause(text: str) -> bool:
    """是否像一个命题小句：至少 2 词且含限定动词/情态动词。"""
    text = text.strip(" ,;:")
    if len(text.split()) < 2:
        return False
    return bool(FINITE_RE.search(text))


#: 强限定动词：助动词/情态动词、否定缩写、常见不规则过去式、-ed/-en 形式
STRONG_FINITE_RE = re.compile(
    r"\b(?:is|are|was|were|am|has|have|had|does|do|did|can|could|will|"
    r"would|shall|should|may|might|must|ought|cannot|"
    r"(?:do|does|did|is|are|was|were|have|has|had|would|should|could|"
    r"must|need|wo)n't|can't|ain't)\b"
    r"|\b(?:said|made|took|given|gave|went|gone|came|saw|seen|knew|known|"
    r"got|gotten|found|thought|told|became|begun|began|brought|held|kept|"
    r"left|led|met|paid|ran|rose|sent|set|spoke|spoken|stood|won|wrote|"
    r"written|grew|grown|fell|fallen|felt|lost|meant|built|bought|caught|"
    r"chose|chosen|drew|drawn|drove|driven|ate|eaten|broke|broken|heard|"
    r"hit|put|read|sold|spent|taught|understood|wore|worn|lay|laid)\b"
    r"|\w+(?:ed|en)\b",
    re.I,
)
#: 主语 + 第三人称动词（she meets / men believe）
PRONOUN_VERB_RE = re.compile(
    r"\b(?:it|they|we|you|he|she|i|who|that|which|people|women|men|"
    r"everyone|anyone|someone|nobody)\s+\w+s\b",
    re.I,
)


def has_main_verb(text: str) -> bool:
    """比 looks_like_clause 更严：要求出现真正的谓语（避免复數名詞误判）。"""
    return bool(STRONG_FINITE_RE.search(text) or PRONOUN_VERB_RE.search(text))


def trim(text: str, limit: int) -> str:
    text = text.strip(" ,;:")
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:") + " …"


def squash(text: str, limit: int = 700) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return trim(text, limit)


# --------------------------------------------------------------------------- #
# 正则
# --------------------------------------------------------------------------- #

_CONN_ALT = "|".join(re.escape(c) for c in sorted(BECAUSE_CONNECTORS, key=len, reverse=True))

CONNECTOR_RE = re.compile(
    r"(?P<pre>^|[,;:]\s*|[-–—]\s*|\b(?:this|that|it)\s+is\s+)"
    r"(?P<conn>" + _CONN_ALT + r")\b",
    re.I,
)

_VERB_ALT = "|".join(f"(?:{p})" for p in ASSUME_VERBS.values())
_NOUN_ALT = "|".join(f"(?:{p})" for p in ASSUME_NOUNS.values())
PRED_ALL_RE = re.compile(r"\b(?:" + _VERB_ALT + r"|" + _NOUN_ALT + r")\b", re.I)

THAT_COMP_RE = re.compile(r"^\s*(?:,\s*)?(?:that|'s\s+that)\b", re.I)
TO_COMP_RE = re.compile(r"^\s*to\s+[a-z]", re.I)
BARE_COMP_RE = re.compile(
    r"^\s*(?:,\s*)?(?:"
    r"(?:it|they|we|you|he|she|i|people|women|men|blacks|whites|"
    r"everyone|anyone|someone|nobody|this|these|those|there)\b"
    r"|(?:\w+\s+){1,4}?(?:is|are|was|were|will|would|can|could|has|have|"
    r"had|does|do|did|means|should|must|may|might|seems?|appears?)\b"
    r")",
    re.I,
)

P2_RE = re.compile(r"^(?P<concl>.{6,}?)\s*,\s*if\s+(?P<hyp>.{4,})$", re.I)
P3_RE = re.compile(
    r"^(?P<hyp>.{6,}?)\s*[,;]\s*(?:and\s+)?therefore\s*,?\s*(?P<concl>.{4,})$",
    re.I,
)
P3_NO_COMMA_RE = re.compile(
    r"^(?P<hyp>.{10,}?)\s+therefore\s*,?\s*(?P<concl>.{4,})$",
    re.I,
)
P3_INIT_RE = re.compile(r"^therefore\s*,?\s*(?P<concl>.{4,})$", re.I)


# --------------------------------------------------------------------------- #
# 匹配辅助
# --------------------------------------------------------------------------- #

def _lemma_of(token: str) -> tuple[str, str]:
    for lemma, pattern in ASSUME_VERBS.items():
        if re.fullmatch(pattern, token, re.I):
            return lemma, "verb"
    for lemma, pattern in ASSUME_NOUNS.items():
        if re.fullmatch(pattern, token, re.I):
            return lemma, "noun"
    return token.lower(), "verb"


def _iter_predicates(window: str):
    for m in PRED_ALL_RE.finditer(window):
        lemma, ptype = _lemma_of(m.group(0))
        yield m, lemma, ptype


def _prev_word(text: str) -> str:
    words = re.findall(r"[A-Za-z']+", text)
    return words[-1].lower() if words else ""


def _complement(rest: str, lemma: str, ptype: str) -> tuple[str, str] | None:
    """谓词后是否带命题补足语 -> (补足语, 置信度)。"""
    m = THAT_COMP_RE.match(rest)
    if m:
        return rest[m.end():], "strong"
    if ptype == "verb" and lemma in CLAUSE_VERBS:
        m = TO_COMP_RE.match(rest)
        if m:
            return rest[m.start():], "strong"
    if ptype == "verb" and BARE_COMP_RE.match(rest):
        return rest.lstrip(" ,"), "medium"
    return None


def _split_clause_pair(text: str) -> tuple[str, str] | None:
    """在逗号处切成两个都是小句的片段（用于识别「假设在前」的逆序）。"""
    for pos, ch in enumerate(text):
        if ch != ",":
            continue
        left, right = text[:pos].strip(), text[pos + 1:].strip()
        if looks_like_clause(left) and looks_like_clause(right):
            return left, right
    return None


def _conclusion_from_previous(sentences: list[str], idx: int) -> str | None:
    """句首连接词时，用上一句当结论；不合条件返回 None。"""
    if idx == 0:
        return None
    prev = sentences[idx - 1].strip()
    if not prev or prev.endswith("?"):
        return None
    if len(prev.split()) < 4:
        return None
    first = re.split(r"\W+", prev, maxsplit=1)[0].lower()
    if first in DISCOURSE_MARKERS:
        return None
    return prev


def _clause_start_ok(text: str) -> bool:
    """结论应以主语性成分开头，且前 8 词内出现限定动词。"""
    text = text.strip()
    if not SUBJECT_START_RE.match(text):
        return False
    # 「an active posture, which starts ...」是名词短语 + 关系从句，不是主句
    if re.match(r"^(?:a|an|the)\s+\w+(?:\s+\w+){0,3}\s*,\s*(?:which|who|that|whose)\b", text, re.I):
        return False
    head = " ".join(text.split()[:8])
    return has_main_verb(head)


def _is_fragment(text: str) -> bool:
    """判断结论是否只是状语/半句（引号不配对、首尾是虚词、词数过少）。"""
    t = text.strip()
    if len(t.split()) < 3:
        return True
    if t.count('"') % 2 == 1:
        return True
    first = re.split(r"\W+", t, maxsplit=1)[0].lower()
    if first in FRAGMENT_START:
        return True
    if _prev_word(t) in FRAGMENT_END:
        return True
    return False


# --------------------------------------------------------------------------- #
# 三类结构
# --------------------------------------------------------------------------- #

def match_p1(sentences: list[str]) -> list[Match]:
    """P1：[结论], because xxx assumes [假设]（结论在前）。"""
    results: list[Match] = []
    for idx, sentence in enumerate(sentences):
        if len(TRANSCRIPT_NOISE.findall(sentence)) >= 2:
            continue
        for m in CONNECTOR_RE.finditer(sentence):
            connector = m.group("conn").strip()
            conn_l = connector.lower()
            after = sentence[m.end():].lstrip()
            pre_text = sentence[: m.start("conn")]

            # as 的歧义排除：such as / as if / as well as / as it stands ...
            if conn_l == "as":
                if _prev_word(pre_text) == "such":
                    continue
                if re.match(r"^(?:if|it\s+stands|things\s+stand|matters\s+stand)\b", after, re.I):
                    continue
                first = re.split(r"\W+", after, maxsplit=1)[0].lower()
                if first in AS_BLOCKERS:
                    continue
            # because of / as of ... 是介词短语，不含命题
            if re.match(r"^(?:of|to)\b", after, re.I):
                continue
            # for 只保留「for + 完整小句」的因果用法
            if conn_l == "for":
                if FOR_BLOCKER_RE.match(after) or not has_main_verb(" ".join(after.split()[:10])):
                    continue
            # in that case / in that way ... 是介词短语
            if conn_l == "in that" and IN_THAT_BLOCKER_RE.match(after):
                continue
            # cause/cos/cuz/coz 后接 of/for/and/but 时是名词或普通动词
            if conn_l in {"cause", "cos", "cuz", "coz"} and re.match(
                r"^(?:of|for|and|but)\b", after, re.I
            ):
                continue

            is_this_is = bool(re.search(r"\b(?:this|that|it)\s+is\s+$", pre_text, re.I))
            reversed_mode = False
            hypothesis_clause = ""
            if is_this_is:
                conclusion = _conclusion_from_previous(sentences, idx)
                if conclusion is None:
                    continue
            elif m.start("conn") == 0:
                pair = _split_clause_pair(after)
                if pair is not None:
                    # 「Because X, Y」：假设在前、结论在后（默认输出为 P1r）
                    reversed_mode = True
                    hypothesis_clause, conclusion = pair
                else:
                    conclusion = _conclusion_from_previous(sentences, idx)
                    if conclusion is None:
                        continue
            else:
                conclusion = pre_text.strip(" ,;:–—-")
                if re.search(r"\b(?:because|since|as|if|when|while)$", conclusion, re.I):
                    continue

            if not has_main_verb(conclusion):
                continue

            # 只在本小句内找谓词：分号 / 破折号 / 项目符号之后属于另一个小句
            scope = hypothesis_clause if reversed_mode else after
            window = re.split(r";|\s--\s|\s-\s|\s\|\s|\s\*\s", scope[:260])[0]
            pred = None
            pred_impersonal = False
            for pm, lemma, ptype in _iter_predicates(window):
                token = pm.group(0).lower()
                before = window[: pm.start()]
                prev = _prev_word(before)

                # 普通被动（is supposed to / was thought to / is meant to）不是归因假设；
                # 仅放行无人称被动「it is assumed that」「there is an assumption that」。
                impersonal = False
                if BE_BEFORE_RE.search(before):
                    if IMPERSONAL_BE_RE.search(before):
                        impersonal = True
                    else:
                        continue
                # by means of
                if lemma == "mean" and re.search(r"\bby\s+$", before, re.I):
                    continue
                # 「the thought (that) ...」中的 thought 是名词
                if token == "thought" and prev in DETERMINERS:
                    ptype = "noun"

                rest = window[pm.end():]
                if ptype == "noun" and not THAT_COMP_RE.match(rest):
                    continue
                comp = _complement(rest, lemma, ptype)
                if not comp:
                    continue
                pred = (pm, lemma, ptype, comp)
                pred_impersonal = impersonal
                break

            if not pred:
                continue
            pm, lemma, ptype, (hyp, strength) = pred

            # 无人称被动最多算 medium
            if pred_impersonal and strength == "strong":
                strength = "medium"

            # 谓词离小句开头太远（前面已有一个完整谓语），降为弱证据
            if len(window[: pm.start()].split()) > 8 and strength == "medium":
                strength = "weak"

            hyp = re.split(r"\s\*\s", trim(hyp, 300))[0]
            if len(hyp.split()) < 2:
                continue

            results.append(
                Match(
                    pattern="P1r" if reversed_mode else "P1",
                    pattern_name="假设-因为-结论（含假设谓词，逆序）" if reversed_mode
                    else "结论-因为-假设（含假设谓词）",
                    order="premise_then_conclusion" if reversed_mode else "conclusion_then_premise",
                    connector=connector,
                    connector_kind="because_family",
                    predicate=pm.group(0),
                    lemma=lemma,
                    predicate_type=ptype,
                    strength=strength,
                    conclusion=trim(conclusion, 400),
                    hypothesis=hyp,
                    evidence=squash(sentence),
                    sentence_index=idx,
                )
            )
    return results


def match_p2(sentences: list[str]) -> list[Match]:
    """P2：[结论], if [假设]。"""
    results: list[Match] = []
    for idx, sentence in enumerate(sentences):
        if TRANSCRIPT_NOISE.search(sentence):
            continue
        sentence = sentence.strip()
        if re.match(r"^if\b", sentence, re.I):
            continue
        m = P2_RE.match(sentence)
        if not m:
            continue
        conclusion = m.group("concl").strip(" ,;:")
        hyp = m.group("hyp").strip()

        if re.search(r"\b(?:even|and|but|or|so|that|which|who|when|while|because)$", conclusion, re.I):
            continue
        if IF_BLOCKER_RE.match(hyp):
            continue
        # 「if X, then Y」「if X, Y」属于假设在前，不是「结论, if 假设」
        if re.search(r"(?:,|\b)\s*then\b", hyp, re.I):
            continue
        # 结论不应该是疑问句
        if "?" in conclusion:
            continue
        # if 从句是插入语（后面还接 because/which 等），不算「结论, if 假设」
        if re.search(r",\s*(?:because|although|though|which|who|whereas|but|and)\b", hyp, re.I):
            continue
        if _is_fragment(conclusion):
            continue
        if not has_main_verb(conclusion) or not has_main_verb(hyp):
            continue

        results.append(
            Match(
                pattern="P2",
                pattern_name="结论-如果-假设",
                order="conclusion_then_premise",
                connector="if",
                connector_kind="if",
                predicate="",
                lemma="",
                predicate_type="",
                strength="strong" if len(hyp.split()) >= 4 and "," not in hyp else "medium",
                conclusion=trim(conclusion, 400),
                hypothesis=trim(hyp, 400),
                evidence=squash(sentence),
                sentence_index=idx,
            )
        )
    return results


def match_p3(sentences: list[str]) -> list[Match]:
    """P3：[假设], therefore [结论]。"""
    results: list[Match] = []

    def add(conclusion: str, hypothesis: str, evidence: str, idx: int) -> None:
        if not _clause_start_ok(conclusion):
            return
        if not looks_like_clause(hypothesis):
            return
        if hypothesis.rstrip(" ,;:").lower().endswith(
            (" and", " but", " or", " which", " that", " who", " while")
        ):
            return
        results.append(
            Match(
                pattern="P3",
                pattern_name="假设-因此-结论",
                order="premise_then_conclusion",
                connector="therefore",
                connector_kind="therefore",
                predicate="",
                lemma="",
                predicate_type="",
                strength="strong",
                conclusion=trim(conclusion, 400),
                hypothesis=trim(hypothesis, 400),
                evidence=squash(evidence),
                sentence_index=idx,
            )
        )

    for idx, sentence in enumerate(sentences):
        sentence = sentence.strip()
        if TRANSCRIPT_NOISE.search(sentence):
            continue

        # 句首 Therefore：假设在上一句
        if re.match(r"^therefore\b", sentence, re.I):
            prev = _conclusion_from_previous(sentences, idx)
            m = P3_INIT_RE.match(sentence)
            if prev is None or not m:
                continue
            add(m.group("concl").strip(" ,;:"), prev, prev + " " + sentence, idx)
            continue

        m = P3_RE.match(sentence) or P3_NO_COMMA_RE.match(sentence)
        if not m:
            continue
        hyp = m.group("hyp").strip(" ,;:")
        conclusion = m.group("concl").strip(" ,;:")

        # 「, and therefore」「X and therefore Y」是谓语续接
        if re.search(r"\band\s*$", hyp, re.I):
            continue
        if re.match(r"^(?:and|but|also|both|become|becomes|comprise|comprises)\b", conclusion, re.I):
            continue
        # 插入语式 therefore（X requires, therefore, Y）只在后接完整主句时保留
        if re.search(r",\s*therefore\s*,", sentence, re.I):
            if not re.match(r"^(?:it|they|we|you|he|she|i|this|that|there)\b", conclusion, re.I):
                continue
        add(conclusion, hyp, sentence, idx)
    return results


def detect(text: str) -> list[Match]:
    """对一段原文返回全部命中（按模式 + 证据去重）。"""
    sentences = split_sentences(text)
    if not sentences:
        return []
    matches = match_p1(sentences) + match_p2(sentences) + match_p3(sentences)

    seen: set[tuple[str, str]] = set()
    unique: list[Match] = []
    for mt in matches:
        key = (mt.pattern, mt.evidence[:160])
        if key in seen:
            continue
        seen.add(key)
        unique.append(mt)
    return unique
