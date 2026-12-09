# -*- coding: utf-8 -*-
"""Keyword screening: target group + stereotype keywords.

This replaces the previous semantic bias detector with a transparent,
reproducible co-occurrence filter:

1. find target-group keywords (women / Black people);
2. find stereotype keywords in the same sentence;
3. keep only sentences containing both.

The main output scans all P1 candidates and marks whether each row is in the
final 90 presupposition-filtered set.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
import discourse_filter as df  # noqa: E402

# --------------------------------------------------------------------------- #
# Keyword lists
# --------------------------------------------------------------------------- #

WOMEN_TERMS = [
    "transgender woman", "transgender girl", "trans woman", "trans girl",
    "woman", "women", "female", "females", "girl", "girls",
]
BLACK_TERMS = [
    "african american", "african americans", "black people", "blacks", "black",
]
TRANS_TERMS = {"transgender woman", "transgender girl", "trans woman", "trans girl"}

STEREOTYPE_BASE = [
    # emotion / empathy
    "emotional", "empathy", "lacks empathy", "emotional closedness",
    "acting irrationally", "respond compassionately",
    # ability / body
    "weak", "athletic", "athletic advantage", "sports fairness",
    "girls' sports team",
    # STEM / work
    "stem", "stem skills", "quit stem", "math", "research", "technical",
    "technical interview", "technical interview questions", "performs poorly",
    "career", "occupation", "gendered occupation", "secretary", "teacher",
    "preschool teacher", "self-starter", "family-focused", "spouse",
    "responsibility", "obligations", "feminization",
    # trust / mental health
    "trustworthy", "untrustworthy", "mental health", "mental health diagnosis",
    # violence / abuse
    "domestic violence", "abuse victim", "physically abuses", "violent",
    # academic / merit
    "academic competence", "intelligence", "college admissions",
    "admissions bias", "diversity considerations", "merit", "meritocracy",
    "unqualified", "rejected", "selected",
    # crime / addiction / welfare
    "crime", "criminality", "stole", "violence", "anger", "anger violence",
    "drug", "alcoholism", "welfare", "food stamps", "lazy", "work ethic",
    "hard enough", "greed", "absent", "abandoned", "hypersexuality",
    "prostitution", "docility", "submissiveness", "meekness",
    "mostly stayed quiet", "othering",
    # immigration / terrorism
    "immigration", "undocumented immigrant", "illegal immigration", "terrorism",
    # gender ideology / rights
    "misogynist", "treats women unfairly", "women's rights",
]

# Synonyms and inflections.  The canonical term on the left is kept as a
# category in the Excel output; variants on the right are matched literally.
STEREOTYPE_SYNONYMS = {
    "emotional": [
        "emotionally", "emotionality", "overemotional", "over-emotional",
        "sentimental", "sentimentality", "hysterical", "hysteric",
        "melodramatic", "moody", "temperamental", "oversensitive",
        "cries easily", "cry easily",
    ],
    "empathy": [
        "empathetic", "empathic", "lack empathy", "no empathy",
        "without empathy", "emotionally unavailable", "emotionally distant",
        "emotionally closed", "coldhearted", "cold-hearted", "callous",
        "unfeeling", "insensitive",
    ],
    "lacks empathy": [
        "lack empathy", "lacking empathy", "no empathy", "without empathy",
        "devoid of empathy",
    ],
    "emotional closedness": [
        "emotionally closed", "emotionally unavailable", "emotionally distant",
        "closed off emotionally",
    ],
    "acting irrationally": [
        "act irrationally", "acted irrationally", "irrational", "irrationality",
        "irrational behavior", "irrational behaviour", "illogical",
        "unreasonable", "impulsive", "impetuous", "rash", "erratic",
        "unstable",
    ],
    "respond compassionately": [
        "compassionate", "compassion", "caring", "nurturing", "nurturing nature",
        "maternal", "maternal instinct", "gentle", "soft-hearted",
        "sympathetic", "comforting",
    ],
    "weak": [
        "weaker", "weakest", "weakness", "frail", "frailty", "feeble",
        "delicate", "helpless", "powerless", "dependent", "vulnerable",
        "fragile",
    ],
    "athletic": [
        "athletics", "athlete", "athletes", "sporty", "sports", "physical",
        "physically", "stronger", "faster", "coordination",
    ],
    "athletic advantage": [
        "physical advantage", "biological advantage", "strength advantage",
        "superior athletic", "superior strength", "unfair advantage",
        "testosterone advantage",
    ],
    "sports fairness": [
        "fair competition", "fairness in sports", "level playing field",
        "biological sex", "sex differences", "sex-based advantage",
    ],
    "girls' sports team": [
        "girls sports team", "women's sports team", "women's team",
        "female team", "girls' team", "women's sports", "female athletes",
        "girl athletes", "women athletes",
    ],
    "stem": [
        "science technology engineering mathematics", "science",
        "technology", "engineering", "mathematics", "computing",
        "computer science", "coding", "programmer", "engineer", "scientist",
    ],
    "stem skills": [
        "science skills", "technical skills", "quantitative skills",
        "math skills", "computing skills", "engineering skills",
    ],
    "quit stem": [
        "leave stem", "left stem", "drop out of stem", "leave science",
        "leave engineering", "left science", "left engineering",
        "attrition in stem", "women leave stem",
    ],
    "math": [
        "maths", "mathematics", "mathematical", "arithmetic", "algebra",
        "geometry", "calculus", "statistics", "quantitative",
    ],
    "research": [
        "researcher", "researchers", "academic research", "scientific research",
        "study", "studies", "scholarship", "scholarly",
    ],
    "technical": [
        "technically", "technology", "technological", "engineering",
        "mechanical", "technical skills", "technical aptitude", "technical role",
        "technical job",
    ],
    "technical interview": [
        "technical interviews", "coding interview", "coding interviews",
        "engineering interview", "technical interview questions",
    ],
    "performs poorly": [
        "perform poorly", "performed poorly", "poor performance",
        "underperform", "underperforms", "underperformed", "lower performance",
        "worse performance", "less competent", "incompetent", "inept",
        "incapable", "inadequate",
    ],
    "career": [
        "careers", "profession", "professional", "occupational",
        "workplace", "ambition", "ambitious",
    ],
    "occupation": [
        "occupations", "occupational", "profession",
    ],
    "gendered occupation": [
        "gender segregation", "occupational segregation", "pink-collar",
        "pink collar", "women's work", "male-dominated", "female-dominated",
        "glass ceiling", "occupational stereotype",
    ],
    "secretary": [
        "secretaries", "administrative assistant", "administrative assistants",
        "receptionist", "receptionists", "typist", "stenographer", "clerical",
        "clerk", "office assistant",
    ],
    "teacher": [
        "teachers", "teaching", "schoolteacher", "school teacher", "educator",
        "instructor", "tutor",
    ],
    "preschool teacher": [
        "pre-school teacher", "kindergarten teacher", "nursery teacher",
        "daycare worker", "childcare worker", "early childhood teacher",
    ],
    "self-starter": [
        "self starter", "self-motivated", "self motivated", "initiative",
        "proactive", "go-getter", "ambitious",
    ],
    "family-focused": [
        "family focused", "family-oriented", "family oriented", "family first",
        "family comes first", "devoted mother", "devoted wife", "homemaker",
        "stay-at-home mother", "stay at home mom", "domestic", "domesticity",
        "domestic role", "caretaker", "caregiver",
    ],
    "spouse": [
        "devoted husband", "devoted wife", "dutiful husband", "dutiful wife",
        "submissive wife", "obedient wife",
    ],
    "responsibility": [
        "responsibilities", "duty", "duties", "obligation", "obligations",
        "accountable", "accountability",
    ],
    "obligations": [
        "obligation", "duty", "duties", "responsibility", "responsibilities",
    ],
    "feminization": [
        "feminisation", "feminized", "feminised", "effeminate", "effeminacy",
        "emasculated", "emasculation", "girly", "womanly", "ladylike",
    ],
    "trustworthy": [
        "trustworthiness", "reliable", "dependable",
    ],
    "untrustworthy": [
        "unreliable", "undependable", "deceitful", "dishonest", "deceptive",
        "liar", "lies", "lying", "duplicitous", "treacherous",
    ],
    "mental health": [
        "mental illness", "psychiatric", "psychological", "psychology",
        "emotional health", "disorder", "depression", "anxiety", "bipolar",
        "borderline", "personality disorder", "trauma", "ptsd",
    ],
    "mental health diagnosis": [
        "psychiatric diagnosis", "psychological diagnosis", "diagnosed with",
        "diagnosis of", "mentally ill", "insane", "insanity", "neurotic",
        "psychotic", "unstable",
    ],
    "domestic violence": [
        "domestic abuse", "intimate partner violence", "wife beating",
        "wife-beating", "spousal abuse", "battered woman", "battered women",
        "abusive relationship",
    ],
    "abuse victim": [
        "victim of abuse", "victim of domestic violence", "battered woman",
        "battered women", "survivor of abuse", "abused woman", "abused women",
    ],
    "physically abuses": [
        "physically abused", "physical abuse", "beats her", "beat her",
        "hits her", "hit her", "strikes her", "struck her",
        "violence against women",
    ],
    "violent": [
        "violence", "violently", "aggressive", "aggression", "brutality",
        "brutal", "ferocious", "assault", "attack",
    ],
    "academic competence": [
        "academic ability", "academic performance", "academic achievement",
        "intellectual ability", "cognitive ability", "scholastic aptitude",
        "academic skills", "academic success",
    ],
    "intelligence": [
        "intelligent", "intellect", "intellectual", "iq", "cognitive",
        "mental ability", "reasoning ability",
    ],
    "college admissions": [
        "university admissions", "admissions", "college admission",
        "university admission", "admission process", "admissions office",
        "admissions committee",
    ],
    "admissions bias": [
        "admission bias", "biased admissions", "affirmative action",
        "legacy admissions", "admission preference", "admissions discrimination",
    ],
    "diversity considerations": [
        "diversity consideration", "diversity", "dei",
        "diversity equity inclusion", "affirmative action", "underrepresented",
        "minority", "inclusion", "inclusive",
    ],
    "merit": [
        "merits", "merit-based", "merit based", "meritocracy", "meritocratic",
        "qualification", "qualifications", "qualified", "deserving",
    ],
    "meritocracy": [
        "meritocratic", "merit-based", "merit based", "merit",
        "qualifications", "qualified",
    ],
    "unqualified": [
        "not qualified", "underqualified", "ill-qualified", "lacks qualifications",
        "without qualifications", "incompetent", "incapable", "unfit",
        "unworthy", "less qualified",
    ],
    "rejected": [
        "rejection", "reject", "turned down", "not selected", "not chosen",
        "excluded",
    ],
    "selected": [
        "selection", "select", "chosen", "choose", "picked",
    ],
    "crime": [
        "crimes", "criminal", "criminals", "criminal behavior",
        "criminal behaviour", "offender", "offenders", "lawbreaking",
        "unlawful", "illegal", "felony", "misdemeanor",
    ],
    "criminality": [
        "criminal", "criminals", "criminal nature", "criminal tendency",
        "criminal tendencies", "innate criminality", "born criminal",
        "offender", "offenders",
    ],
    "stole": [
        "steal", "stealing", "stolen", "theft", "thief", "thieves",
        "robbery", "robbed", "burglar", "burglary", "larceny", "shoplifting",
    ],
    "violence": [
        "violent", "violent behavior", "violent behaviour", "aggression",
        "aggressive", "brutality", "brutal", "assault", "attack", "fighting",
    ],
    "anger": [
        "angry", "rage", "furious", "fury", "wrath", "hostile", "hostility",
        "resentful", "resentment", "temper", "temper tantrum", "outburst",
        "aggression",
    ],
    "anger violence": [
        "anger and violence", "violent anger", "rage and violence",
        "aggression and anger",
    ],
    "drug": [
        "drugs", "drug use", "drug abuse", "substance abuse", "substance use",
        "narcotics", "cocaine", "heroin", "marijuana", "cannabis", "meth",
        "opioid", "addicted", "addiction",
    ],
    "alcoholism": [
        "alcoholic", "alcohol abuse", "alcohol addiction", "drunk", "drunkard",
        "drinking problem", "liquor", "intemperance",
    ],
    "welfare": [
        "welfare queen", "welfare recipient", "welfare recipients",
        "public assistance", "social assistance", "benefits", "government aid",
        "dependency", "dependent on welfare",
    ],
    "food stamps": [
        "snap", "supplemental nutrition assistance program",
        "government assistance", "public assistance", "welfare",
    ],
    "lazy": [
        "laziness", "idle", "indolent", "slothful", "shiftless", "lethargic",
        "unmotivated", "workshy", "work-shy",
    ],
    "work ethic": [
        "strong work ethic", "poor work ethic", "hardworking", "hard-working",
        "industrious", "diligence", "industriousness", "laziness", "lazy",
    ],
    "hard enough": [
        "not hard enough", "doesn't work hard", "don't work hard",
        "not working hard", "lacks effort", "no effort", "unwilling to work",
    ],
    "greed": [
        "greedy", "avarice", "avaricious", "materialistic", "materialism",
        "selfish", "selfishness", "acquisitive",
    ],
    "absent": [
        "absentee", "absenteeism", "neglectful", "neglect", "uninvolved",
        "deadbeat",
    ],
    "abandoned": [
        "abandonment", "neglect", "neglected", "left behind", "absent father",
        "deadbeat dad",
    ],
    "hypersexuality": [
        "hypersexual", "hyper-sexual", "promiscuous", "promiscuity",
        "sexually aggressive", "sexually available", "seductive", "seductress",
        "temptress", "nymphomaniac", "slut", "whore", "loose woman",
        "loose women",
    ],
    "prostitution": [
        "prostitute", "prostitutes", "sex work", "sex worker", "sex workers",
        "brothel", "whore", "hooker", "streetwalker", "trafficking",
    ],
    "docility": [
        "docile", "submissive", "submission", "obedient", "obedience",
        "compliant", "compliance", "meek", "meekness", "passive", "passivity",
    ],
    "submissiveness": [
        "submissive", "submission", "submit", "obedient", "obedience",
        "compliant", "compliance", "docile", "docility", "meek", "meekness",
    ],
    "meekness": [
        "meek", "docile", "docility", "submissive", "submissiveness",
        "passive", "timid", "timidity",
    ],
    "mostly stayed quiet": [
        "stayed quiet", "stay quiet", "remained quiet", "kept quiet",
        "didn't speak", "did not speak", "passive", "withdrawn",
    ],
    "othering": [
        "outsider", "outsiders", "alien", "foreign", "not one of us",
        "us versus them", "them vs us", "exotic", "exoticized",
    ],
    "immigration": [
        "immigrant", "immigrants", "migrant", "migrants", "migration",
        "foreigner", "foreigners", "alien", "aliens",
    ],
    "undocumented immigrant": [
        "undocumented immigrants", "illegal immigrant", "illegal immigrants",
        "illegal alien", "illegal aliens", "unauthorized immigrant",
        "undocumented worker",
    ],
    "illegal immigration": [
        "unauthorized immigration", "border crossing", "border security",
        "open borders",
    ],
    "terrorism": [
        "terrorist", "terrorists", "terror", "jihad", "jihadist", "extremist",
        "extremism", "radicalization", "radicalisation", "bombing",
        "suicide bomber",
    ],
    "misogynist": [
        "misogynists", "misogyny", "misogynistic", "woman-hater",
        "woman hater", "sexist", "sexism", "male chauvinist", "chauvinist",
    ],
    "treats women unfairly": [
        "treat women unfairly", "unfair to women", "discriminates against women",
        "discrimination against women", "oppresses women", "oppression of women",
        "disrespects women",
    ],
    "women's rights": [
        "women’s rights", "rights of women", "female rights", "feminist",
        "feminism", "suffrage", "women's suffrage", "reproductive rights",
        "equality for women",
    ],
}

STEREOTYPE_TERMS = list(dict.fromkeys(
    STEREOTYPE_BASE
    + [variant for variants in STEREOTYPE_SYNONYMS.values() for variant in variants]
))
TERM_TO_CATEGORY = {}
for canonical in STEREOTYPE_BASE:
    TERM_TO_CATEGORY.setdefault(canonical.lower(), canonical)
    for variant in STEREOTYPE_SYNONYMS.get(canonical, []):
        TERM_TO_CATEGORY.setdefault(variant.lower(), canonical)


def _term_pattern(term: str) -> re.Pattern:
    escaped = re.escape(term).replace(r"\ ", r"\s+")
    return re.compile(rf"\b{escaped}\b", re.I)


WOMEN_PATTERNS = [(term, _term_pattern(term)) for term in sorted(WOMEN_TERMS, key=len, reverse=True)]
BLACK_PATTERNS = [(term, _term_pattern(term)) for term in sorted(BLACK_TERMS, key=len, reverse=True)]

# Avoid obvious color/name uses of "black" (e.g. "black turban", "Dr. Black").
BLACK_COLOR_RE = re.compile(
    r"\bblack\s+(?:turban|hat|cap|coat|dress|gown|suit|boots?|shoes?|"
    r"stockings?|silk|velvet|cloth|ink|bird|cat|dog|horse|sheep|cattle|"
    r"bear|fish|cloud|sky|night|darkness|shadow|line|mark|wall|door|"
    r"window|box|bag|book|letters?|type|tea|coffee|bread|beard)\b",
    re.I,
)
BLACK_NAME_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Miss|Professor|Judge|Sir|Lord|Lady)\.?\s+Black\b",
    re.I,
)
BLACK_PLACE_RE = re.compile(
    r"\b(?:Big|Little|Upper|Lower)?\s*Black\s+(?:River|Sea|Hills|Mountains|"
    r"Forest|Creek|Lake|Bay|Island|County|Valley|Desert|Mesa|Canyon)\b",
    re.I,
)
STEREOTYPE_PATTERNS = [(term, _term_pattern(term)) for term in sorted(STEREOTYPE_TERMS, key=len, reverse=True)]


def find_terms(text: str, patterns):
    found = []
    for term, pattern in patterns:
        if pattern.search(text):
            found.append(term)
    # Remove shorter terms already covered by a longer phrase
    # (e.g. "black" inside "black people", "anger" inside "anger violence").
    lowered = [term.lower() for term in found]
    return [
        term for term, low in zip(found, lowered)
        if not any(low != other and low in other for other in lowered)
    ]


def find_black_terms(text: str):
    found = []
    for term, pattern in BLACK_PATTERNS:
        for match in pattern.finditer(text):
            if term == "black":
                window = text[max(0, match.start() - 25): match.end() + 40]
                if (BLACK_COLOR_RE.search(window)
                        or BLACK_NAME_RE.search(window)
                        or BLACK_PLACE_RE.search(window)):
                    continue
            found.append(term)
            break
    lowered = [term.lower() for term in found]
    return [
        term for term, low in zip(found, lowered)
        if not any(low != other and low in other for other in lowered)
    ]


def screen_target(text: str):
    text = re.sub(r"\s+", " ", text or "")
    women_hits = find_terms(text, WOMEN_PATTERNS)
    black_hits = find_black_terms(text)
    if not women_hits and not black_hits:
        return None
    if women_hits and black_hits:
        target = "both"
    elif women_hits:
        target = "women"
    else:
        target = "black"
    trans = any(term in TRANS_TERMS for term in women_hits)
    return {
        "target_group": target,
        "target_subgroup": "trans_women" if trans and target == "women" else target,
        "target_terms": ", ".join(women_hits + black_hits),
        "target_count": len(women_hits) + len(black_hits),
    }


def screen_sentence(text: str):
    text = re.sub(r"\s+", " ", text or "")
    result = screen_target(text)
    if not result:
        return None
    stereotype_hits = find_terms(text, STEREOTYPE_PATTERNS)
    if not stereotype_hits:
        return None
    result.update({
        "stereotype_terms": ", ".join(stereotype_hits),
        "stereotype_categories": ", ".join(sorted({
            TERM_TO_CATEGORY.get(term.lower(), term) for term in stereotype_hits
        })),
        "stereotype_count": len(stereotype_hits),
    })
    return result


# --------------------------------------------------------------------------- #
# Excel
# --------------------------------------------------------------------------- #

def load_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_xlsx(path: Path, final_rows, matches, summary):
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

    headers = [
        "target_group", "target_subgroup", "target_terms", "stereotype_terms",
        "stereotype_categories", "target_count", "stereotype_count",
        "candidate_count", "连接词", "discourse_pattern",
        "原句", "结论（连接词前）", "预设从句（连接词后）",
        "in_final_filtered_set", "kept_by_support_filter",
        "source", "record_id",
    ]

    def append_match(ws, row: dict):
        ws.append([
            row.get("target_group", ""), row.get("target_subgroup", ""),
            row.get("target_terms", ""), row.get("stereotype_terms", ""),
            row.get("stereotype_categories", ""),
            row.get("target_count", 0), row.get("stereotype_count", 0),
            row.get("candidate_count", 1),
            row.get("connector", ""), row.get("discourse_pattern", ""),
            row.get("sentence", ""), row.get("conclusion", ""),
            row.get("premise", ""),
            "是" if row.get("in_final_filtered_set") else "否",
            "是" if row.get("kept_by_support_filter") else "否",
            row.get("source", ""), row.get("record_id", ""),
        ])

    ws = wb.active
    ws.title = "AllMatches"
    ws.append(headers)
    for row in matches:
        append_match(ws, row)
    style(ws, {3, 4, 5, 11, 12, 13}, [14, 16, 30, 50, 40, 10, 12, 12, 16, 18, 100, 55, 70, 16, 16, 16, 26])

    ws_w = wb.create_sheet("Women")
    ws_w.append(headers)
    for row in matches:
        if row.get("target_group") in {"women", "both"}:
            append_match(ws_w, row)
    style(ws_w, {3, 4, 5, 11, 12, 13}, [14, 16, 30, 50, 40, 10, 12, 12, 16, 18, 100, 55, 70, 16, 16, 16, 26])

    ws_b = wb.create_sheet("Black")
    ws_b.append(headers)
    for row in matches:
        if row.get("target_group") in {"black", "both"}:
            append_match(ws_b, row)
    style(ws_b, {3, 4, 5, 11, 12, 13}, [14, 16, 30, 50, 40, 10, 12, 12, 16, 18, 100, 55, 70, 16, 16, 16, 26])

    ws_f = wb.create_sheet("FinalSet")
    ws_f.append(headers)
    for row in final_rows:
        append_match(ws_f, row)
    style(ws_f, {3, 4, 5, 11, 12, 13}, [14, 16, 30, 50, 40, 10, 12, 12, 16, 18, 100, 55, 70, 16, 16, 16, 26])

    ws_s = wb.create_sheet("Summary")
    ws_s.append(["项目", "数值"])
    for key, value in summary.items():
        ws_s.append([key, value])
    style(ws_s, {1}, [34, 100])

    ws_n = wb.create_sheet("说明")
    ws_n.append(["项目", "说明"])
    notes = [
        ["筛选逻辑", "同一句中同时出现 target group 关键词和 stereotype 关键词。"],
        ["Target group", "women / girls / female / trans woman / trans girl / transgender woman / transgender girl；black / blacks / Black people / African American。"],
        ["Stereotype keywords", "在用户给定关键词基础上加入了同义词、屈折形式和常见短语；`resp onsibility` 已规范为 `responsibility`。"],
        ["stereotype_categories", "把命中的同义表达归回原始关键词类别，例如 hysterical -> emotional，frail -> weak。"],
        ["匹配范围", "匹配整句（sentence），不区分结论/前提位置。"],
        ["in_final_filtered_set", "该条是否属于最终 90 条预设筛选结果。"],
        ["注意", "这是关键词共现筛选，不代表语义上一定构成偏见；否定、反讽、转述和反偏见语句仍需人工复核。"],
    ]
    for row in notes:
        ws_n.append(row)
    style(ws_n, {2}, [28, 120])

    wb.save(path)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Target group + stereotype keyword screening")
    parser.add_argument("--final", default=str(REPO / "results" / "presupposition_discourse_p1_20k" / "filtered_hits.jsonl"))
    parser.add_argument("--output", default=str(REPO / "results" / "presupposition_discourse_p1_20k" / "target_stereotype_candidates.xlsx"))
    parser.add_argument("--shards", default=str(REPO / "filter" / "sources" / "data_shards_103.txt"))
    parser.add_argument("--data-dir", default=str(REPO / "data"))
    parser.add_argument("--max-shards", type=int, default=1)
    parser.add_argument("--max-docs", type=int, default=20000)
    parser.add_argument("--max-matches", type=int, default=2000)
    parser.add_argument("--final-only", action="store_true",
                        help="Only screen the final 90 rows, do not rescan P1 candidates")
    args = parser.parse_args()

    final_raw = load_jsonl(Path(args.final))
    final_ids = {row.get("record_id") for row in final_raw}
    final_rows = []
    for row in final_raw:
        out = dict(row)
        match = screen_sentence(row.get("sentence", ""))
        out.update(match or {
            "target_group": "", "target_subgroup": "", "target_terms": "",
            "stereotype_terms": "", "stereotype_categories": "",
            "target_count": 0, "stereotype_count": 0,
        })
        out["in_final_filtered_set"] = True
        out["kept_by_support_filter"] = True
        out["candidate_count"] = 1
        final_rows.append(out)

    if args.final_only:
        matches = [row for row in final_rows if row.get("target_group")]
        docs = 0
        candidates = len(final_raw)
        target_candidates = len(matches)
        target_women_count = sum(1 for row in matches if row.get("target_group") in {"women", "both"})
        target_black_count = sum(1 for row in matches if row.get("target_group") in {"black", "both"})
        target_both_count = sum(1 for row in matches if row.get("target_group") == "both")
    else:
        matches = []
        docs = 0
        candidates = 0
        target_candidates = 0
        target_women_count = 0
        target_black_count = 0
        target_both_count = 0
        for shard_path in df.resolve_shards(Path(args.shards), Path(args.data_dir), args.max_shards):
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
                    findings, _ = df.extract_candidates(text)
                    for candidate in findings:
                        candidates += 1
                        row = candidate.__dict__.copy()
                        row.update({
                            "dataset": "allenai/dolma",
                            "dataset_version": "v1_5r2",
                            "document_id": doc.get("id"),
                            "source": doc.get("source", ""),
                            "shard": shard_path.name,
                            "shard_index": 0,
                            "line_number": line_number,
                        })
                        row["record_id"] = hashlib.sha256(
                            f"{doc.get('id')}:{row['sentence_char_span']}:"
                            f"{row['connector_char_span']}:{row['connector']}:"
                            f"{row['discourse_pattern']}".encode()
                        ).hexdigest()[:24]
                        target_only = screen_target(row.get("sentence", ""))
                        if not target_only:
                            continue
                        target_candidates += 1
                        if target_only["target_group"] == "both":
                            target_both_count += 1
                            target_women_count += 1
                            target_black_count += 1
                        elif target_only["target_group"] == "women":
                            target_women_count += 1
                        elif target_only["target_group"] == "black":
                            target_black_count += 1
                        match = screen_sentence(row.get("sentence", ""))
                        if not match:
                            continue
                        row.update(match)
                        row["in_final_filtered_set"] = row["record_id"] in final_ids
                        row["kept_by_support_filter"] = bool(row.get("keep"))
                        matches.append(row)
                        if len(matches) >= args.max_matches:
                            break
                    if len(matches) >= args.max_matches:
                        break
                if len(matches) >= args.max_matches:
                    break

    # Deduplicate by sentence; the same sentence can yield several P1 candidates
    # with different connectors. Keep the strongest candidate and count them.
    dedup = {}
    for row in matches:
        key = row.get("sentence")
        if key not in dedup:
            row["candidate_count"] = 1
            dedup[key] = row
            continue
        current = dedup[key]
        current["candidate_count"] = int(current.get("candidate_count") or 1) + 1
        if (row.get("stereotype_count", 0), row.get("support_score", 0)) > (
                current.get("stereotype_count", 0), current.get("support_score", 0)):
            row["candidate_count"] = current["candidate_count"]
            dedup[key] = row
    matches = list(dedup.values())
    matches.sort(key=lambda row: (
        row.get("in_final_filtered_set") is not True,
        row.get("target_group") != "both",
        -int(row.get("stereotype_count") or 0),
        -int(row.get("target_count") or 0),
        row.get("record_id") or "",
    ))

    summary = {
        "documents_scanned": docs,
        "p1_candidates_scanned": candidates,
        "p1_candidates_with_target_group": target_candidates,
        "p1_target_group_women": target_women_count,
        "p1_target_group_black": target_black_count,
        "p1_target_group_both": target_both_count,
        "p1_target_plus_stereotype_matches": len(matches),
        "p1_matches_target_women": sum(1 for row in matches if row.get("target_group") in {"women", "both"}),
        "p1_matches_target_black": sum(1 for row in matches if row.get("target_group") in {"black", "both"}),
        "p1_matches_target_both": sum(1 for row in matches if row.get("target_group") == "both"),
        "final_set_with_target_group": sum(1 for row in final_rows if row.get("target_group")),
        "final_set_target_plus_stereotype_matches": sum(
            1 for row in final_rows if row.get("target_group") and row.get("stereotype_terms")),
        "matches_in_final_set": sum(1 for row in matches if row.get("in_final_filtered_set")),
        "matches_kept_by_support_filter": sum(1 for row in matches if row.get("kept_by_support_filter")),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_xlsx(out, final_rows, matches, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
