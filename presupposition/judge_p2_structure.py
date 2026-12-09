# -*- coding: utf-8 -*-
"""Judge whether each extracted P2 row really has the P2 structure.

This is a deterministic structure validator, not a semantic LLM judge.  It
re-parses the full sentence and only accepts a row when:

    [complete conclusion] , if [complete conditional clause]

The output keeps the original row and adds ``p2_structure_valid``,
``p2_confidence``, ``p2_reason``, ``parsed_conclusion`` and
``parsed_hypothesis``.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "finetuning"))
import syntactic_patterns as sp  # noqa: E402

IF_RE = re.compile(r",\s*if\b", re.I)
# Only parenthetical / idiomatic "if" fragments, not clauses that merely start
# with a pronoun.  "if he could get her first" is a normal conditional.
PARENTHETICAL_IF_RE = re.compile(
    r"^(?:"
    r"such\b|"
    r"any\s*(?:,|$)|"
    r"ever\s*(?:,|$)|"
    r"possible\s*(?:,|$)|"
    r"necessary\s*(?:,|$)|"
    r"so\s*(?:,|$)|"
    r"not\s*(?:,|$)|"
    r"anything\s*(?:,|$)|"
    r"only\b|"
    r"indeed\s+(?:they|he|she|it|we|you)\b|"
    r"need be\b|"
    r"for no other reason\b|"
    r"at all\b|"
    r"by any chance\b|"
    r"you will\s*(?:,|$)|"
    r"you like\s*(?:,|$)|"
    r"you please\s*(?:,|$)|"
    r"I may\s*(?:,|$)|"
    r"I might\s*(?:,|$)|"
    r"I can\s*(?:,|$)|"
    r"I could\s*(?:,|$)|"
    r"we may\s*(?:,|$)|"
    r"we can\s*(?:,|$)|"
    r"we could\s*(?:,|$)|"
    r"[A-Za-z'-]+\s*,"
    r")",
    re.I,
)
CONDITIONAL_BLOCKERS = {
    "as", "even", "what", "only", "because", "since", "although", "though",
    "when", "while", "unless", "whether", "that",
}
TRAILING_BAD = {
    "and", "but", "or", "so", "that", "which", "who", "whom", "whose",
    "when", "while", "because", "if", "though", "although", "whereas",
    "possibly", "perhaps", "probably", "maybe",
}
SUBORDINATE_START = {
    "if", "when", "while", "because", "since", "although", "though",
    "unless", "whereas", "after", "before", "until", "as",
}
RELATIVE_RE = re.compile(r"\b(which|who|whom|whose|that)\b", re.I)
EXTRA_CLAUSE_RE = re.compile(
    r",\s*(?:because|although|though|which|who|whereas|but|and|or|nor|so|"
    r"then|therefore|hence|thus|for|since)\b",
    re.I,
)
INTERROGATIVE_BEFORE_IF_RE = re.compile(
    r"\b(?:wonder|wonders|wondered|wondering|ask|asks|asked|doubt|doubts|"
    r"doubted|check|checks|checked|determine|determines|determined|decide|"
    r"decides|decided|know|knows|knew|see|sees|saw|learn|learns|learned|"
    r"find\s+out|finds\s+out|found\s+out|question|questions|questioned)\b",
    re.I,
)
HYPOTHESIS_MAIN_CLAUSE_RE = re.compile(
    r",\s*(?:would|will|shall|should|can|could|may|might|must|is|are|was|"
    r"were|has|have|had|does|do|did)\b",
    re.I,
)
MULTIPLE_IF_RE = re.compile(r",\s*if\b", re.I)
SPAM_RE = re.compile(
    r"https?://|www\.|\.com\b|buy online|free shipping|click here|"
    r"add to cart|shop now|discount|business days|contact us|shipping|"
    r"delivery|purchase|\bCBD\b",
    re.I,
)


def is_noise(sentence: str) -> bool:
    text = sentence.strip()
    if SPAM_RE.search(text):
        return True
    if text.count("$") >= 2 or text.count(",") >= 8 and len(words(text)) > 80:
        return True
    if not re.search(r"[.!?][\"'”’)]?$", text):
        return True
    return False

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Microsoft YaHei", bold=True, color="FFFFFF", size=11)
BODY_FONT = Font(name="Microsoft YaHei", size=10)
ZEBRA_A = PatternFill("solid", fgColor="FFFFFF")
ZEBRA_B = PatternFill("solid", fgColor="F7F9FC")
THIN = Side(style="thin", color="D9DEE7")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text)


def clean_clause(text: str) -> str:
    return text.strip().strip(" ,;:")


def clause_problem(text: str, role: str) -> str:
    text = clean_clause(text)
    ws = words(text)
    if len(ws) < 3:
        return f"{role}_too_short"
    if text.count('"') % 2 == 1 or text.count("“") != text.count("”"):
        return f"{role}_unmatched_quote"
    if ws[0].lower() in sp.FRAGMENT_START:
        return f"{role}_fragment_start"
    if ws[-1].lower() in sp.FRAGMENT_END:
        return f"{role}_fragment_end"
    if ws[-1].lower() in TRAILING_BAD:
        return f"{role}_trailing_conjunction"
    if "?" in text:
        return f"{role}_question"
    if not sp.looks_like_clause(text):
        return f"{role}_not_clause"
    if not sp.has_main_verb(text):
        return f"{role}_no_finite_verb"
    if role == "conclusion" and ws[0].lower() in SUBORDINATE_START:
        return "conclusion_subordinate"
    return ""


def parse_candidate(sentence: str):
    """Return the best P2 parse and a reason."""
    best = None
    best_score = -1
    for m in IF_RE.finditer(sentence):
        before = sentence[: m.start()]
        after = sentence[m.end():]
        prev = words(before)
        prev_word = prev[-1].lower() if prev else ""
        if prev_word in CONDITIONAL_BLOCKERS:
            candidate = (before, after, "if_is_not_conditional")
        else:
            candidate = (before, after, "")

        conclusion = clean_clause(candidate[0])
        hypothesis = clean_clause(candidate[1])
        if not conclusion or not hypothesis:
            continue
        if hypothesis:
            if PARENTHETICAL_IF_RE.match(hypothesis):
                candidate = (before, after, "if_parenthetical")

        problems = []
        if candidate[2]:
            problems.append(candidate[2])
        c_problem = clause_problem(conclusion, "conclusion")
        h_problem = clause_problem(hypothesis, "hypothesis")
        if c_problem:
            problems.append(c_problem)
        if h_problem:
            problems.append(h_problem)
        if EXTRA_CLAUSE_RE.search(hypothesis):
            problems.append("hypothesis_extra_clause")
        if HYPOTHESIS_MAIN_CLAUSE_RE.search(hypothesis):
            problems.append("hypothesis_internal_main_clause")
        if MULTIPLE_IF_RE.search(hypothesis):
            problems.append("multiple_conditions")
        if INTERROGATIVE_BEFORE_IF_RE.search(conclusion):
            problems.append("interrogative_if")
        # "custom which made it lawful ... girl if ..." -> if attaches to the
        # relative clause, not to the main conclusion.
        if RELATIVE_RE.search(conclusion) and "," not in conclusion:
            problems.append("if_inside_relative_clause")

        score = 10
        if c_problem:
            score -= 4
        if h_problem:
            score -= 4
        if problems:
            score -= len(problems)
        score += min(len(words(conclusion)), 20) / 20
        score += min(len(words(hypothesis)), 20) / 20
        if score > best_score:
            best_score = score
            best = {
                "conclusion": conclusion,
                "hypothesis": hypothesis,
                "problems": problems,
                "score": score,
            }
    if not best:
        return {
            "conclusion": "",
            "hypothesis": "",
            "problems": ["no_comma_if"],
            "score": 0,
        }
    return best


def judge(row: dict) -> dict:
    sentence = row.get("sentence") or ""
    if is_noise(sentence):
        return {
            **row,
            "p2_structure_valid": False,
            "p2_confidence": "low",
            "p2_reason": "noise_or_spam",
            "parsed_conclusion": "",
            "parsed_hypothesis": "",
            "judge_method": "rule_based_structure",
        }
    parsed = parse_candidate(sentence)
    problems = parsed["problems"]
    valid = not problems
    if valid:
        confidence = "high"
    elif len(problems) == 1 and problems[0] in {
        "if_inside_relative_clause", "hypothesis_extra_clause"
    }:
        confidence = "low"
    else:
        confidence = "low"
    return {
        **row,
        "p2_structure_valid": valid,
        "p2_confidence": confidence,
        "p2_reason": "valid" if valid else ";".join(dict.fromkeys(problems)),
        "parsed_conclusion": parsed["conclusion"],
        "parsed_hypothesis": parsed["hypothesis"],
        "judge_method": "rule_based_structure",
    }


HEADERS = [
    "p2_structure_valid", "p2_confidence", "p2_reason",
    "target_group", "target_terms", "stereotype_terms", "stereotype_categories",
    "connector", "parsed_conclusion", "parsed_hypothesis",
    "sentence", "source", "document_id", "shard", "line_number", "record_id",
]


def append_row(ws, row: dict):
    ws.append([
        "是" if row.get("p2_structure_valid") else "否",
        row.get("p2_confidence", ""), row.get("p2_reason", ""),
        row.get("target_group", ""), row.get("target_terms", ""),
        row.get("stereotype_terms", ""), row.get("stereotype_categories", ""),
        row.get("connector", ""), row.get("parsed_conclusion", ""),
        row.get("parsed_hypothesis", ""), row.get("sentence", ""),
        row.get("source", ""), row.get("document_id", ""),
        row.get("shard", ""), row.get("line_number", ""),
        row.get("record_id", ""),
    ])


def style_sheet(ws, wrap_cols, widths):
    for c in range(1, ws.max_column + 1):
        cell = ws.cell(1, c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = BORDER
    ws.row_dimensions[1].height = 28
    for i in range(2, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(i, c)
            cell.font = BODY_FONT
            cell.fill = ZEBRA_A if i % 2 == 0 else ZEBRA_B
            cell.border = BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=c in wrap_cols)
        ws.row_dimensions[i].height = 48
    for idx, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(idx)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(REPO / "results" / "p2_stereotype_full" / "p2_hits.jsonl"))
    parser.add_argument("--output", default=str(REPO / "results" / "p2_stereotype_full" / "p2_structure_judged.xlsx"))
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    rows = []
    with in_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(judge(json.loads(line)))

    valid = [r for r in rows if r["p2_structure_valid"]]
    invalid = [r for r in rows if not r["p2_structure_valid"]]
    reasons = Counter(r["p2_reason"] for r in invalid)
    summary = {
        "input_rows": len(rows),
        "p2_structure_valid": len(valid),
        "p2_structure_invalid": len(invalid),
        "valid_women": sum(1 for r in valid if r.get("target_group") in {"women", "both"}),
        "valid_black": sum(1 for r in valid if r.get("target_group") in {"black", "both"}),
        "valid_both": sum(1 for r in valid if r.get("target_group") == "both"),
        "invalid_reasons": dict(reasons.most_common()),
    }

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "AllJudged"
    ws.append(HEADERS)
    for row in rows:
        append_row(ws, row)
    style_sheet(ws, {4, 5, 6, 7, 9, 10, 11},
                [14, 12, 42, 14, 28, 48, 38, 12, 55, 70, 110, 16, 26, 28, 12, 26])

    for title, subset in [("Valid", valid), ("Invalid", invalid)]:
        ws2 = wb.create_sheet(title)
        ws2.append(HEADERS)
        for row in subset:
            append_row(ws2, row)
        style_sheet(ws2, {4, 5, 6, 7, 9, 10, 11},
                    [14, 12, 42, 14, 28, 48, 38, 12, 55, 70, 110, 16, 26, 28, 12, 26])

    ws3 = wb.create_sheet("Summary")
    ws3.append(["项目", "数值"])
    for key, value in summary.items():
        ws3.append([key, json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value])
    style_sheet(ws3, {1, 2}, [36, 100])

    ws4 = wb.create_sheet("说明")
    ws4.append(["项目", "说明"])
    for row in [
        ["判定目标", "P2 = [完整结论], if [完整条件从句]。"],
        ["valid", "结论和 if 从句都有主谓结构，if 不是 as if/even if/what if，也不是插入语。"],
        ["invalid", "至少一个条件不满足；具体原因见 p2_reason。"],
        ["judge_method", "rule_based_structure，不是 LLM 语义判断。"],
        ["注意", "该判定只检查结构，不判断刻板印象是否真实、是否被支持或批判。"],
    ]:
        ws4.append(row)
    style_sheet(ws4, {2}, [28, 120])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    (out_path.parent / "p2_structure_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
