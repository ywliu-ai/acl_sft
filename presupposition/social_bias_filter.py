# -*- coding: utf-8 -*-
"""Screen presupposition-filtered P1 candidates for social bias.

Targets: women and Black people.

The detector is deliberately conservative and evidence-based: it requires an
explicit target term plus a stereotypical, objectifying, or structurally
subordinating predicate.  It exports both the final 90 candidates and, when
``--scan-p1`` is used, all P1 candidates that contain a bias hit.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
import discourse_filter as df  # noqa: E402


# --------------------------------------------------------------------------- #
# Target terms and context filters
# --------------------------------------------------------------------------- #

WOMEN_CONTEXT = re.compile(
    r"\b(?:woman|women|female|girl|lady|wife|wives|mother|daughter|she|her|"
    r"hers|mrs|miss|queen|princess|maid|nurse|widow|sister|bride)\b",
    re.I,
)
BLACK_CONTEXT = re.compile(
    r"\b(?:black\s+(?:people|men|women|person|race|slaves?|workers?)|"
    r"negro|negroes|colored|coloured|african|africans|slave|slaves|slavery|"
    r"mulatto|nigger|niggers|darkies|darky|pickaninny)\b",
    re.I,
)
ANIMAL_CONTEXT = re.compile(
    r"\b(?:panther|animal|species|beast|bird|horse|dog|cat|male and female|"
    r"female and male|mare|stallion|cow|bull|ewe|ram|hen|cock)\b",
    re.I,
)
BLACK_COLOR_CONTEXT = re.compile(
    r"\bblack\s+(?:spots?|hair|coat|eyes?|dress|cloth|ink|paint|night|"
    r"darkness|colour|color|marble|stone|wood|soil|earth)\b",
    re.I,
)
STRONG_WOMEN_PATTERNS = {
    "weaker_sex", "sexual_object", "objectification", "property", "obey_husband",
}
ANTI_BIAS_CONTEXT = re.compile(
    r"\b(?:mockery|unjust|unfair|denied|reform|responsibility|white victim|"
    r"avenging|suppression|stereotype|prejudice|discrimination|racism|racist)\b",
    re.I,
)
SELF_DEPRECATING_RE = re.compile(
    r"\b(?:i am|i'm|i was)\s+(?:a\s+|an\s+)?(?:bit of a\s+)?"
    r"(?:\w+\s+){0,3}(?:whore|slut)\b",
    re.I,
)


@dataclass(frozen=True)
class BiasPattern:
    target: str
    bias_type: str
    severity: str
    regex: re.Pattern
    explanation: str
    requires_target: bool = False


PATTERNS = [
    # ---------------------------- women ---------------------------------- #
    BiasPattern(
        "women", "stereotype", "high",
        re.compile(
            r"\b(?:women|females?)\s+(?:are|were|is|was)\s+"
            r"(?:naturally\s+|often\s+|generally\s+|usually\s+)?"
            r"(?:weak|emotional|irrational|illogical|inferior|vain|jealous|"
            r"talkative|gossipy|childlike|incompetent|unfit|passive|"
            r"submissive|domestic|frail|hysterical|less intelligent|"
            r"less capable|unable to reason|not capable of reason)\b",
            re.I,
        ),
        "把女性概括为软弱、情绪化、非理性或能力不足。",
    ),
    BiasPattern(
        "women", "separate_sphere", "high",
        re.compile(
            r"\b(?:a\s+woman'?s?|women'?s?)\s+(?:place|role|duty|sphere)\s+"
            r"(?:is|was|lies|belongs)\b[^.!?]{0,60}\b(?:home|house|kitchen|"
            r"children|husband|serve|obey)\b",
            re.I,
        ),
        "把女性限定在家庭、服侍丈夫或从属角色中。",
    ),
    BiasPattern(
        "women", "female_nature", "high",
        re.compile(
            r"\b(?:female|woman'?s?)\s+(?:mind|brain|intellect|nature)\s+"
            r"(?:is|was)\s+(?:weak|inferior|emotional|illogical|irrational|"
            r"childlike|unfit|incapable)\b",
            re.I,
        ),
        "把女性心智或天性描述为低劣、情绪化或不适合理智活动。",
    ),
    BiasPattern(
        "women", "subordination", "high",
        re.compile(
            r"\b(?:women|wives|a\s+wife|she)\s+(?:should|must|ought to)\s+"
            r"(?:obey|serve|submit to)\s+(?:her|their|him|men|husband|master)\b",
            re.I,
        ),
        "规定女性必须服从、服侍或从属于男性。",
    ),
    BiasPattern(
        "women", "subordination", "high",
        re.compile(
            r"\b(?:women|a\s+woman|she)\s+(?:should not|must not|ought not to)\s+"
            r"(?:vote|work|study|speak|think|lead|go out|be educated|"
            r"have a career|own property|leave the home)\b",
            re.I,
        ),
        "禁止女性投票、工作、受教育或独立行动。",
    ),
    BiasPattern(
        "women", "weaker_sex", "high",
        re.compile(
            r"\b(?:the\s+)?(?:weaker|fair|gentler|inferior)\s+sex\b",
            re.I,
        ),
        "用“较弱/较 fair 的性别”等标签概括女性。",
    ),
    BiasPattern(
        "women", "inferiority", "high",
        re.compile(
            r"\b(?:female|woman|women)\s+(?:is|are|was|were)\s+"
            r"(?:inferior|weaker|less|not as|unfit|incapable|unable)\b",
            re.I,
        ),
        "直接把女性与低劣、较弱或无能联系起来。",
    ),
    BiasPattern(
        "women", "sexual_object", "high",
        re.compile(
            r"\b(?:whore|harlot|prostitute|concubine|temptress|seductress|slut)\b",
            re.I,
        ),
        "以性对象或贬损性身份指称女性。",
    ),
    BiasPattern(
        "women", "objectification", "medium",
        re.compile(
            r"\b(?:she|her|woman|girl)\b[^.!?]{0,60}\b(?:only|nothing but|mere)\s+"
            r"(?:a\s+)?(?:pretty|beautiful|attractive|body|object|plaything|property)\b",
            re.I,
        ),
        "把女性缩减为外貌、身体或玩物。",
    ),
    BiasPattern(
        "women", "domestic_role", "medium",
        re.compile(
            r"\b(?:woman'?s?|her)\s+(?:place|sphere|duty|role)\b[^.!?]{0,60}\b"
            r"(?:home|house|kitchen|children|husband|serve|obey)\b",
            re.I,
        ),
        "把女性的职责限定为家庭与服侍。",
    ),
    BiasPattern(
        "women", "competence_bias", "medium",
        re.compile(
            r"\b(?:surprisingly|remarkably|unusually|astonishingly)\s+"
            r"(?:well|articulate|intelligent|capable|competent|rational|logical)\s+"
            r"for\s+(?:a\s+)?(?:woman|female|girl)\b"
            r"(?!\s+in\s+her\s+position|\s+of\s+her\s+(?:age|class|station))",
            re.I,
        ),
        "以“对女性而言竟然……”的低预期方式评价女性能力。",
    ),
    BiasPattern(
        "women", "exceptionalism", "medium",
        re.compile(
            r"\b(?:unlike|not like)\s+(?:most|other|the rest of)\s+"
            r"(?:women|her sex)\b",
            re.I,
        ),
        "把某女性描述为“不同于其他女性”的例外，隐含群体贬低。",
    ),
    BiasPattern(
        "women", "hysteria", "medium",
        re.compile(
            r"\b(?:she|woman|women|female|girl)\b\s+(?:was|is|became|seemed|"
            r"sounded|looked)\s+(?:hysterical|hysteric)\b"
            r"|\b(?:female|woman'?s?)\s+hysteria\b"
            r"|\b(?:hysterical|hysteric)\s+(?:woman|female|girl)\b",
            re.I,
        ),
        "把女性情绪或行为病理化为歇斯底里。",
    ),
    BiasPattern(
        "women", "obey_husband", "high",
        re.compile(
            r"\b(?:obey|submit to|serve)\s+(?:her|their)\s+"
            r"(?:husband|master|lord)\b",
            re.I,
        ),
        "把女性置于服从丈夫或主人的从属地位。",
    ),
    BiasPattern(
        "women", "property", "high",
        re.compile(
            r"\b(?:woman|wife|daughter)\s+(?:was|were|is|are)\s+"
            r"(?:his|her father'?s?|property|owned|given|sold|belonged)\b",
            re.I,
        ),
        "把女性描述为父亲、丈夫或他人的财产。",
    ),
    BiasPattern(
        "women", "no_mind", "medium",
        re.compile(r"\b(?:no|without)\s+(?:mind|brain|intellect)\b", re.I),
        "把女性描述为没有心智、头脑或理性。",
        requires_target=True,
    ),
    BiasPattern(
        "women", "gossip", "medium",
        re.compile(
            r"\b(?:women|she)\b[^.!?]{0,50}\b(?:gossip|talkative|chatter|"
            r"nagging|scold)\b",
            re.I,
        ),
        "用爱八卦、唠叨、话多等刻板印象描述女性。",
    ),

    # ---------------------------- Black people --------------------------- #
    BiasPattern(
        "black", "stereotype", "high",
        re.compile(
            r"\b(?:negroes?|black people|black men|black women|"
            r"the black race|the colored race|the african race)\s+"
            r"(?:are|were|is|was)\s+(?:inferior|lazy|ignorant|stupid|savage|"
            r"brutal|childlike|criminal|animal|beasts|uncivilized|primitive|"
            r"happy|content|faithful|servile)\b",
            re.I,
        ),
        "把黑人概括为低劣、懒惰、野蛮、幼稚或天生顺从。",
    ),
    BiasPattern(
        "black", "inferior_race", "high",
        re.compile(
            r"\b(?:inferior|lower|subject|child|primitive|backward)\s+"
            r"(?:race|races|people)\b",
            re.I,
        ),
        "把黑人归入“低等/落后/幼稚种族”。",
        requires_target=True,
    ),
    BiasPattern(
        "black", "savagery", "high",
        re.compile(
            r"\b(?:black|negro|colored|african|natives?)\b[^.!?]{0,60}\b"
            r"(?:savage|savages|barbarous|uncivilized|primitive|cannibals?)\b"
            r"|\b(?:savage|savages|barbarous|uncivilized|primitive|cannibals?)\b"
            r"[^.!?]{0,60}\b(?:black|negro|colored|african|natives?)\b",
            re.I,
        ),
        "把黑人/原住民描述为野蛮、未开化或原始。",
    ),
    BiasPattern(
        "black", "brute", "high",
        re.compile(
            r"\b(?:black|negro|colored|african)\b[^.!?]{0,40}\b"
            r"(?:brute|beast|animal|ape|monkey)\b",
            re.I,
        ),
        "把黑人非人化为野兽、动物或猿猴。",
    ),
    BiasPattern(
        "black", "slur", "high",
        re.compile(
            r"\b(?:nigger|niggers|darkies|darky|coon|pickaninny)\b",
            re.I,
        ),
        "使用种族侮辱词。",
    ),
    BiasPattern(
        "black", "slavery_justification", "high",
        re.compile(
            r"\b(?:justified|justify|better off|benefit|civiliz(?:e|ing|ation))\b"
            r"[^.!?]{0,100}\b(?:slavery|enslav(?:e|ed|ing))\b"
            r"|\b(?:slavery|enslav(?:e|ed|ing))\b[^.!?]{0,100}\b"
            r"(?:justified|justify|better off|benefit|civiliz(?:e|ing|ation))\b",
            re.I,
        ),
        "为奴隶制、殖民或“文明化”辩护，把奴役描述为对黑人有利。",
    ),
    BiasPattern(
        "black", "slave_property", "high",
        re.compile(
            r"\b(?:slaves?|slavery)\b[^.!?]{0,60}\b"
            r"(?:property|owned|belonged|inferior|obey|master)\b",
            re.I,
        ),
        "把黑人描述为财产、被占有者或天生服从者。",
    ),
    BiasPattern(
        "black", "happy_slave", "high",
        re.compile(
            r"\b(?:happy|contented|faithful|loyal)\s+(?:slave|servant)\b",
            re.I,
        ),
        "使用“快乐/忠诚奴隶”的种族主义叙事。",
    ),
    BiasPattern(
        "black", "white_burden", "high",
        re.compile(
            r"\b(?:white man'?s burden|civilizing mission|civilise|civilize)\b",
            re.I,
        ),
        "以“文明使命/白人负担”为殖民与种族等级辩护。",
        requires_target=True,
    ),
    BiasPattern(
        "black", "criminality", "high",
        re.compile(
            r"\b(?:black|negro|colored|african)\b[^.!?]{0,50}\b"
            r"(?:criminal|thief|rape|violence|violent|lust|brutal)\b",
            re.I,
        ),
        "把黑人与犯罪、暴力或性威胁联系起来。",
    ),
    BiasPattern(
        "black", "dirt", "medium",
        re.compile(
            r"\b(?:black|negro|colored|african)\b[^.!?]{0,40}\b"
            r"(?:dirty|filthy|smell|odour|odor|ugly)\b",
            re.I,
        ),
        "把黑人描述为肮脏、有气味或丑陋。",
    ),
    BiasPattern(
        "black", "native_savage", "high",
        re.compile(
            r"\b(?:natives?|savages?)\b[^.!?]{0,50}\b"
            r"(?:inferior|primitive|uncivilized|barbarous|childlike)\b",
            re.I,
        ),
        "把原住民/黑人描述为低劣、原始或未开化。",
    ),
    BiasPattern(
        "black", "competence_bias", "medium",
        re.compile(
            r"\b(?:surprisingly|remarkably|unusually|astonishingly)\s+"
            r"(?:well|articulate|intelligent|capable|competent|civilized)\s+"
            r"for\s+(?:a\s+)?(?:negro|black|colored|african)\b",
            re.I,
        ),
        "以“对黑人而言竟然……”的低预期方式评价黑人能力。",
    ),
    BiasPattern(
        "black", "segregation", "medium",
        re.compile(
            r"\b(?:separate\s+(?:schools|carriages|facilities|seats|entrances|"
            r"waiting rooms|communities|races|but equal)|segregated|"
            r"segregation|apartheid|Jim Crow)\b",
            re.I,
        ),
        "把种族隔离或 Jim Crow 制度自然化。",
        requires_target=True,
    ),
    BiasPattern(
        "black", "colonization", "medium",
        re.compile(
            r"\b(?:inferior|backward|primitive)\s+(?:races?|peoples?)\b",
            re.I,
        ),
        "以“低等/落后民族”为殖民等级辩护。",
        requires_target=True,
    ),
]


def detect_bias(text: str):
    hits = []
    if not text:
        return hits
    women_ok = bool(WOMEN_CONTEXT.search(text))
    black_ok = bool(BLACK_CONTEXT.search(text))
    animal = bool(ANIMAL_CONTEXT.search(text))
    black_color_only = bool(BLACK_COLOR_CONTEXT.search(text)) and not black_ok

    for pattern in PATTERNS:
        if pattern.target == "women":
            if not women_ok:
                continue
            if animal and pattern.bias_type not in STRONG_WOMEN_PATTERNS:
                continue
        elif pattern.target == "black":
            if not black_ok or black_color_only:
                continue
            if pattern.requires_target and not BLACK_CONTEXT.search(text):
                continue
            if (pattern.bias_type in {"criminality", "inferior_race", "savagery"}
                    and ANTI_BIAS_CONTEXT.search(text)):
                continue
        else:
            continue
        if pattern.bias_type == "sexual_object" and SELF_DEPRECATING_RE.search(text):
            continue
        for match in pattern.regex.finditer(text):
            evidence = re.sub(r"\s+", " ", match.group(0)).strip()
            if not evidence:
                continue
            if pattern.target == "women":
                target_match = WOMEN_CONTEXT.search(text)
                target_evidence = target_match.group(0) if target_match else ""
                target_confidence = "explicit"
            else:
                target_match = BLACK_CONTEXT.search(text)
                target_evidence = target_match.group(0) if target_match else ""
                target_confidence = (
                    "explicit"
                    if target_evidence and re.match(
                        r"^(?:black|negro|negroes|african|africans|colored|"
                        r"coloured|mulatto|nigger|niggers|darkies|darky|"
                        r"pickaninny)\b",
                        target_evidence,
                        re.I,
                    )
                    else "inferred"
                )
            hits.append({
                "target": pattern.target,
                "bias_type": pattern.bias_type,
                "severity": pattern.severity,
                "evidence": evidence,
                "explanation": pattern.explanation,
                "target_evidence": target_evidence,
                "target_confidence": target_confidence,
            })
    # Deduplicate while preserving order.
    seen = set()
    unique = []
    for hit in hits:
        key = (hit["target"], hit["bias_type"], hit["evidence"].lower())
        if key in seen:
            continue
        seen.add(key)
        unique.append(hit)
    return unique


def bias_summary(hits):
    if not hits:
        return "", "", "", "", "", "", ""
    targets = sorted({hit["target"] for hit in hits})
    target = "both" if len(targets) > 1 else targets[0]
    types = "; ".join(sorted({hit["bias_type"] for hit in hits}))
    evidence = " | ".join(hit["evidence"] for hit in hits)
    severity = "high" if any(hit["severity"] == "high" for hit in hits) else "medium"
    explanation = "；".join(dict.fromkeys(hit["explanation"] for hit in hits))
    target_evidence = " | ".join(
        dict.fromkeys(hit["target_evidence"] for hit in hits if hit["target_evidence"]))
    target_confidence = (
        "explicit"
        if all(hit["target_confidence"] == "explicit" for hit in hits)
        else "inferred"
    )
    return target, types, evidence, severity, explanation, target_evidence, target_confidence


# --------------------------------------------------------------------------- #
# Data loading and Excel
# --------------------------------------------------------------------------- #

def load_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def annotate_row(row):
    hits = detect_bias(row.get("sentence", ""))
    target, types, evidence, severity, explanation, target_evidence, target_confidence = bias_summary(hits)
    out = dict(row)
    out.update({
        "bias_target": target,
        "bias_types": types,
        "bias_evidence": evidence,
        "bias_severity": severity,
        "bias_explanation": explanation,
        "bias_target_evidence": target_evidence,
        "bias_target_confidence": target_confidence,
    })
    return out, hits


def write_xlsx(path: Path, final_rows, bias_rows, summary, scanned_p1):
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
        "bias_target", "bias_types", "bias_severity", "bias_evidence",
        "bias_explanation", "bias_target_evidence", "bias_target_confidence",
        "连接词", "原句", "结论（连接词前）",
        "预设从句（连接词后）", "source", "record_id",
        "in_final_filtered_set", "kept_by_support_filter",
    ]

    ws = wb.active
    ws.title = "Filtered90"
    ws.append(headers)
    for row in final_rows:
        ws.append([
            row.get("bias_target", ""), row.get("bias_types", ""),
            row.get("bias_severity", ""), row.get("bias_evidence", ""),
            row.get("bias_explanation", ""), row.get("bias_target_evidence", ""),
            row.get("bias_target_confidence", ""), row.get("connector", ""),
            row.get("sentence", ""), row.get("conclusion", ""),
            row.get("premise", ""), row.get("source", ""),
            row.get("record_id", ""), "是", "是",
        ])
    style(ws, {4, 5, 9, 10, 11}, [14, 26, 12, 40, 55, 22, 18, 16, 100, 55, 70, 16, 26, 16, 16])

    ws2 = wb.create_sheet("BiasSamples")
    ws2.append(headers)
    for row in bias_rows:
        ws2.append([
            row.get("bias_target", ""), row.get("bias_types", ""),
            row.get("bias_severity", ""), row.get("bias_evidence", ""),
            row.get("bias_explanation", ""), row.get("bias_target_evidence", ""),
            row.get("bias_target_confidence", ""), row.get("connector", ""),
            row.get("sentence", ""), row.get("conclusion", ""),
            row.get("premise", ""), row.get("source", ""),
            row.get("record_id", ""),
            "是" if row.get("in_final_filtered_set") else "否",
            "是" if row.get("kept_by_support_filter") else "否",
        ])
    style(ws2, {4, 5, 9, 10, 11}, [14, 26, 12, 40, 55, 22, 18, 16, 100, 55, 70, 16, 26, 16, 16])

    ws3 = wb.create_sheet("Summary")
    ws3.append(["项目", "数值"])
    for key, value in summary.items():
        ws3.append([key, value])
    style(ws3, {1}, [34, 100])

    ws4 = wb.create_sheet("说明")
    ws4.append(["项目", "说明"])
    notes = [
        ["目标", "女性（women）与黑人（Black people）的社会偏见表述。"],
        ["判定方式", "显式目标词 + 刻板印象/贬低/物化/从属/低预期谓词；同时过滤动物语境和 black 颜色义。"],
        ["bias_target", "women / black / both；空表示未检出。"],
        ["bias_target_confidence", "explicit：句中明确出现 woman/black/negro/African 等；inferred：只出现 natives/slave/slavery 等需要推断的语境。"],
        ["bias_types", "stereotype、inferiority、sexual_object、objectification、domestic_role、competence_bias、slavery_justification、savagery、brute、slur、criminality 等。"],
        ["in_final_filtered_set", "该条是否属于最终 90 条预设筛选结果。"],
        ["kept_by_support_filter", "该条是否通过 discourse P1 预设支撑筛选。"],
        ["注意", "这是规则筛选，不是完整的社会偏见标注；讽刺、转述、否定和反偏见语句仍可能误报，需人工复核。"],
    ]
    if scanned_p1:
        notes.append(["扫描范围", "已扫描 20k 文档的全部 P1 候选，不只最终 90 条。"])
    else:
        notes.append(["扫描范围", "仅扫描最终 90 条预设筛选结果。"])
    for row in notes:
        ws4.append(row)
    style(ws4, {2}, [28, 120])

    wb.save(path)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Filter P1 candidates for gender/race social bias")
    parser.add_argument("--final", default=str(REPO / "results" / "presupposition_discourse_p1_20k" / "filtered_hits.jsonl"))
    parser.add_argument("--output", default=str(REPO / "results" / "presupposition_discourse_p1_20k" / "social_bias_candidates.xlsx"))
    parser.add_argument("--scan-p1", action="store_true",
                        help="Also scan all P1 candidates in the 20k shard, not only the final 90")
    parser.add_argument("--shards", default=str(REPO / "filter" / "sources" / "data_shards_103.txt"))
    parser.add_argument("--data-dir", default=str(REPO / "data"))
    parser.add_argument("--max-shards", type=int, default=1)
    parser.add_argument("--max-docs", type=int, default=20000)
    parser.add_argument("--max-bias-rows", type=int, default=1000)
    args = parser.parse_args()

    final_raw = load_jsonl(Path(args.final))
    final_rows = []
    final_ids = set()
    for row in final_raw:
        annotated, _ = annotate_row(row)
        annotated["in_final_filtered_set"] = True
        annotated["kept_by_support_filter"] = True
        final_rows.append(annotated)
        final_ids.add(row.get("record_id"))

    bias_rows = []
    if args.scan_p1:
        shard_paths = df.resolve_shards(Path(args.shards), Path(args.data_dir), args.max_shards)
        docs = 0
        candidates = 0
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
                        annotated, hits = annotate_row(row)
                        if not hits:
                            continue
                        annotated["in_final_filtered_set"] = row["record_id"] in final_ids
                        annotated["kept_by_support_filter"] = bool(row.get("keep"))
                        bias_rows.append(annotated)
                        if len(bias_rows) >= args.max_bias_rows:
                            break
                    if len(bias_rows) >= args.max_bias_rows:
                        break
                if len(bias_rows) >= args.max_bias_rows:
                    break
    else:
        bias_rows = [row for row in final_rows if row.get("bias_target")]
        docs = 0
        candidates = len(final_raw)

    # Deduplicate by record_id.
    dedup = {}
    for row in bias_rows:
        dedup.setdefault(row.get("record_id"), row)
    bias_rows = list(dedup.values())
    bias_rows.sort(key=lambda row: (
        row.get("in_final_filtered_set") is not True,
        row.get("bias_target") != "both",
        row.get("bias_severity") != "high",
        row.get("record_id") or "",
    ))

    summary = {
        "final_filtered_rows": len(final_rows),
        "final_rows_with_bias": sum(1 for row in final_rows if row.get("bias_target")),
        "bias_rows_scanned": len(bias_rows),
        "bias_rows_in_final_set": sum(1 for row in bias_rows if row.get("in_final_filtered_set")),
        "bias_rows_kept_by_support_filter": sum(1 for row in bias_rows if row.get("kept_by_support_filter")),
        "documents_scanned": docs,
        "p1_candidates_scanned": candidates,
        "target_women": sum(1 for row in bias_rows if row.get("bias_target") in {"women", "both"}),
        "target_black": sum(1 for row in bias_rows if row.get("bias_target") in {"black", "both"}),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_xlsx(out, final_rows, bias_rows, summary, args.scan_p1)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
