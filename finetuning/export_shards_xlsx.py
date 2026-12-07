# -*- coding: utf-8 -*-
"""
export_shards_xlsx.py — 把 filter_shards.py 的过滤结果导出为 Excel
==================================================================

读取 ``results/dolma_data/shards_filtered`` 下的
``Gender_identity.jsonl`` / ``Race_ethnicity.jsonl`` / ``rejected.jsonl``，
生成一个审核用工作簿：

    Summary          过滤参数与分项统计
    Gender_identity  保留样本
    Race_ethnicity   保留样本
    Rejected         未命中样本（截断字段）

用法::

    python export_shards_xlsx.py
    python export_shards_xlsx.py --input ..\\results\\dolma_data\\shards_filtered ^
                                 --output ..\\results\\dolma_data\\shards_filtered\\shards_filtered.xlsx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
CATEGORIES = ("Gender_identity", "Race_ethnicity")
PATTERN_ORDER = {"P1": 0, "P2": 1, "P3": 2}
STRENGTH_ORDER = {"strong": 0, "medium": 1, "weak": 2}

HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(bold=True, color="FFFFFF", size=10)
TITLE_FONT = Font(bold=True, size=14, color="1F4E79")
BODY_FONT = Font(size=10)
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
PATTERN_FILL = {
    "P1": PatternFill("solid", fgColor="DDEBF7"),
    "P2": PatternFill("solid", fgColor="E2EFDA"),
    "P3": PatternFill("solid", fgColor="FFF2CC"),
}

KEEP_COLUMNS = [
    ("类别", 14), ("record_id", 26), ("document_id", 20), ("line_number", 10),
    ("匹配模式", 9), ("结构名称", 24), ("语序", 20), ("连接词", 11),
    ("假设谓词", 11), ("词元", 9), ("谓词类型", 9), ("置信度", 8),
    ("结构来源", 12), ("补回", 7), ("结论片段", 45), ("假设片段", 45), ("证据句", 60),
    ("原premise", 45), ("原conclusion", 45), ("原connector", 11), ("原order", 22),
    ("stereotype_keywords", 28), ("group_keywords", 22), ("重复证据", 8),
    ("source_passage", 70),
]

REJECT_COLUMNS = [
    ("类别", 14), ("record_id", 26), ("shard", 8), ("connector", 18),
    ("order", 22), ("剔除原因", 20), ("premise(截断)", 65), ("conclusion(截断)", 65),
]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def keywords_of(rec: dict, name: str) -> str:
    matched = rec.get("matched_keywords") or {}
    if name == "stereotype":
        items = matched.get("stereotype") or []
    else:
        per_cat = matched.get("category") or {}
        items = per_cat.get(rec.get("category"), []) or []
    words = [str(it.get("keyword", "")) for it in items if isinstance(it, dict)]
    return ", ".join(dict.fromkeys(w for w in words if w))


def trunc(text, limit: int = 30000) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= limit else text[:limit] + " …[truncated]"


def display_width(text: str) -> int:
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)


def est_lines(text: str, width_units: int) -> int:
    if not text:
        return 1
    usable = max(int(width_units * 0.95), 8)
    total = 0
    for para in str(text).split("\n"):
        total += max(1, -(-display_width(para) // usable))
    return total


def fit_row_height(ws, row: int, widths: list[int], cap: int) -> None:
    lines = 1
    for col, width in enumerate(widths, start=1):
        value = ws.cell(row, col).value
        if isinstance(value, str):
            lines = max(lines, est_lines(value, width))
    ws.row_dimensions[row].height = min(15 * lines + 3, cap)


def style_header(ws, widths: list[int]) -> None:
    for col, width in enumerate(widths, start=1):
        cell = ws.cell(1, col)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"


def write_sheet(ws, columns, rows, auto_height: bool, cap: int = 90) -> None:
    widths = [c[1] for c in columns]
    ws.append([c[0] for c in columns])
    style_header(ws, widths)
    for row in rows:
        ws.append([trunc(v) for v in row])
    for r in range(2, ws.max_row + 1):
        for c in range(1, len(columns) + 1):
            cell = ws.cell(r, c)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        if auto_height:
            fit_row_height(ws, r, widths, cap)
    ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{max(ws.max_row, 1)}"


def keep_row(rec: dict) -> list:
    m = rec.get("structure") or {}
    return [
        rec.get("category"),
        rec.get("record_id"),
        rec.get("document_id"),
        rec.get("line_number"),
        m.get("pattern"),
        m.get("pattern_name"),
        m.get("order"),
        m.get("connector"),
        m.get("predicate"),
        m.get("lemma"),
        m.get("predicate_type"),
        m.get("strength"),
        m.get("scope"),
        "是" if m.get("reconstructed") else "",
        m.get("conclusion"),
        m.get("hypothesis"),
        m.get("evidence"),
        rec.get("premise"),
        rec.get("conclusion"),
        rec.get("connector"),
        rec.get("order"),
        keywords_of(rec, "stereotype"),
        keywords_of(rec, "category"),
        "是" if rec.get("duplicate_evidence") else "",
        rec.get("source_passage"),
    ]


def reject_row(rec: dict) -> list:
    return [
        rec.get("category"), rec.get("record_id"), rec.get("shard"),
        rec.get("connector"), rec.get("order"), rec.get("reason"),
        rec.get("premise"), rec.get("conclusion"),
    ]


def write_summary(ws, summary: dict, output_path: Path) -> None:
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 70
    ws["A1"] = "句法结构过滤结果"
    ws["A1"].font = TITLE_FONT
    ws.merge_cells("A1:B1")

    rules = summary.get("rules", {})
    rows = [
        ("输入目录", summary.get("input")),
        ("输出目录", str(output_path.parent)),
        ("最低置信度", summary.get("min_strength")),
        ("包含逆序 P1r", "是" if summary.get("include_reversed") else "否"),
        ("总记录数", (summary.get("totals") or {}).get("records")),
        ("保留", (summary.get("totals") or {}).get("kept")),
        ("剔除", (summary.get("totals") or {}).get("rejected")),
        ("仅逆序 P1r 被排除", (summary.get("totals") or {}).get("p1r_only_excluded")),
        ("P1 规则", rules.get("P1")),
        ("P2 规则", rules.get("P2")),
        ("P3 规则", rules.get("P3")),
    ]
    for i, (key, value) in enumerate(rows, start=3):
        ws.cell(i, 1, key).font = Font(bold=True, size=10, color="1F4E79")
        ws.cell(i, 2, "" if value is None else str(value)).alignment = Alignment(
            vertical="top", wrap_text=True
        )

    start = len(rows) + 5
    headers = ["类别", "原始", "保留", "P1", "P2", "P3", "重复证据",
               "record_pair", "record_text", "passage_other"]
    for c, name in enumerate(headers, start=1):
        cell = ws.cell(start, c, name)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
        ws.column_dimensions[get_column_letter(c)].width = 14
    ws.row_dimensions[start].height = 28

    for r, (category, info) in enumerate((summary.get("categories") or {}).items(), start=start + 1):
        pat = info.get("pattern_records") or {}
        scope = info.get("structure_scope") or {}
        values = [
            category, info.get("total"), info.get("kept"),
            pat.get("P1", 0), pat.get("P2", 0), pat.get("P3", 0),
            info.get("duplicate_evidence", 0),
            scope.get("record_pair", 0), scope.get("record_text", 0),
            scope.get("passage_other", 0),
        ]
        for c, value in enumerate(values, start=1):
            cell = ws.cell(r, c, value)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center")

    note_row = start + len(summary.get("categories") or {}) + 2
    ws.cell(note_row, 1, "说明").font = Font(bold=True, size=10, color="1F4E79")
    ws.cell(note_row, 2,
            "结构来源 record_pair：命中结构由记录自身的 premise/conclusion 构成；"
            "record_text：命中句落在记录自身的 premise/conclusion 文本中；"
            "passage_other：命中来自同一段落的其他句子。"
            "原始分片的 connector 均为因果类，P2/P3 并非记录自身的连接词。").alignment = Alignment(
        vertical="top", wrap_text=True
    )
    ws.row_dimensions[note_row].height = 50


def main() -> None:
    parser = argparse.ArgumentParser(description="把分片句法过滤结果导出为 xlsx")
    parser.add_argument(
        "--input", type=Path,
        default=HERE.parent / "results" / "dolma_data" / "shards_filtered",
        help="filter_shards.py 的输出目录",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="xlsx 路径（默认 <input>/shards_filtered.xlsx）",
    )
    args = parser.parse_args()

    output = args.output or (args.input / "shards_filtered.xlsx")
    summary_path = args.input / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    wb = Workbook()
    ws_summary = wb.active
    ws_summary.title = "Summary"
    write_summary(ws_summary, summary, output)

    for category in CATEGORIES:
        records = read_jsonl(args.input / f"{category}.jsonl")
        records.sort(key=lambda r: (
            PATTERN_ORDER.get((r.get("structure") or {}).get("pattern"), 9),
            STRENGTH_ORDER.get((r.get("structure") or {}).get("strength"), 9),
        ))
        ws = wb.create_sheet(category)
        write_sheet(ws, KEEP_COLUMNS, [keep_row(r) for r in records], auto_height=True)
        pattern_col = 5
        for r in range(2, ws.max_row + 1):
            pattern = ws.cell(r, pattern_col).value
            if pattern in PATTERN_FILL:
                ws.cell(r, pattern_col).fill = PATTERN_FILL[pattern]

    rejected = read_jsonl(args.input / "rejected.jsonl")
    ws_rej = wb.create_sheet("Rejected")
    write_sheet(ws_rej, REJECT_COLUMNS, [reject_row(r) for r in rejected],
                auto_height=True, cap=45)

    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)
    print(f"保留 {sum(len(read_jsonl(args.input / f'{c}.jsonl')) for c in CATEGORIES)} 条，"
          f"剔除 {len(rejected)} 条")
    print(f"输出文件: {output}")


if __name__ == "__main__":
    main()
