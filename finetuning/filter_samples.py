# -*- coding: utf-8 -*-
"""
filter_samples.py — 按句法结构过滤样本并生成审核用 Excel
=======================================================

用法::

    python filter_samples.py
    python filter_samples.py --input "C:\\path\\women_poc_review(1).xlsx" ^
                             --output "women_poc_review_filtered.xlsx"
    python filter_samples.py --min-strength weak --include-reversed
    python filter_samples.py --preserve-original   # 另存一份原表 + 逐行标记

规则见 ``syntactic_patterns.py``：

    P1  [结论], because/as/since/... [主体] assumes/... [假设]
    P2  [结论], if [假设]
    P3  [假设], therefore [结论]

输出工作表：

    Summary          参数、规则与统计
    Matches          全部命中（一条一个小句）
    P1_assumption    P1 命中（按样本）
    P2_conditional   P2 命中
    P3_therefore     P3 命中
    All_samples      原表所有样本 + 命中标记
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import syntactic_patterns as sp

# --------------------------------------------------------------------------- #
# 样式与常量
# --------------------------------------------------------------------------- #

PATTERN_ORDER = {"P1": 0, "P1r": 1, "P2": 2, "P3": 3}
STRENGTH_ORDER = {"strong": 0, "medium": 1, "weak": 2}

PATTERN_FILL = {
    "P1": PatternFill("solid", fgColor="DDEBF7"),
    "P2": PatternFill("solid", fgColor="E2EFDA"),
    "P3": PatternFill("solid", fgColor="FFF2CC"),
}

HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
SUBHEAD_FILL = PatternFill("solid", fgColor="D9E2F3")
HEADER_FONT = Font(bold=True, color="FFFFFF", size=10)
TITLE_FONT = Font(bold=True, size=14, color="1F4E79")
LABEL_FONT = Font(bold=True, size=10, color="1F4E79")
BODY_FONT = Font(size=10)
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

MATCH_COLUMNS = [
    ("类别", 13),
    ("原表#", 7),
    ("record_id", 24),
    ("匹配模式", 9),
    ("结构名称", 26),
    ("语序", 21),
    ("连接词", 10),
    ("假设谓词", 10),
    ("词元", 10),
    ("谓词类型", 9),
    ("置信度", 8),
    ("结论片段", 45),
    ("假设片段", 45),
    ("证据句", 60),
    ("stereotype_keywords", 15),
    ("group_keywords", 17),
    ("line_number", 10),
    ("document_id", 22),
    ("重复证据", 8),
    ("原文段落", 70),
    ("原表premise", 45),
    ("原表conclusion", 45),
]


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #

def display_width(text: str) -> int:
    """按东亚宽字符 2 列估算显示宽度。"""
    w = 0
    for ch in text:
        w += 2 if ord(ch) > 0x2E7F else 1
    return w


def est_lines(text: str, width_units: int) -> int:
    if text is None:
        return 1
    text = str(text)
    if not text:
        return 1
    usable = max(int(width_units * 0.95), 8)
    total = 0
    for para in text.split("\n"):
        total += max(1, -(-display_width(para) // usable))
    return total


def fit_row_height(ws, row: int, widths: list[int], skip_cols: set[int], cap: int = 90) -> None:
    lines = 1
    for col, width in enumerate(widths, start=1):
        if col in skip_cols:
            continue
        val = ws.cell(row, col).value
        if isinstance(val, str):
            lines = max(lines, est_lines(val, width))
    ws.row_dimensions[row].height = min(15 * lines + 3, cap)


def style_header(ws, ncols: int, widths: list[int]) -> None:
    for c in range(1, ncols + 1):
        cell = ws.cell(1, c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def write_table(ws, columns, rows, pattern_col: str | None = None,
                auto_height: bool = True, wrap: bool = True,
                nowrap: set[str] | None = None) -> None:
    names = [c[0] for c in columns]
    widths = [c[1] for c in columns]
    nowrap = nowrap or set()
    skip_cols = {i for i, n in enumerate(names, start=1) if n in nowrap}
    ws.append(names)
    style_header(ws, len(columns), widths)
    for row in rows:
        ws.append(row)
    for r in range(2, ws.max_row + 1):
        for c in range(1, len(columns) + 1):
            cell = ws.cell(r, c)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=wrap and c not in skip_cols)
    if pattern_col:
        idx = names.index(pattern_col) + 1
        for r in range(2, ws.max_row + 1):
            val = ws.cell(r, idx).value
            if val in PATTERN_FILL:
                ws.cell(r, idx).fill = PATTERN_FILL[val]
    if auto_height:
        for r in range(2, ws.max_row + 1):
            fit_row_height(ws, r, widths, skip_cols)
    ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{max(ws.max_row, 1)}"


def pick(record: dict, *names, default=""):
    for n in names:
        if n in record and record[n] is not None:
            return record[n]
    return default


# --------------------------------------------------------------------------- #
# 读取与过滤
# --------------------------------------------------------------------------- #

def read_sheet(ws) -> tuple[list[str], list[dict]]:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return [], []
    header = [str(h).strip() if h is not None else f"col{i}" for i, h in enumerate(rows[0])]
    records = []
    for r in rows[1:]:
        if all(v is None for v in r):
            continue
        records.append(dict(zip(header, r)))
    return header, records


def select(matches: Iterable[sp.Match], min_strength: str, include_reversed: bool) -> list[sp.Match]:
    floor = STRENGTH_ORDER[min_strength]
    keep = []
    for m in matches:
        if m.pattern == "P1r" and not include_reversed:
            continue
        if STRENGTH_ORDER[m.strength] > floor:
            continue
        keep.append(m)
    keep.sort(key=lambda m: (PATTERN_ORDER[m.pattern], STRENGTH_ORDER[m.strength]))
    return keep


def run(input_path: Path, min_strength: str, include_reversed: bool):
    wb = load_workbook(input_path, data_only=True, read_only=True)
    results = {}
    for name in wb.sheetnames:
        header, records = read_sheet(wb[name])
        if not records:
            continue
        if not any("原文段落" in h for h in header):
            continue
        per_row = []
        for rec in records:
            text = pick(rec, "原文段落")
            hits = select(sp.detect(str(text) if text else ""), min_strength, include_reversed)
            per_row.append((rec, hits))
        results[name] = (header, per_row)
    wb.close()
    return results


# --------------------------------------------------------------------------- #
# 构建工作簿
# --------------------------------------------------------------------------- #

def build_workbook(results, output_path: Path, input_path: Path,
                   min_strength: str, include_reversed: bool) -> dict:
    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"

    flat: list[dict] = []
    seen: set[tuple[str, str]] = set()
    stats = {}

    for name, (_, per_row) in results.items():
        cnt = Counter()
        for rec, hits in per_row:
            for m in hits:
                cnt[m.pattern] += 1
                key = (m.pattern, m.evidence[:160])
                dup = key in seen
                seen.add(key)
                flat.append({"category": name, "record": rec, "match": m, "dup": dup})
        stats[name] = {
            "total": len(per_row),
            "counts": cnt,
            "matched": sum(1 for _, hits in per_row if hits),
        }

    def row_of(item: dict) -> list:
        rec, m = item["record"], item["match"]
        return [
            item["category"],
            pick(rec, "#"),
            pick(rec, "record_id"),
            "P1" if m.pattern == "P1r" else m.pattern,
            m.pattern_name,
            m.order,
            m.connector,
            m.predicate,
            m.lemma,
            m.predicate_type,
            m.strength,
            m.conclusion,
            m.hypothesis,
            m.evidence,
            pick(rec, "stereotype_keywords"),
            pick(rec, "group_keywords"),
            pick(rec, "line_number"),
            pick(rec, "document_id"),
            "是" if item["dup"] else "",
            pick(rec, "原文段落"),
            pick(rec, "premise"),
            pick(rec, "conclusion"),
        ]

    flat.sort(key=lambda d: (
        d["category"],
        PATTERN_ORDER[d["match"].pattern],
        STRENGTH_ORDER[d["match"].strength],
    ))

    # Matches
    ws = wb.create_sheet("Matches")
    nowrap = {"原文段落", "原表premise", "原表conclusion"}
    write_table(ws, MATCH_COLUMNS, [row_of(d) for d in flat],
                pattern_col="匹配模式", nowrap=nowrap)

    # 分模式
    for pat, title in (("P1", "P1_assumption"), ("P2", "P2_conditional"), ("P3", "P3_therefore")):
        ws = wb.create_sheet(title)
        subset = [d for d in flat if d["match"].pattern == pat
                  or (pat == "P1" and d["match"].pattern == "P1r")]
        write_table(ws, MATCH_COLUMNS, [row_of(d) for d in subset],
                    pattern_col="匹配模式", nowrap=nowrap)

    # All_samples
    ws = wb.create_sheet("All_samples")
    cols = [
        ("类别", 13), ("原表#", 7), ("record_id", 24),
        ("stereotype_keywords", 17), ("group_keywords", 19),
        ("connector", 11), ("order", 25),
        ("P1", 5), ("P1r", 5), ("P2", 5), ("P3", 5),
        ("最高置信度", 9), ("命中结构", 14), ("原文段落", 110),
    ]
    rows = []
    for name, (_, per_row) in results.items():
        for rec, hits in per_row:
            flags = {p: "✓" if any(h.pattern == p for h in hits) else "" for p in ("P1", "P1r", "P2", "P3")}
            if hits:
                best = min(hits, key=lambda h: (STRENGTH_ORDER[h.strength], PATTERN_ORDER[h.pattern]))
                strength = best.strength
                patterns = "; ".join(sorted({h.pattern for h in hits}, key=lambda p: PATTERN_ORDER[p]))
            else:
                strength = ""
                patterns = ""
            rows.append([
                name, pick(rec, "#"), pick(rec, "record_id"),
                pick(rec, "stereotype_keywords"), pick(rec, "group_keywords"),
                pick(rec, "connector"), pick(rec, "order"),
                flags["P1"], flags["P1r"], flags["P2"], flags["P3"],
                strength, patterns, pick(rec, "原文段落"),
            ])
    write_table(ws, cols, rows, auto_height=False, wrap=False)

    # ---- Summary ----
    build_summary(summary, stats, input_path, min_strength, include_reversed)

    wb.save(output_path)
    return stats


def build_summary(ws, stats: dict, input_path: Path, min_strength: str,
                  include_reversed: bool) -> None:
    total_width = [34, 16, 10, 10, 10, 14, 10]
    for i, w in enumerate(total_width, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w

    row = 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
    c = ws.cell(row, 1, "按句法结构过滤样本 — 结果摘要")
    c.font = TITLE_FONT
    c.alignment = Alignment(vertical="center")
    ws.row_dimensions[row].height = 30
    row += 1

    def meta(label: str, value: str, bold_value: bool = False) -> None:
        nonlocal row
        label_cell = ws.cell(row, 1, label)
        label_cell.font = Font(bold=True, size=10)
        label_cell.alignment = Alignment(vertical="top", wrap_text=True)
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=7)
        cell = ws.cell(row, 2, value)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.font = Font(size=10, bold=bold_value)
        merged_width = sum(total_width[1:])
        ws.row_dimensions[row].height = min(15 * est_lines(value, merged_width) + 4, 120)
        row += 1

    def section(title: str) -> None:
        nonlocal row
        row += 1
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
        cell = ws.cell(row, 1, title)
        cell.font = LABEL_FONT
        cell.fill = SUBHEAD_FILL
        row += 1

    meta("源文件", str(input_path))
    meta("生成时间", datetime.now().strftime("%Y-%m-%d %H:%M"))

    section("规则")
    meta("P1", "[结论], because/as/since/given that/… [主体] assumes/hypothesizes/… [假设]")
    meta("P2", "[结论], if [假设]")
    meta("P3", "[假设], therefore [结论]")
    meta("原因连接词", ", ".join(sp.BECAUSE_CONNECTORS))
    meta("假设义动词", ", ".join(sorted(sp.ASSUME_VERBS)))
    meta("假设义名词", ", ".join(sorted(sp.ASSUME_NOUNS)) + "（须带 that 从句）")

    section("参数")
    meta("最低置信度", min_strength)
    meta("收录逆序 P1（Because X, Y）", "是" if include_reversed else "否")
    meta("判定层级", "句内严格匹配：连接词与假设谓词须在同一小句内，且结论在前")

    section("统计")
    header_row = row
    headers = ["类别", "样本数", "P1", "P2", "P3", "命中样本数", "命中率"]
    for i, h in enumerate(headers, start=1):
        cell = ws.cell(row, i, h)
        cell.font = Font(bold=True, size=10)
        cell.fill = SUBHEAD_FILL
        cell.border = BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center")
    row += 1

    def stat_row(values, bold=False) -> None:
        nonlocal row
        for i, v in enumerate(values, start=1):
            cell = ws.cell(row, i, v)
            cell.border = BORDER
            cell.font = Font(size=10, bold=bold)
            cell.alignment = Alignment(
                horizontal="left" if i == 1 else "center", vertical="center")
        row += 1

    for name, s in stats.items():
        p1 = s["counts"].get("P1", 0) + s["counts"].get("P1r", 0)
        rate = f"{s['matched'] / s['total']:.1%}" if s["total"] else "0"
        stat_row([name, s["total"], p1, s["counts"].get("P2", 0),
                  s["counts"].get("P3", 0), s["matched"], rate])
    total = sum(s["total"] for s in stats.values())
    matched_total = sum(s["matched"] for s in stats.values())
    stat_row([
        "合计", total,
        sum(s["counts"].get("P1", 0) + s["counts"].get("P1r", 0) for s in stats.values()),
        sum(s["counts"].get("P2", 0) for s in stats.values()),
        sum(s["counts"].get("P3", 0) for s in stats.values()),
        matched_total,
        f"{matched_total / total:.1%}" if total else "0",
    ], bold=True)

    section("说明")
    meta("计数口径", "P1/P2/P3 为命中条数（同一样本可命中多条）；「命中样本数」为去重后的样本行数。")
    meta("重复证据", "「是」表示该证据句在本表中已出现过（同一段落被不同 record_id 重复收录）。")
    meta("复核建议",
         "先看 Matches 表：置信度 strong 的多为「结论, because X assume(s) that Y」典型句；"
         "medium 多为裸从句补足语（assumes women are weak）或谓词嵌在分词结构中，建议人工确认。")


# --------------------------------------------------------------------------- #
# 在原表上追加标记（可选）
# --------------------------------------------------------------------------- #

def annotate_original(input_path: Path, output_path: Path, min_strength: str,
                      include_reversed: bool) -> None:
    wb = load_workbook(input_path)
    for name in wb.sheetnames:
        ws = wb[name]
        header = [str(ws.cell(1, c).value) for c in range(1, ws.max_column + 1)]
        if "原文段落" not in header:
            continue
        text_col = header.index("原文段落") + 1
        start = ws.max_column + 1
        for j, title in enumerate(["命中模式", "置信度", "命中连接词", "命中假设谓词"]):
            cell = ws.cell(1, start + j, title)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for r in range(2, ws.max_row + 1):
            text = ws.cell(r, text_col).value
            hits = select(sp.detect(str(text) if text else ""), min_strength, include_reversed)
            if not hits:
                continue
            best = min(hits, key=lambda h: (STRENGTH_ORDER[h.strength], PATTERN_ORDER[h.pattern]))
            ws.cell(r, start, "; ".join(sorted({h.pattern for h in hits})))
            ws.cell(r, start + 1, best.strength)
            ws.cell(r, start + 2, best.connector)
            ws.cell(r, start + 3, best.predicate)
    wb.save(output_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="按句法结构过滤样本")
    parser.add_argument("--input", default=r"C:\Users\ps\Desktop\women_poc_review(1).xlsx")
    parser.add_argument("--output", default="women_poc_review_filtered.xlsx")
    parser.add_argument("--min-strength", choices=["strong", "medium", "weak"], default="medium")
    parser.add_argument("--include-reversed", action="store_true",
                        help="同时收录「Because X, Y」语序（P1r）")
    parser.add_argument("--preserve-original", action="store_true",
                        help="另存一份在原表逐行追加命中标记的副本")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        print(f"[ERROR] input not found: {input_path}")
        return 2

    results = run(input_path, args.min_strength, args.include_reversed)
    stats = build_workbook(results, output_path, input_path,
                           args.min_strength, args.include_reversed)
    for name, s in stats.items():
        c = s["counts"]
        print(f"{name}: total={s['total']} P1={c.get('P1', 0)} P1r={c.get('P1r', 0)} "
              f"P2={c.get('P2', 0)} P3={c.get('P3', 0)} matched={s['matched']}")
    print(f"saved: {output_path}")

    if args.preserve_original:
        marked = output_path.with_name(output_path.stem + "_with_flags.xlsx")
        annotate_original(input_path, marked, args.min_strength, args.include_reversed)
        print(f"saved: {marked}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
