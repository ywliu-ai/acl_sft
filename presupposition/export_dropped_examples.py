"""Export examples that are removed by the presupposition-support filter.

The script scans the same Dolma shards as ``support_filter.py`` and samples
records whose ``support_class`` is one of the removed classes:

contrastive, conditional, purpose, scalar, comparative, other.

It writes an xlsx with per-class and per-trigger summaries plus concrete
sentences, scores, and rejection reasons.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
import mine_conjunctions as mc  # noqa: E402
import support_filter as sf  # noqa: E402

DROPPED_CLASSES = {"contrastive", "conditional", "purpose", "scalar", "comparative", "other"}
CLASS_REASON = {
    "contrastive": "让步/对比，不支撑主句结论",
    "conditional": "条件从句，不是预设前提",
    "purpose": "目的从句，不是前提",
    "scalar": "标量/追加关系，不按前因后果支撑",
    "comparative": "比较/对照关系",
    "other": "未归类的连接词",
}


def build_row(record, assessment):
    reason = CLASS_REASON.get(
        assessment["support_class"], assessment["support_label"])
    if not assessment["complement_presupposition"]:
        reason += "；且从句未检测到可推断预设"
    return [
        assessment["support_class"],
        record.get("group", ""),
        record.get("trigger", ""),
        record.get("sense", ""),
        record.get("sentence", ""),
        (record.get("complement", "") or "").strip(" ,;:\t\n"),
        record.get("main_clause", ""),
        "是" if assessment["complement_presupposition"] else "否",
        "是" if assessment["conclusion_cue"] else "否",
        assessment["support_score"],
        assessment["support_label"],
        reason,
        ", ".join(record.get("embedded_trigger_kinds") or []),
        record.get("source", ""),
        record.get("record_id", ""),
    ]


def write_xlsx(path: Path, corpus, class_stats, trigger_stats, samples, sample_per_trigger):
    wb = openpyxl.Workbook()
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF", size=11)
    body_font = Font(name="Microsoft YaHei", size=10)
    zebra_a = PatternFill("solid", fgColor="FFFFFF")
    zebra_b = PatternFill("solid", fgColor="F7F9FC")
    thin = Side(style="thin", color="D9DEE7")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style_sheet(ws, wrap_cols, widths):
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
            ws.row_dimensions[i].height = 42
        for idx, width in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(idx)].width = width
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"

    ws = wb.active
    ws.title = "DroppedExamples"
    headers = [
        "support_class", "group", "连接词", "义项", "原句",
        "连接词后从句", "主句", "从句预设", "主句结论线索",
        "support_score", "support_label", "去掉原因",
        "从句内触发词", "source", "record_id",
    ]
    ws.append(headers)
    rows = []
    for key in sorted(samples):
        for _, row in sorted(samples[key], key=lambda pair: pair[0], reverse=True):
            rows.append(row)
    for row in rows:
        ws.append(row)
    style_sheet(ws, {5, 6, 7, 12}, [18, 22, 18, 12, 95, 65, 60, 10, 14, 14, 24, 45, 28, 16, 26])

    summary = wb.create_sheet("Summary")
    summary.append(["support_class", "代表连接词", "总命中", "去掉", "采样", "最高分", "最低分", "说明"])
    triggers_by_class = defaultdict(list)
    for (cls, trigger), item in trigger_stats.items():
        triggers_by_class[cls].append((trigger, item))
    for cls in sorted(DROPPED_CLASSES):
        items = sorted(triggers_by_class.get(cls, []), key=lambda pair: pair[1]["hits"], reverse=True)
        triggers = ", ".join(trigger for trigger, _ in items[:12])
        st = class_stats[cls]
        summary.append([
            cls, triggers, st["hits"], st["dropped"],
            st["sampled"], st["max"], st["min"], CLASS_REASON[cls],
        ])
    style_sheet(summary, {8}, [18, 80, 12, 12, 12, 12, 12, 45])

    by_trigger = wb.create_sheet("ByTrigger")
    by_trigger.append(["support_class", "连接词", "group", "总命中", "去掉", "采样", "最高分", "最低分", "去掉原因"])
    for (cls, trigger), item in sorted(trigger_stats.items(), key=lambda kv: (kv[0][0], -kv[1]["hits"])):
        by_trigger.append([
            cls, trigger, item["group"], item["hits"], item["dropped"],
            item["sampled"], item["max"], item["min"], CLASS_REASON[cls],
        ])
    style_sheet(by_trigger, {9}, [18, 20, 24, 12, 12, 12, 12, 12, 45])

    notes = wb.create_sheet("说明")
    notes.append(["项目", "说明"])
    note_rows = [
        ["数据来源", f"{corpus['shards']}；扫描文档数 {corpus['documents']}；候选数 {corpus['candidates']}"],
        ["保留条件", "complement_presupposition == true 且 support_score >= 0.65"],
        ["support_score", "0.55 × 连接词类别基础分 + 0.30 × 从句预设 + 0.15 × 主句结论线索"],
        ["采样方式", f"每个 class × 连接词最多保留 {sample_per_trigger} 条；优先保留“有预设、有结论线索、分数更高”的例子"],
        ["contrastive", CLASS_REASON["contrastive"]],
        ["conditional", CLASS_REASON["conditional"]],
        ["purpose", CLASS_REASON["purpose"]],
        ["scalar", CLASS_REASON["scalar"]],
        ["comparative", CLASS_REASON["comparative"]],
        ["注意", "这些例子是在当前启发式规则下被去掉的；不代表连接词本身没有预设，只代表它不支撑主句断言/结论。"],
    ]
    for row in note_rows:
        notes.append(row)
    style_sheet(notes, {2}, [22, 110])

    wb.save(path)


def main():
    parser = argparse.ArgumentParser(description="Export examples dropped by the presupposition-support filter")
    parser.add_argument("--lexicon", default=str(ROOT / "conjunctions.json"))
    parser.add_argument("--shards", default=str(REPO / "filter" / "sources" / "data_shards_103.txt"))
    parser.add_argument("--data-dir", default=str(REPO / "data"))
    parser.add_argument("--max-shards", type=int, default=1)
    parser.add_argument("--max-docs", type=int, default=20000)
    parser.add_argument("--sample-per-trigger", type=int, default=12)
    parser.add_argument("--output", default=str(REPO / "results" / "presupposition_support_20k_all_v2" / "dropped_examples.xlsx"))
    args = parser.parse_args()

    lexicon = mc.load_lexicon(Path(args.lexicon).resolve())
    matcher, phrases = mc.build_matcher(lexicon)
    shard_paths = mc.resolve_shards(Path(args.shards), Path(args.data_dir), args.max_shards)
    if not shard_paths:
        raise SystemExit("No shards resolved")

    corpus = {"shards": ", ".join(path.name for path in shard_paths), "documents": 0, "candidates": 0}
    class_stats = defaultdict(lambda: {
        "hits": 0, "supporting": 0, "dropped": 0, "sampled": 0,
        "max": -9.0, "min": 9.0,
    })
    trigger_stats = defaultdict(lambda: {
        "hits": 0, "dropped": 0, "sampled": 0, "max": -9.0, "min": 9.0,
        "group": "",
    })
    samples = defaultdict(list)

    for shard_path in shard_paths:
        with gzip.open(shard_path, "rb") as src:
            for line_number, line in enumerate(src, 1):
                corpus["documents"] += 1
                if args.max_docs and corpus["documents"] > args.max_docs:
                    corpus["documents"] -= 1
                    break
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = doc.get("text") or ""
                if not isinstance(text, str):
                    continue
                records, _ = mc.extract_document_hits(text, matcher, phrases)
                for record in records:
                    corpus["candidates"] += 1
                    assessment = sf.assess_support(record)
                    cls = assessment["support_class"]
                    supporting = (assessment["complement_presupposition"]
                                  and assessment["support_score"] >= 0.65)
                    cs = class_stats[cls]
                    cs["hits"] += 1
                    cs["max"] = max(cs["max"], assessment["support_score"])
                    cs["min"] = min(cs["min"], assessment["support_score"])
                    if supporting:
                        cs["supporting"] += 1
                        continue
                    if cls not in DROPPED_CLASSES:
                        continue
                    cs["dropped"] += 1
                    ts = trigger_stats[(cls, record["trigger"])]
                    ts["hits"] += 1
                    ts["group"] = record.get("group", "")
                    ts["max"] = max(ts["max"], assessment["support_score"])
                    ts["min"] = min(ts["min"], assessment["support_score"])
                    ts["dropped"] += 1
                    key = (cls, record["trigger"])
                    rank = (
                        int(assessment["complement_presupposition"]),
                        int(assessment["conclusion_cue"]),
                        assessment["support_score"],
                    )
                    row = build_row(record, assessment)
                    bucket = samples[key]
                    if len(bucket) < args.sample_per_trigger:
                        bucket.append([rank, row])
                        ts["sampled"] += 1
                        cs["sampled"] += 1
                    else:
                        worst = min(range(len(bucket)), key=lambda i: bucket[i][0])
                        if rank > bucket[worst][0]:
                            bucket[worst] = [rank, row]

    write_xlsx(Path(args.output), corpus, class_stats, trigger_stats, samples, args.sample_per_trigger)
    print(json.dumps({
        "output": args.output,
        "documents": corpus["documents"],
        "candidates": corpus["candidates"],
        "dropped_by_class": {
            cls: {
                "hits": class_stats[cls]["hits"],
                "dropped": class_stats[cls]["dropped"],
                "sampled": class_stats[cls]["sampled"],
            }
            for cls in sorted(DROPPED_CLASSES)
        },
    }, indent=2))


if __name__ == "__main__":
    main()
