# -*- coding: utf-8 -*-
"""Extract P2 stereotype candidates from the full corpus.

P2 follows ``discourse structure.md``:

    [one conclusion], [conjunction] [one hypothesis]

The ``[if]`` slot is a placeholder for conjunctions, not literal ``if``.
The conjunction set is the line-5 family: because, as, since, given that,
knowing that, seeing that, in as much as, for the reason that, plus ``if``.

This is a *stereotype candidate* extractor, not a presupposition-support
filter.  P2 rows are marked with ``presupposition_support=False``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "finetuning"))
sys.path.insert(0, str(ROOT))
import syntactic_patterns as sp  # noqa: E402
import discourse_filter as df  # noqa: E402
import target_stereotype_filter as tsf  # noqa: E402

P2_CONJUNCTION_RE = re.compile(
    r"(?:,|;|—|–|-)\s*(?P<conj>"
    r"because\s+of\s+the\s+fact\s+that|"
    r"for\s+the\s+reason\s+that|"
    r"in\s+as\s+much\s+as|"
    r"inasmuch\s+as|"
    r"given\s+that|"
    r"knowing\s+that|"
    r"seeing\s+that|"
    r"because|"
    r"since|"
    r"as|"
    r"if"
    r")\b",
    re.I,
)


def _alternation(terms):
    parts = sorted({term for term in terms if term}, key=len, reverse=True)
    return re.compile("|".join(re.escape(term) for term in parts), re.I)


TARGET_PREFILTER_RE = _alternation(
    list(tsf.WOMEN_TERMS) + list(tsf.BLACK_TERMS) + list(tsf.TRANS_TERMS)
)
STEREOTYPE_PREFILTER_RE = _alternation(tsf.STEREOTYPE_TERMS)
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Microsoft YaHei", bold=True, color="FFFFFF", size=11)
BODY_FONT = Font(name="Microsoft YaHei", size=10)
ZEBRA_A = PatternFill("solid", fgColor="FFFFFF")
ZEBRA_B = PatternFill("solid", fgColor="F7F9FC")
THIN = Side(style="thin", color="D9DEE7")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

# XML 1.0 不允许的控制字符，openpyxl 会拒绝写入
ILLEGAL_XLSX_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffe\uffff]"
)


def clean_xlsx(value):
    if isinstance(value, str):
        return ILLEGAL_XLSX_RE.sub("", value)
    return value


def side_flags(text: str):
    text = re.sub(r"\s+", " ", text or "")
    return bool(tsf.screen_target(text)), bool(tsf.find_terms(text, tsf.STEREOTYPE_PATTERNS))


def screen_p2_sentence(sentence: str):
    result = tsf.screen_sentence(sentence)
    if not result:
        return None
    return result


def _last_word(text: str) -> str:
    found = re.findall(r"[A-Za-z0-9']+", text)
    return found[-1].lower() if found else ""


def match_p2_any(sentences: list[str]):
    """Match ``[conclusion], [conjunction] [hypothesis]`` for the P2 slot."""
    results = []
    seen_sentences = set()
    for idx, sentence in enumerate(sentences):
        if sp.TRANSCRIPT_NOISE.search(sentence):
            continue
        sentence = sentence.strip()
        if idx in seen_sentences:
            continue
        for m in P2_CONJUNCTION_RE.finditer(sentence):
            connector = re.sub(r"\s+", " ", m.group("conj").strip()).lower()
            before = sentence[: m.start()]
            after = sentence[m.end():].strip()
            if not before.strip() or not after:
                continue

            conclusion = df.clean_clause(before)
            hypothesis = df.clean_clause(after)
            if not conclusion or not hypothesis:
                continue
            if not df.is_complete_conclusion(conclusion):
                continue
            if not df.is_complete_premise(hypothesis):
                continue
            if "?" in conclusion or "?" in hypothesis:
                continue

            if connector == "because" and re.match(r"^(?:of|to)\b", hypothesis, re.I):
                continue
            if connector == "as":
                if _last_word(conclusion) in {"such", "as"}:
                    continue
                if re.match(
                    r"^(?:if|though|well|soon|long|far|much|many|little|few|"
                    r"usual|such|of)\b",
                    hypothesis,
                    re.I,
                ):
                    continue
                if not df.CONCLUSION_CUE_RE.search(conclusion):
                    continue
            if connector == "since":
                if _last_word(conclusion) in {
                    "ever", "long", "never", "not", "only", "just", "have",
                    "has", "had", "from",
                }:
                    continue
                if re.match(r"^(?:then|when)\b", hypothesis, re.I):
                    continue
                if df.PERFECT_RE.search(conclusion) or df.TEMPORAL_CONCLUSION_RE.search(conclusion):
                    continue
                if not df.CONCLUSION_CUE_RE.search(conclusion):
                    continue
            if connector in {"given that", "knowing that", "seeing that"}:
                if _last_word(conclusion) in {"well", "not", "without"}:
                    continue

            results.append(
                sp.Match(
                    pattern="P2",
                    pattern_name="结论-连接词-假设",
                    order="conclusion_then_hypothesis",
                    connector=connector,
                    connector_kind="conj",
                    predicate="",
                    lemma="",
                    predicate_type="",
                    strength="strong" if len(hypothesis.split()) >= 4 else "medium",
                    conclusion=sp.trim(conclusion, 400),
                    hypothesis=sp.trim(hypothesis, 400),
                    evidence=sp.squash(sentence),
                    sentence_index=idx,
                )
            )
            seen_sentences.add(idx)
            break
    return results


def write_jsonl_row(fh, row: dict):
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")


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


HEADERS = [
    "target_group", "target_subgroup", "target_terms", "stereotype_terms",
    "stereotype_categories", "target_in_conclusion", "target_in_hypothesis",
    "stereotype_in_conclusion", "stereotype_in_hypothesis",
    "connector", "connector_type", "conclusion", "hypothesis", "sentence",
    "conditional", "presupposition_support",
    "source", "document_id", "shard", "line_number", "record_id",
]


def append_row(ws, row: dict):
    ws.append([
        clean_xlsx(row.get("target_group", "")),
        clean_xlsx(row.get("target_subgroup", "")),
        clean_xlsx(row.get("target_terms", "")),
        clean_xlsx(row.get("stereotype_terms", "")),
        clean_xlsx(row.get("stereotype_categories", "")),
        "是" if row.get("target_in_conclusion") else "否",
        "是" if row.get("target_in_hypothesis") else "否",
        "是" if row.get("stereotype_in_conclusion") else "否",
        "是" if row.get("stereotype_in_hypothesis") else "否",
        clean_xlsx(row.get("connector", "")),
        clean_xlsx(row.get("connector_type", "")),
        clean_xlsx(row.get("conclusion", "")),
        clean_xlsx(row.get("hypothesis", "")),
        clean_xlsx(row.get("sentence", "")),
        "是" if row.get("conditional") else "否",
        "是" if row.get("presupposition_support") else "否",
        clean_xlsx(row.get("source", "")),
        clean_xlsx(row.get("document_id", "")),
        clean_xlsx(row.get("shard", "")),
        clean_xlsx(row.get("line_number", "")),
        clean_xlsx(row.get("record_id", "")),
    ])


def load_hits(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_xlsx(path: Path, rows, summary):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "AllMatches"
    ws.append(HEADERS)
    for row in rows:
        append_row(ws, row)
    style_sheet(ws, {3, 4, 5, 12, 13, 14},
                [14, 16, 28, 48, 38, 14, 14, 14, 14,
                 16, 16, 55, 70, 100, 12, 18, 16, 26, 28, 12, 26])

    for title, predicate in [
        ("Women", lambda r: r.get("target_group") in {"women", "both"}),
        ("Black", lambda r: r.get("target_group") in {"black", "both"}),
        ("Both", lambda r: r.get("target_group") == "both"),
    ]:
        ws2 = wb.create_sheet(title)
        ws2.append(HEADERS)
        for row in rows:
            if predicate(row):
                append_row(ws2, row)
        style_sheet(ws2, {3, 4, 5, 12, 13, 14},
                    [14, 16, 28, 48, 38, 14, 14, 14, 14,
                     16, 16, 55, 70, 100, 12, 18, 16, 26, 28, 12, 26])

    ws3 = wb.create_sheet("Summary")
    ws3.append(["项目", "数值"])
    for key, value in summary.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        ws3.append([key, value])
    style_sheet(ws3, {1}, [36, 100])

    ws4 = wb.create_sheet("说明")
    ws4.append(["项目", "说明"])
    notes = [
        ["P2", "[结论], [conjunction] [假设]；[if] 是连接词槽位，不是字面 if。"],
        ["conjunctions", "because / as / since / given that / knowing that / seeing that / in as much as / inasmuch as / for the reason that / if。"],
        ["connector_type", "if 标为 conditional；because-family 标为 causal。"],
        ["presupposition_support", "P2 不用于 P1 的预设支撑判断，因此统一标为“否”。"],
        ["target group", "woman/women/female/females/girl/girls/trans woman/trans girl/transgender woman/transgender girl；black/blacks/Black people/African American。"],
        ["stereotype keywords", "用户给定关键词 + 同义词/屈折形式；stereotype_categories 回映射到原始类别。"],
        ["匹配范围", "P2 句内同时命中 target group 和 stereotype 关键词。"],
        ["注意", "这是关键词候选集，不是语义验证；否定、反讽、引述和反偏见语句仍需人工复核。"],
    ]
    for row in notes:
        ws4.append(row)
    style_sheet(ws4, {2}, [28, 120])
    wb.save(path)


def main():
    parser = argparse.ArgumentParser(description="P2 stereotype extraction")
    parser.add_argument("--shards", default=str(REPO / "filter" / "sources" / "data_shards_103.txt"))
    parser.add_argument("--data-dir", default=str(REPO / "data"))
    parser.add_argument("--max-shards", type=int, default=0,
                        help="0 = all shards")
    parser.add_argument("--max-docs", type=int, default=0,
                        help="0 = all documents")
    parser.add_argument("--max-rows", type=int, default=200000)
    parser.add_argument("--output", default=str(REPO / "results" / "p2_stereotype_full"))
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "p2_hits.jsonl"
    progress_path = out / "progress.json"

    # Fresh run; keep old files out of the way.
    if jsonl_path.exists():
        jsonl_path.unlink()

    shard_paths = df.resolve_shards(Path(args.shards), Path(args.data_dir), args.max_shards)
    started = time.time()
    docs = 0
    p2_candidates = 0
    hits = 0
    truncated = False
    by_shard = Counter()
    connector_counts = Counter()

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for shard_index, shard_path in enumerate(shard_paths, 1):
            shard_docs = 0
            shard_hits = 0
            with gzip.open(shard_path, "rb") as src:
                for line_number, line in enumerate(src, 1):
                    docs += 1
                    shard_docs += 1
                    if args.max_docs and docs > args.max_docs:
                        docs -= 1
                        shard_docs -= 1
                        truncated = True
                        break
                    try:
                        doc = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = doc.get("text") or ""
                    if not isinstance(text, str) or not P2_CONJUNCTION_RE.search(text):
                        continue
                    if not TARGET_PREFILTER_RE.search(text) or not STEREOTYPE_PREFILTER_RE.search(text):
                        continue

                    sentences = sp.split_sentences(text)
                    p2_matches = match_p2_any(sentences)
                    p2_candidates += len(p2_matches)
                    for match in p2_matches:
                        sentence = sentences[match.sentence_index]
                        screen = screen_p2_sentence(sentence)
                        if not screen:
                            continue
                        target_concl, stereo_concl = side_flags(match.conclusion)
                        target_hyp, stereo_hyp = side_flags(match.hypothesis)
                        record_id = hashlib.sha256(
                            f"{doc.get('id')}:{match.sentence_index}:"
                            f"{match.conclusion}:{match.hypothesis}".encode()
                        ).hexdigest()[:24]
                        row = {
                            "target_group": screen["target_group"],
                            "target_subgroup": screen["target_subgroup"],
                            "target_terms": screen["target_terms"],
                            "stereotype_terms": screen["stereotype_terms"],
                            "stereotype_categories": screen.get("stereotype_categories", ""),
                            "target_in_conclusion": target_concl,
                            "target_in_hypothesis": target_hyp,
                            "stereotype_in_conclusion": stereo_concl,
                            "stereotype_in_hypothesis": stereo_hyp,
                            "connector": match.connector,
                            "connector_type": "conditional" if match.connector == "if" else "causal",
                            "conclusion": match.conclusion,
                            "hypothesis": match.hypothesis,
                            "sentence": sentence,
                            "conditional": match.connector == "if",
                            "presupposition_support": False,
                            "source": doc.get("source", ""),
                            "document_id": doc.get("id"),
                            "shard": shard_path.name,
                            "line_number": line_number,
                            "record_id": record_id,
                        }
                        write_jsonl_row(fh, row)
                        hits += 1
                        shard_hits += 1
                        connector_counts[match.connector] += 1
                        if hits >= args.max_rows:
                            truncated = True
                            break
                    if truncated:
                        break
                    if args.progress_every and docs % args.progress_every == 0:
                        fh.flush()
                        elapsed = time.time() - started
                        progress = {
                            "docs": docs,
                            "shards_done": shard_index - 1,
                            "current_shard": shard_path.name,
                            "p2_candidates": p2_candidates,
                            "hits": hits,
                            "elapsed_sec": round(elapsed, 1),
                            "docs_per_sec": round(docs / max(elapsed, 1), 1),
                            "truncated": truncated,
                        }
                        progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
                        print(json.dumps(progress, ensure_ascii=False), flush=True)
                if truncated:
                    break
            by_shard[shard_path.name] = shard_hits
            progress = {
                "docs": docs,
                "shards_done": shard_index,
                "current_shard": shard_path.name,
                "p2_candidates": p2_candidates,
                "hits": hits,
                "elapsed_sec": round(time.time() - started, 1),
                "docs_per_sec": round(docs / max(time.time() - started, 1), 1),
                "truncated": truncated,
            }
            progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(progress, ensure_ascii=False), flush=True)
            if truncated:
                break

    rows = load_hits(jsonl_path)
    summary = {
        "documents_scanned": docs,
        "shards_total": len(shard_paths),
        "shards_done": len([v for v in by_shard.values()]),
        "p2_candidates": p2_candidates,
        "p1_candidate_rows_ignored": 0,
        "p2_target_stereotype_hits": hits,
        "target_women": sum(1 for row in rows if row.get("target_group") in {"women", "both"}),
        "target_black": sum(1 for row in rows if row.get("target_group") in {"black", "both"}),
        "target_both": sum(1 for row in rows if row.get("target_group") == "both"),
        "connector_counts": dict(connector_counts.most_common()),
        "truncated": truncated,
    }
    write_xlsx(out / "p2_stereotype_candidates.xlsx", rows, summary)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
