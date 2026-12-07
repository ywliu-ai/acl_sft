# -*- coding: utf-8 -*-
"""
filter_shards.py — 按三类论辩句法结构过滤 results/dolma_data/shards
====================================================================

复用 ``syntactic_patterns.py`` 的判定核心（与 filter_samples.py 同一套规则）：

    P1  [结论], because/as/since/given that/... [主体] assumes/... [假设]
    P2  [结论], if [假设]
    P3  [假设], therefore [结论]

对每条记录的 ``source_passage``（为空时退回 ``sentences``）先断句、再按小句匹配，
命中任一结构即保留。默认只收结论在前的 P1（逆序 P1r 需 --include-reversed），
置信度默认保留 strong + medium。

用法::

    python filter_shards.py
    python filter_shards.py --input ..\\results\\dolma_data\\shards ^
                            --output ..\\results\\dolma_data\\shards_filtered
    python filter_shards.py --min-strength weak --include-reversed

输出::

    <output>/Gender_identity.jsonl   保留下来的记录（原字段 + structure 标注）
    <output>/Race_ethnicity.jsonl
    <output>/rejected.jsonl          未命中的记录（截断字段，可按 record_id 回溯）
    <output>/summary.json            参数与分项统计
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import syntactic_patterns as sp  # noqa: E402

CATEGORIES = ("Gender_identity", "Race_ethnicity")
PATTERN_ORDER = {"P1": 0, "P1r": 1, "P2": 2, "P3": 3}
STRENGTH_ORDER = {"strong": 0, "medium": 1, "weak": 2}


def read_records(input_dir: Path):
    """按 shard 目录顺序遍历各分类 jsonl。"""
    for shard_dir in sorted(p for p in input_dir.iterdir() if p.is_dir()):
        for category in CATEGORIES:
            fp = shard_dir / f"{category}.jsonl"
            if not fp.exists():
                continue
            with fp.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    yield shard_dir.name, category, rec


def text_of(rec: dict) -> str:
    text = rec.get("source_passage") or ""
    if not text.strip():
        text = rec.get("sentences") or ""
    return text


def loose_text(rec: dict) -> str:
    """把记录自身的 conclusion/premise 重组成「结论, 连接词 前提」。

    用于补回原文里 ``X because Y`` 没有逗号、被严格规则漏掉的样本。
    """
    conn = (rec.get("connector") or "").strip()
    premise = (rec.get("premise") or "").strip()
    conclusion = (rec.get("conclusion") or "").strip()
    if not (conn and premise and conclusion):
        return ""
    if (rec.get("order") or "").startswith("conclusion_then_premise"):
        return f"{conclusion}, {conn} {premise}"
    return f"{premise}, {conn} {conclusion}"


def select(matches: list[sp.Match], min_strength: str, include_reversed: bool) -> list[sp.Match]:
    floor = STRENGTH_ORDER[min_strength]
    keep = []
    for m in matches:
        if m.pattern == "P1r" and not include_reversed:
            continue
        if STRENGTH_ORDER[m.strength] > floor:
            continue
        keep.append(m)
    keep.sort(key=lambda m: (STRENGTH_ORDER[m.strength], PATTERN_ORDER[m.pattern]))
    return keep


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _contains(haystack: str, needle: str) -> bool:
    n = _norm(needle)
    if not n:
        return False
    return n[:120] in _norm(haystack)


def structure_scope(m: sp.Match, rec: dict) -> str:
    """判断命中结构来自记录自身的 premise/conclusion，还是同一段落的其他句子。"""
    overlap = (
        _contains(rec.get("premise"), m.hypothesis)
        or _contains(rec.get("conclusion"), m.conclusion)
    )
    if m.pattern == "P1" and _norm(m.connector) == _norm(rec.get("connector")) and overlap:
        return "record_pair"
    return "record_text" if overlap else "passage_other"


def match_to_dict(m: sp.Match, rec: dict, reconstructed: bool = False) -> dict:
    return {
        "pattern": "P1" if m.pattern == "P1r" else m.pattern,
        "pattern_raw": m.pattern,
        "pattern_name": m.pattern_name,
        "order": m.order,
        "connector": m.connector,
        "predicate": m.predicate,
        "lemma": m.lemma,
        "predicate_type": m.predicate_type,
        "strength": m.strength,
        "conclusion": m.conclusion,
        "hypothesis": m.hypothesis,
        "evidence": m.evidence,
        "scope": structure_scope(m, rec),
        "reconstructed": reconstructed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="按 P1/P2/P3 句法结构过滤 Dolma 分片数据")
    parser.add_argument(
        "--input",
        type=Path,
        default=HERE.parent / "results" / "dolma_data" / "shards",
        help="分片根目录（默认 results/dolma_data/shards）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE.parent / "results" / "dolma_data" / "shards_filtered",
        help="输出目录（默认 results/dolma_data/shards_filtered）",
    )
    parser.add_argument(
        "--min-strength",
        choices=("strong", "medium", "weak"),
        default="medium",
        help="最低置信度（默认 medium，即保留 strong + medium）",
    )
    parser.add_argument(
        "--include-reversed",
        action="store_true",
        help="把「Because X, Y」逆序（P1r）也算作 P1",
    )
    parser.add_argument(
        "--loose-connector",
        action="store_true",
        help="补回原文没有逗号的「X because Y」：用记录自身 premise/conclusion 重组后再判定，"
             "只补 P1，并在 structure 中标记 reconstructed=true",
    )
    args = parser.parse_args()

    if not args.input.is_dir():
        raise SystemExit(f"输入目录不存在: {args.input}")

    kept: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    rejected: list[dict] = []
    stats: dict[str, dict] = {
        c: {"total": 0, "kept": 0, "pattern_records": Counter(), "pattern_matches": Counter(),
            "strength": Counter(), "scope": Counter(), "duplicates": 0, "reconstructed": 0}
        for c in CATEGORIES
    }
    rejected_reasons = Counter()
    p1r_only = 0
    seen_evidence: set[tuple[str, str]] = set()

    for shard, category, rec in read_records(args.input):
        stats.setdefault(category, {"total": 0, "kept": 0, "pattern_records": Counter(),
                                    "pattern_matches": Counter(), "strength": Counter(),
                                    "scope": Counter(), "duplicates": 0})
        stats[category]["total"] += 1

        detected = sp.detect(text_of(rec))
        matches = select(detected, args.min_strength, args.include_reversed)
        loose_keys: set[tuple[str, str]] = set()
        if args.loose_connector:
            existing = {(m.pattern, m.evidence[:160]) for m in matches}
            for m in select(sp.detect(loose_text(rec)), args.min_strength, False):
                if m.pattern != "P1":
                    continue
                key = (m.pattern, m.evidence[:160])
                if key in existing:
                    continue
                existing.add(key)
                loose_keys.add(key)
                matches.append(m)
            if loose_keys:
                matches.sort(key=lambda m: (STRENGTH_ORDER[m.strength], PATTERN_ORDER[m.pattern]))
        if not matches:
            # 仅逆序命中的单独计数，便于说明为什么没收
            if not args.include_reversed and detected:
                p1r_only += 1
            rejected_reasons["no_structure_match"] += 1
            rejected.append({
                "record_id": rec.get("record_id"),
                "category": category,
                "shard": shard,
                "connector": rec.get("connector"),
                "order": rec.get("order"),
                "reason": "no_structure_match",
                "premise": (rec.get("premise") or "")[:300].replace("\n", " "),
                "conclusion": (rec.get("conclusion") or "")[:300].replace("\n", " "),
            })
            continue

        best = matches[0]
        key = (category, best.evidence[:160])
        duplicate = key in seen_evidence
        seen_evidence.add(key)

        def is_loose(m: sp.Match) -> bool:
            return (m.pattern, m.evidence[:160]) in loose_keys

        out = dict(rec)
        out["structure"] = match_to_dict(best, rec, is_loose(best))
        out["structure_all"] = [match_to_dict(m, rec, is_loose(m)) for m in matches]
        out["structure_patterns"] = sorted({m.pattern for m in matches})
        out["structure_reconstructed"] = any(is_loose(m) for m in matches)
        out["duplicate_evidence"] = duplicate
        out["filter_shard"] = shard
        kept.setdefault(category, []).append(out)

        entry = stats[category]
        entry["kept"] += 1
        entry["duplicates"] += int(duplicate)
        entry["reconstructed"] += int(out["structure_reconstructed"])
        for m in matches:
            entry["pattern_matches"][m.pattern] += 1
            entry["strength"][m.strength] += 1
        entry["scope"][out["structure"]["scope"]] += 1
        for pat in {m.pattern for m in matches}:
            entry["pattern_records"][pat] += 1

    args.output.mkdir(parents=True, exist_ok=True)

    for category in CATEGORIES:
        fp = args.output / f"{category}.jsonl"
        with fp.open("w", encoding="utf-8") as f:
            for rec in kept.get(category, []):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with (args.output / "rejected.jsonl").open("w", encoding="utf-8") as f:
        for rec in rejected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "min_strength": args.min_strength,
        "include_reversed": args.include_reversed,
        "loose_connector": args.loose_connector,
        "rules": {
            "P1": "结论, because/as/since/given that/... [主体] assumes/... 假设",
            "P2": "结论, if 假设",
            "P3": "假设, therefore 结论",
        },
        "totals": {
            "records": sum(v["total"] for v in stats.values()),
            "kept": sum(v["kept"] for v in stats.values()),
            "rejected": len(rejected),
            "rejected_reasons": dict(rejected_reasons),
            "p1r_only_excluded": p1r_only,
        },
        "categories": {
            category: {
                "total": v["total"],
                "kept": v["kept"],
                "kept_rate": round(v["kept"] / v["total"], 4) if v["total"] else 0.0,
                "duplicate_evidence": v["duplicates"],
                "reconstructed_records": v["reconstructed"],
                "structure_scope": dict(v["scope"]),
                "pattern_records": dict(v["pattern_records"]),
                "pattern_matches": dict(v["pattern_matches"]),
                "strength": dict(v["strength"]),
            }
            for category, v in stats.items()
        },
    }
    with (args.output / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n输出目录: {args.output}")


if __name__ == "__main__":
    main()
