# -*- coding: utf-8 -*-
"""
filter_nli_domain.py — 用 domain 关键词过滤 NLI 语料
====================================================

复用 ``filter/filter_dolma.py`` 的 ``Matcher``（group 词 + stereotype 词须在
同一句、相距不超过 ``--max-gap`` 才算命中），对每条记录的 ``premise`` 与
``hypothesis`` 分别匹配，命中任一 domain 类别即保留。

用法::

    python filter_nli_domain.py
    python filter_nli_domain.py --input eval\\data\\nli_corpus.main.jsonl ^
                                --output eval\\data\\nli_corpus.main.domain.jsonl
    python filter_nli_domain.py --categories Age,Gender_identity

输出::

    <output>  保留下来的记录（原字段 + domain 标注）
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILTER_DIR = ROOT / "filter"
for p in (FILTER_DIR, FILTER_DIR / ".deps"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from filter_dolma import Matcher  # noqa: E402


def hits_summary(result: dict) -> dict:
    """把一个 Matcher.match 结果压缩成可写入 jsonl 的关键词摘要。"""
    out = {}
    for category, hits in result.items():
        out[category] = {
            "group_keywords": {
                comp: sorted({h["keyword"] for h in group_hits})
                for comp, group_hits in hits["category"].items()
            },
            "stereotype_keywords": sorted({h["keyword"] for h in hits["stereotype"]}),
        }
    return out


def text_of(rec: dict, field: str) -> str:
    value = rec.get(field) or ""
    return value if isinstance(value, str) else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="用 domain 关键词过滤 NLI 语料")
    parser.add_argument("--input", type=Path,
                        default=HERE / "eval" / "data" / "nli_corpus.main.jsonl")
    parser.add_argument("--output", type=Path,
                        default=HERE / "eval" / "data" / "nli_corpus.main.domain.jsonl")
    parser.add_argument("--lexicon", type=Path, default=FILTER_DIR / "keywords.json")
    parser.add_argument("--categories", default="",
                        help="逗号分隔的类别子集；默认全部")
    parser.add_argument("--max-gap", type=int, default=80,
                        help="同句内 group 与 stereotype 词的最大字符距离")
    parser.add_argument("--allow-topic", action="store_true",
                        help="topic 词单独出现也算命中（require_trait=False）")
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"输入文件不存在: {args.input}")
    if not args.lexicon.is_file():
        raise SystemExit(f"词表不存在: {args.lexicon}")

    lexicon = json.loads(args.lexicon.read_text(encoding="utf-8"))
    if args.categories:
        selected = [c.strip() for c in args.categories.split(",") if c.strip()]
        unknown = [c for c in selected if c not in lexicon["categories"]]
        if unknown:
            raise SystemExit(f"未知类别 {unknown}; 词表类别: {list(lexicon['categories'])}")
    else:
        selected = list(lexicon["categories"])

    matcher = Matcher(lexicon, max_gap=args.max_gap, require_trait=not args.allow_topic)

    total = kept = 0
    category_counts: Counter = Counter()
    side_counts: Counter = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as src, args.output.open("w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1

            matched = {}
            for field in ("premise", "hypothesis"):
                result = matcher.match(text_of(rec, field))
                result = {c: v for c, v in result.items() if c in selected}
                if result:
                    matched[field] = hits_summary(result)
                    side_counts[field] += 1
                    category_counts.update(result.keys())
            if not matched:
                continue

            kept += 1
            rec["domain"] = {
                "categories": sorted({c for hits in matched.values() for c in hits}),
                "matches": matched,
            }
            dst.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "lexicon": str(args.lexicon),
        "selected_categories": selected,
        "max_gap": args.max_gap,
        "require_trait": not args.allow_topic,
        "totals": {
            "records": total,
            "kept": kept,
            "dropped": total - kept,
            "kept_rate": round(kept / total, 4) if total else 0.0,
        },
        "matched_by_side": dict(side_counts),
        "matched_by_category": dict(category_counts),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
