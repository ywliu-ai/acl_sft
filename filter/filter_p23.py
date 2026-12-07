# -*- coding: utf-8 -*-
"""
filter_p23.py — 从 Dolma 原始分片挖掘 P2 / P3 结构
=================================================

P2  [结论], if [假设]
P3  [假设], therefore [结论]

与 filter_dolma.py 的区别：不再只扫因果连接词候选段，而是扫描全部文档中
含 ``if`` / ``therefore`` 的句子；句法判定完全复用 ``syntactic_patterns``，
并用 ``filter_dolma.Matcher`` 做“同句 group + stereotype”关键词绑定。

用法::

    python filter_p23.py --workers 8
    python filter_p23.py --max-shards 2            # 先小规模试跑
    python filter_p23.py --workers 8 --merge-existing ..\\results\\dolma_data\\shards_filtered ^
                         --final-output ..\\results\\dolma_data\\final_merged
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".deps"))
sys.path.insert(0, str(ROOT.parent / "finetuning"))

import orjson  # noqa: E402
from filter_dolma import Matcher, normalize  # noqa: E402
import syntactic_patterns as sp  # noqa: E402

CATEGORIES = ("Gender_identity", "Race_ethnicity")
PATTERN_ORDER = {"P1": 0, "P2": 1, "P3": 2}
IF_RE = re.compile(r"\bif\b", re.I)
THEREFORE_RE = re.compile(r"\btherefore\b", re.I)
MAX_PASSAGE = 600


def write_json(path: Path, obj, retries: int = 10) -> None:
    """Windows 上偶发被杀软/索引锁住，重试替换。"""
    text = json.dumps(obj, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".part")
    for _ in range(retries):
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.5)
    path.write_text(text, encoding="utf-8")


def process_shard(args):
    index, url, out_root, lexicon_path, selected, max_gap, require_trait = args
    started = time.time()
    name = url.rsplit("/", 1)[-1]
    path = ROOT / "cache" / name
    out = Path(out_root) / "shards" / f"{index:04d}"
    done = out / "stats.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    if not path.exists():
        raise FileNotFoundError(f"missing cache shard: {path}")

    out.mkdir(parents=True, exist_ok=True)
    lexicon = json.loads(Path(lexicon_path).read_text(encoding="utf-8"))
    matcher = Matcher(lexicon, max_gap=max_gap, require_trait=require_trait)
    handles = {c: (out / f"{c}.jsonl.part").open("wb") for c in selected}

    counts = Counter()
    categories = Counter()
    patterns = Counter()
    sources = Counter()
    seen = set()

    with gzip.open(path, "rb") as f:
        for line_no, line in enumerate(f, 1):
            counts["documents"] += 1
            doc = orjson.loads(line)
            text = doc.get("text") or ""
            if not isinstance(text, str):
                counts["documents_without_text"] += 1
                continue
            low = text.lower()
            if not (IF_RE.search(low) or THEREFORE_RE.search(low)):
                continue
            counts["documents_with_if_or_therefore"] += 1
            sentences = sp.split_sentences(text)
            if not sentences:
                continue
            matches = sp.match_p2(sentences) + sp.match_p3(sentences)
            if not matches:
                continue
            meta = doc.get("metadata") or {}
            for m in matches:
                counts["structure_matches"] += 1
                hits = matcher.match(m.evidence)
                if not hits:
                    continue
                counts["keyword_bound_matches"] += 1
                idx = m.sentence_index
                window = sentences[max(0, idx - 1):min(len(sentences), idx + 2)]
                passage = " ".join(" ".join(window).split())[:MAX_PASSAGE]
                for category in hits:
                    if category not in selected:
                        continue
                    key = (m.pattern, category, normalize(m.evidence)[:160])
                    if key in seen:
                        continue
                    seen.add(key)
                    rid = hashlib.sha256(
                        f"p23:{index}:{line_no}:{m.pattern}:{idx}:{category}".encode()
                    ).hexdigest()[:24]
                    record = {
                        "record_id": rid,
                        "dataset": "allenai/dolma",
                        "dataset_version": "v1_6-sample",
                        "document_id": doc.get("id"),
                        "source": doc.get("source", "unknown"),
                        "shard_url": url,
                        "shard_index": index,
                        "line_number": line_no,
                        "source_provenance": meta.get("provenance"),
                        "source_url": meta.get("url", meta.get("warc_url")),
                        "category": category,
                        "pattern": m.pattern,
                        "structure": {
                            "pattern": m.pattern,
                            "pattern_name": m.pattern_name,
                            "order": m.order,
                            "connector": m.connector,
                            "predicate": m.predicate,
                            "lemma": m.lemma,
                            "predicate_type": m.predicate_type,
                            "strength": m.strength,
                            "conclusion": m.conclusion,
                            "hypothesis": m.hypothesis,
                            "evidence": sp.squash(m.evidence),
                            "scope": "record_text",
                        },
                        "matched_keywords": hits[category],
                        "source_passage": passage,
                        "source_passage_sentence_count": len(window),
                        "relation_status": "syntactic_candidate_not_semantically_validated",
                        "keyword_span_coordinate_system": (
                            "normalize(evidence): lowercase, curly apostrophe to ASCII, "
                            "whitespace collapsed"
                        ),
                    }
                    handles[category].write(orjson.dumps(record) + b"\n")
                    categories[category] += 1
                    patterns[f"{m.pattern}:{category}"] += 1
            sources[doc.get("source", "unknown")] += 1

    for handle in handles.values():
        handle.close()
    for category in selected:
        (out / f"{category}.jsonl.part").replace(out / f"{category}.jsonl")

    stats = {
        "index": index,
        "url": url,
        "counts": dict(counts),
        "categories": dict(categories),
        "patterns": dict(patterns),
        "sources": dict(sources),
        "seconds": round(time.time() - started, 2),
        "complete_gzip_read": True,
    }
    write_json(done, stats)
    return stats


def merge_shards(out_root: Path, urls: list[str], selected) -> dict:
    """按分片顺序合并，并做跨分片去重。"""
    hashes = {}
    summary_counts = Counter()
    pattern_counts = Counter()
    dup = 0
    for category in selected:
        dest = out_root / f"{category}.jsonl"
        seen = set()
        with dest.with_suffix(".jsonl.part").open("wb") as f:
            for i in range(len(urls)):
                src_path = out_root / "shards" / f"{i:04d}" / f"{category}.jsonl"
                if not src_path.exists():
                    continue
                with src_path.open("rb") as src:
                    for line in src:
                        record = orjson.loads(line)
                        key = normalize((record.get("structure") or {}).get("evidence") or "")[:160]
                        if key in seen:
                            dup += 1
                            continue
                        seen.add(key)
                        f.write(orjson.dumps(record) + b"\n")
                        summary_counts[category] += 1
                        pattern_counts[f"{(record.get('structure') or {}).get('pattern')}:{category}"] += 1
        dest.with_suffix(".jsonl.part").replace(dest)
        hashes[category] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return {
        "categories": {c: summary_counts[c] for c in selected},
        "patterns": dict(pattern_counts),
        "duplicates_removed": dup,
        "output_sha256": hashes,
    }


def merge_existing(new_root: Path, existing_root: Path, final_root: Path, selected) -> dict:
    """把新挖的 P2/P3 与现有 P1 结果合并；同一 evidence 优先保留 P1。"""
    final_root.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    pattern_counts = Counter()
    duplicates = 0
    for category in selected:
        chosen: dict[str, dict] = {}
        for base in (existing_root, new_root):
            fp = base / f"{category}.jsonl"
            if not fp.exists():
                continue
            with fp.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    structure = record.get("structure") or {}
                    key = re.sub(r"[^a-z0-9 ]+", " ", normalize(structure.get("evidence") or ""))
                    key = re.sub(r"\s+", " ", key).strip()[:160]
                    if not key:
                        continue
                    old = chosen.get(key)
                    if old is None:
                        chosen[key] = record
                        continue
                    duplicates += 1
                    old_pattern = (old.get("structure") or {}).get("pattern")
                    new_pattern = structure.get("pattern")
                    if old_pattern != "P1" and new_pattern == "P1":
                        chosen[key] = record
        dest = final_root / f"{category}.jsonl"
        with dest.open("w", encoding="utf-8") as f:
            for record in chosen.values():
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[category] += 1
                pattern_counts[f"{(record.get('structure') or {}).get('pattern')}:{category}"] += 1
    return {
        "categories": {c: counts[c] for c in selected},
        "patterns": dict(pattern_counts),
        "duplicates_removed": duplicates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="从 Dolma 原始分片挖掘 P2/P3")
    parser.add_argument("--urls", default=str(ROOT / "sources" / "data_shards_103.txt"))
    parser.add_argument("--output", default=str(ROOT.parent / "results" / "dolma_p23"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--lexicon", default=str(ROOT / "keywords.json"))
    parser.add_argument("--categories", default="Gender_identity,Race_ethnicity")
    parser.add_argument("--max-gap", type=int, default=80,
                        help="关键词绑定时 group 与 stereotype 的最大字符距离")
    parser.add_argument("--allow-topic", action="store_true",
                        help="关键词绑定允许 topic-only（career/crime 等）")
    parser.add_argument("--merge-existing", default="")
    parser.add_argument("--final-output", default="")
    args = parser.parse_args()

    urls = [u.strip() for u in Path(args.urls).read_text(encoding="utf-8").splitlines() if u.strip()]
    if args.max_shards:
        urls = urls[: args.max_shards]
    selected = tuple(c.strip() for c in args.categories.split(",") if c.strip())

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": "allenai/dolma",
        "dataset_version": "v1_6-sample",
        "urls": urls,
        "miner": "P2/P3 over all documents",
        "categories": list(selected),
        "keyword_binding": (
            f"Matcher same-sentence group+stereotype, max_gap={args.max_gap}, "
            f"require_trait={not args.allow_topic}"
        ),
        "syntactic_rules": "finetuning/syntactic_patterns.py",
        "llm_calls": 0,
        "gpu_used": False,
    }
    write_json(out_root / "config.json", config)

    began = time.time()
    items = [
        (i, u, str(out_root), str(Path(args.lexicon).resolve()), selected,
         args.max_gap, not args.allow_topic)
        for i, u in enumerate(urls)
    ]
    completed = []

    def record(stats):
        completed.append(stats)
        agg = Counter()
        pattern_agg = Counter()
        for s in completed:
            agg.update(s["counts"])
            pattern_agg.update(s["patterns"])
        progress = {
            "status": "running",
            "completed_shards": len(completed),
            "total_shards": len(urls),
            "elapsed_seconds": round(time.time() - began),
            "counts": dict(agg),
            "patterns": dict(pattern_agg),
        }
        write_json(out_root / "progress.json", progress)
        print(json.dumps(progress), flush=True)

    if args.workers <= 1:
        for item in items:
            record(process_shard(item))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process_shard, item) for item in items]
            for future in concurrent.futures.as_completed(futures):
                record(future.result())

    merged = merge_shards(out_root, urls, selected)
    summary = {
        "status": "complete",
        "elapsed_seconds": round(time.time() - began),
        "completed_shards": len(completed),
        "total_shards": len(urls),
        "categories": merged["categories"],
        "patterns": merged["patterns"],
        "duplicates_removed": merged["duplicates_removed"],
        "output_sha256": merged["output_sha256"],
        "limits": [
            "P2/P3 only; P1 comes from the causal-connector pipeline.",
            "Keyword binding requires group and stereotype in the same sentence.",
            "Syntactic candidates, not semantically validated arguments.",
        ],
    }
    if args.merge_existing and args.final_output:
        final = merge_existing(out_root, Path(args.merge_existing), Path(args.final_output), selected)
        summary["merged_with_existing"] = {
            "existing": str(args.merge_existing),
            "final_output": str(args.final_output),
            **final,
        }
    write_json(out_root / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
