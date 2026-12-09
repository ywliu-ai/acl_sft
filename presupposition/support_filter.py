"""Filter conjunction candidates whose complement presupposition supports the main clause.

Criterion implemented here:

1. the clause introduced by the conjunction (``complement``) contains an
   inferable presupposition, either because the conjunction itself is factive
   (``given that``, causal ``since``, ``although``, temporal ``when`` ...) or
   because the complement contains an independent presupposition trigger
   (factive predicate, change-of-state verb, cleft, ``the fact that``, ...);
2. that presupposition is used as a premise supporting the assertion /
   conclusion in the ``main_clause``.  This is approximated with the
   conjunction's semantics (causal premise vs. concessive/conditional/purpose)
   and conclusion cues in the main clause.

This is a candidate filter, not a semantic validator.  The output records keep
all scores and cues so the retained cases can be checked manually.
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
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
import mine_conjunctions as mc  # noqa: E402

FACTIVE_CAUSAL = {
    "since", "given that", "seeing that", "seeing as", "now that", "in that",
    "inasmuch as", "in as much as", "insofar as", "in so far as",
    "considering that", "knowing that", "being that", "due to the fact that",
    "owing to the fact that", "in view of the fact that",
    "on account of the fact that",
}
ASSERTED_CAUSAL = {
    "because", "for", "as", "on the grounds that", "for the reason that",
}
TEMPORAL = {
    "when", "whenever", "after", "before", "until", "once", "as soon as",
    "by the time", "while", "as",
}
CONTRASTIVE = {
    "although", "though", "even though", "much as", "whereas",
    "notwithstanding", "despite the fact that", "in spite of the fact that",
}
CONDITIONAL = {
    "if", "unless", "provided that", "as long as", "so long as",
    "on condition that", "in case", "lest", "even if", "as if", "as though",
}
PURPOSE = {"so that", "in order that"}
SCALAR = {"let alone", "much less", "not to mention"}
COMPARATIVE = {"rather than", "instead of", "as opposed to"}

BASE_SUPPORT = {
    "factive_causal": 1.0,
    "asserted_causal": 0.60,
    "temporal": 0.45,
    "contrastive": -0.90,
    "conditional": -0.90,
    "purpose": -0.70,
    "scalar": -0.90,
    "comparative": -0.50,
    "other": 0.0,
}
CONCLUSION_CUE = re.compile(
    r"\b(?:therefore|thus|hence|consequently|as a result|"
    r"means|shows|suggests|indicates|proves|demonstrates|confirms|"
    r"must|should|cannot|can't|will|would|likely|unlikely|probably|"
    r"necessary|inevitable|important|clear|evident|obvious|"
    r"conclusion|decision|verdict|judgment|outcome|"
    r"closed|cancelled|rejected|approved|accepted|acquitted|convicted|"
    r"dismissed|failed|passed|won|lost|elected|appointed|resigned|"
    r"increased|decreased|rose|fell|grew|gained|declined|improved|worsened|"
    r"led to|resulted in|caused|produced|"
    r"damaged|destroyed|killed|injured|saved|rescued)\b", re.I)


def support_class(record):
    trigger, sense = record["trigger"], record["sense"]
    if trigger == "since":
        return "factive_causal" if sense == "causal" else "temporal"
    if trigger == "as":
        return {"causal": "asserted_causal", "temporal": "temporal",
                "comparative": "comparative", "prepositional": "comparative"}.get(
                    sense, "asserted_causal")
    if trigger == "while":
        return "temporal" if sense == "temporal" else "contrastive"
    if trigger in FACTIVE_CAUSAL:
        return "factive_causal"
    if trigger in ASSERTED_CAUSAL:
        return "asserted_causal"
    if trigger in TEMPORAL:
        return "temporal"
    if trigger in CONTRASTIVE:
        return "contrastive"
    if trigger in CONDITIONAL:
        return "conditional"
    if trigger in PURPOSE:
        return "purpose"
    if trigger in SCALAR:
        return "scalar"
    if trigger in COMPARATIVE:
        return "comparative"
    return "other"


def complement_presupposition(record, sclass):
    trigger = record["trigger"]
    if sclass in {"factive_causal", "contrastive"}:
        return True, "conjunction_factive"
    if sclass == "temporal":
        if trigger in {"before", "until", "whenever"}:
            return (True, "embedded_trigger") if record["embedded_trigger"] else (False, "none")
        return True, "conjunction_factive"
    if record["embedded_trigger"]:
        return True, "embedded_trigger"
    return False, "none"


def assess_support(record):
    sclass = support_class(record)
    comp_presup, source = complement_presupposition(record, sclass)
    conclusion = bool(CONCLUSION_CUE.search(record["main_clause"]))
    score = 0.55 * BASE_SUPPORT.get(sclass, 0.0) + 0.30 * int(comp_presup) + 0.15 * int(conclusion)
    if not comp_presup:
        label = "no_inferable_presupposition"
    elif score >= 0.65:
        if sclass in {"factive_causal", "asserted_causal"}:
            label = "argumentative_support"
        elif sclass == "temporal":
            label = "temporal_support"
        else:
            label = "support_candidate"
    elif sclass == "contrastive":
        label = "contrastive_not_support"
    elif sclass == "conditional":
        label = "conditional_not_support"
    elif sclass in {"purpose", "scalar", "comparative"}:
        label = "non_argumentative_connective"
    else:
        label = "weak_or_unclear_support"
    return {
        "support_class": sclass,
        "complement_presupposition": comp_presup,
        "presupposition_source": source,
        "conclusion_cue": conclusion,
        "support_score": round(score, 4),
        "support_label": label,
    }


def write_json(path: Path, obj, retries: int = 10):
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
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
    index, shard_path, out_root, max_docs, lexicon_path, sample_hits, min_score = args
    started = time.time()
    path = Path(shard_path)
    out = Path(out_root) / "shards" / f"{index:04d}"
    done = out / "stats.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    lexicon = mc.load_lexicon(Path(lexicon_path))
    matcher, phrases = mc.build_matcher(lexicon)

    counts = Counter()
    written = Counter()
    detail = defaultdict(lambda: {
        "hits": 0, "supporting": 0, "score_sum": 0.0,
        "classes": Counter(), "labels": Counter(), "senses": Counter(),
    })
    with gzip.open(path, "rb") as src, (out / "supporting_hits.jsonl.part").open("wb") as dst:
        for line_number, line in enumerate(src, 1):
            counts["documents"] += 1
            if max_docs and counts["documents"] > max_docs:
                counts["documents"] -= 1
                break
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                counts["invalid_json"] += 1
                continue
            text = doc.get("text") or ""
            if not isinstance(text, str):
                counts["documents_without_text"] += 1
                continue
            counts["text_characters"] += len(text)
            records, sentence_count = mc.extract_document_hits(text, matcher, phrases)
            counts["sentences_scanned"] += sentence_count
            if not records:
                continue
            counts["documents_with_hits"] += 1
            for record in records:
                assessment = assess_support(record)
                trigger = record["trigger"]
                item = detail[trigger]
                item["hits"] += 1
                item["score_sum"] += assessment["support_score"]
                item["classes"][assessment["support_class"]] += 1
                item["labels"][assessment["support_label"]] += 1
                item["senses"][record["sense"]] += 1
                supporting = (assessment["complement_presupposition"]
                              and assessment["support_score"] >= min_score)
                counts["candidates"] += 1
                if not supporting:
                    continue
                counts["supporting_candidates"] += 1
                item["supporting"] += 1
                if written[trigger] >= sample_hits:
                    continue
                written[trigger] += 1
                rid = hashlib.sha256(
                    f"support:{index}:{line_number}:{record['sentence_index']}:"
                    f"{trigger}:{record['trigger_char_span'][0]}".encode()
                ).hexdigest()[:24]
                payload = {
                    "record_id": rid,
                    "dataset": "allenai/dolma",
                    "dataset_version": "v1_5r2",
                    "document_id": doc.get("id"),
                    "source": doc.get("source", "unknown"),
                    "shard": path.name,
                    "shard_index": index,
                    "line_number": line_number,
                    **record,
                    "support": assessment,
                }
                dst.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))

    (out / "supporting_hits.jsonl.part").replace(out / "supporting_hits.jsonl")
    stats = {
        "index": index,
        "shard": path.name,
        "counts": dict(counts),
        "trigger_detail": {
            trigger: {
                "hits": item["hits"],
                "supporting": item["supporting"],
                "score_sum": item["score_sum"],
                "classes": dict(item["classes"]),
                "labels": dict(item["labels"]),
                "senses": dict(item["senses"]),
            }
            for trigger, item in detail.items()
        },
        "sampled_hits": sum(written.values()),
        "seconds": round(time.time() - started, 2),
        "complete_gzip_read": not (max_docs and counts["documents"] >= max_docs),
    }
    write_json(done, stats)
    return stats


def merge_and_summarize(out_root: Path, shard_paths, lexicon, args):
    _, phrases = mc.build_matcher(lexicon)
    states = defaultdict(lambda: {
        "hits": 0, "supporting": 0, "score_sum": 0.0,
        "classes": Counter(), "labels": Counter(), "senses": Counter(),
        "examples": [], "seen": set(),
    })
    corpus = Counter()
    combined = out_root / "supporting_hits.jsonl"
    with combined.with_suffix(".jsonl.part").open("wb") as dst:
        for index in range(len(shard_paths)):
            shard_dir = out_root / "shards" / f"{index:04d}"
            stats_path = shard_dir / "stats.json"
            hits_path = shard_dir / "supporting_hits.jsonl"
            if stats_path.exists():
                stats = json.loads(stats_path.read_text(encoding="utf-8"))
                corpus.update(stats.get("counts", {}))
                for trigger, item in (stats.get("trigger_detail") or {}).items():
                    state = states[trigger]
                    state["hits"] += item.get("hits", 0)
                    state["supporting"] += item.get("supporting", 0)
                    state["score_sum"] += item.get("score_sum", 0.0)
                    state["classes"].update(item.get("classes") or {})
                    state["labels"].update(item.get("labels") or {})
                    state["senses"].update(item.get("senses") or {})
            if not hits_path.exists():
                continue
            with hits_path.open("rb") as src:
                for line in src:
                    dst.write(line)
                    record = json.loads(line)
                    state = states[record["trigger"]]
                    key = mc.normalize(record["sentence"])[:160]
                    if key in state["seen"]:
                        continue
                    assessment = record["support"]
                    example_score = assessment["support_score"] + 0.2 * int(assessment["conclusion_cue"])
                    examples = state["examples"]
                    if len(examples) < 8:
                        examples.append([example_score, record])
                        state["seen"].add(key)
                    else:
                        worst = min(range(len(examples)), key=lambda i: examples[i][0])
                        if example_score > examples[worst][0]:
                            state["seen"].discard(mc.normalize(examples[worst][1]["sentence"])[:160])
                            examples[worst] = [example_score, record]
                            state["seen"].add(key)
    combined.with_suffix(".jsonl.part").replace(combined)

    ranking = []
    for trigger, state in states.items():
        entry = phrases.get(trigger)
        if entry is None:
            continue
        hits = state["hits"]
        supporting = state["supporting"]
        ranking.append({
            "trigger": trigger,
            "group": entry["group"],
            "trigger_class": entry["class"],
            "hits": hits,
            "supporting": supporting,
            "support_rate": round(supporting / hits, 4) if hits else 0.0,
            "mean_support_score": round(state["score_sum"] / hits, 4) if hits else 0.0,
            "support_classes": dict(state["classes"]),
            "labels": dict(state["labels"]),
            "senses": dict(state["senses"]),
            "examples": [
                {
                    "sentence": record["sentence"],
                    "complement": record["complement"],
                    "main_clause": record["main_clause"],
                    "support_class": record["support"]["support_class"],
                    "support_label": record["support"]["support_label"],
                    "support_score": record["support"]["support_score"],
                    "presupposition_source": record["support"]["presupposition_source"],
                    "conclusion_cue": record["support"]["conclusion_cue"],
                    "sense": record["sense"],
                    "source": record["source"],
                    "document_id": record["document_id"],
                }
                for _, record in sorted(state["examples"], key=lambda pair: pair[0], reverse=True)
            ],
        })
    ranking.sort(key=lambda item: (item["supporting"], item["mean_support_score"]), reverse=True)

    summary = {
        "status": "complete",
        "config": {
            "dataset": "allenai/dolma",
            "dataset_version": "v1_5r2",
            "shards": [path.name for path in shard_paths],
            "max_docs_per_shard": args.max_docs,
            "sample_hits_per_trigger_per_shard": args.sample_hits,
            "min_support_score": args.min_score,
            "lexicon": Path(args.lexicon).name,
            "lexicon_sha256": hashlib.sha256(Path(args.lexicon).read_bytes()).hexdigest(),
            "feature_version": "presupposition-support-v1",
        },
        "corpus": dict(corpus),
        "trigger_ranking": ranking,
        "supported_triggers": [
            item["trigger"] for item in ranking if item["supporting"] > 0
        ],
        "limits": [
            "Complement presupposition is inferred from conjunction factivity and embedded trigger cues; it is not a semantic proof.",
            "Support is approximated from causal connective semantics and conclusion cues in the main clause.",
            "Concessive, conditional, purpose and scalar connectives are expected to fail the support filter by design.",
            "Sampled examples are capped per trigger per shard; counts come from the full scan.",
            "Manual validation is required before using the retained sentences as gold presupposition-support pairs.",
        ],
    }
    write_json(out_root / "summary.json", summary)
    with (out_root / "support_ranking.tsv").open("w", encoding="utf-8") as handle:
        handle.write("trigger\tgroup\tclass\thits\tsupporting\tsupport_rate\t"
                     "mean_support_score\tlabels\n")
        for item in ranking:
            labels = ";".join(f"{key}:{value}" for key, value in sorted(item["labels"].items()))
            handle.write(
                f"{item['trigger']}\t{item['group']}\t{item['trigger_class']}\t"
                f"{item['hits']}\t{item['supporting']}\t{item['support_rate']:.4f}\t"
                f"{item['mean_support_score']:.4f}\t{labels}\n"
            )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Filter conjunction candidates whose complement presupposition supports the main clause")
    parser.add_argument("--lexicon", default=str(ROOT / "conjunctions.json"))
    parser.add_argument("--shards", default=str(REPO / "filter" / "sources" / "data_shards_103.txt"))
    parser.add_argument("--data-dir", default=str(REPO / "data"))
    parser.add_argument("--output", default=str(REPO / "results" / "presupposition_support_filter"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=0)
    parser.add_argument("--min-score", type=float, default=0.65)
    parser.add_argument("--sample-hits", type=int, default=20)
    args = parser.parse_args()

    lexicon_path = Path(args.lexicon).resolve()
    lexicon = mc.load_lexicon(lexicon_path)
    shard_paths = mc.resolve_shards(Path(args.shards), Path(args.data_dir), args.max_shards)
    missing = [str(path) for path in shard_paths if not path.exists()]
    if missing:
        raise SystemExit(f"Missing shard(s): {missing[:3]} ... ({len(missing)} total)")

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": "allenai/dolma",
        "dataset_version": "v1_5r2",
        "shards": [path.name for path in shard_paths],
        "max_docs_per_shard": args.max_docs,
        "sample_hits_per_trigger_per_shard": args.sample_hits,
        "min_support_score": args.min_score,
        "lexicon_sha256": hashlib.sha256(lexicon_path.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "feature_version": "presupposition-support-v1",
    }
    config_path = out_root / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old != config:
            raise RuntimeError("Existing output has a different configuration; choose a new output directory")
    write_json(config_path, config)

    began = time.time()
    items = [(index, str(path), str(out_root), args.max_docs, str(lexicon_path),
              args.sample_hits, args.min_score)
             for index, path in enumerate(shard_paths)]
    completed = []

    def record(stats):
        completed.append(stats)
        aggregate = Counter()
        for item in completed:
            aggregate.update(item["counts"])
        progress = {
            "status": "running",
            "completed_shards": len(completed),
            "total_shards": len(shard_paths),
            "elapsed_seconds": round(time.time() - began),
            "counts": dict(aggregate),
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

    summary = merge_and_summarize(out_root, shard_paths, lexicon, args)
    summary["elapsed_seconds"] = round(time.time() - began)
    write_json(out_root / "summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "output": str(out_root),
        "supported_triggers": summary["supported_triggers"],
        "corpus": summary["corpus"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
