"""Evaluate a causal LM on an NLI benchmark stored as JSONL.

Each record provides premise/hypothesis/gold. The evaluator reports two families
of metrics:

* likelihood: NLL of the hypothesis tokens given the premise, overall, per gold
  label, per trigger, plus pairwise accuracy on minimal pairs whose gold labels
  differ;
* generation: the model continues the premise, and the continuation is compared
  with the hypothesis using ROUGE-1/2/L (F1) and BERTScore (P/R/F1).
"""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_utils import resolve_model_path

HERE = Path(__file__).resolve().parent


def load_benchmark(path, limit=None):
    records = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("premise") or not rec.get("hypothesis"):
            raise ValueError(f"Line {line_number}: missing premise or hypothesis")
        records.append({
            "line_number": line_number,
            "uid": str(rec.get("id", line_number)),
            "premise": rec["premise"].strip(),
            "hypothesis": rec["hypothesis"].strip(),
            "gold": rec.get("gold"),
            "operator": rec.get("operator"),
            "trigger": rec.get("trigger"),
        })
        if limit is not None and len(records) == limit:
            break
    if not records:
        raise ValueError(f"No records in {path}")
    return records


def load_model(path, device):
    path = Path(path)
    dtype = "auto" if device.startswith("cuda") else torch.float32
    if (path / "adapter_config.json").is_file():
        from peft import PeftModel

        adapter = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
        base = adapter["base_model_name_or_path"]
        tokenizer_path = path if (path / "tokenizer_config.json").is_file() else base
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
        model = PeftModel.from_pretrained(model, str(path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=dtype)
    model.to(device).eval()
    return tokenizer, model


@torch.inference_mode()
def generate_outputs(model, tokenizer, records, device, max_new_tokens, batch_size):
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    prompts = [rec["premise"] + "\n" for rec in records]
    max_input = max(1, model.config.max_position_embeddings - max_new_tokens)
    outputs = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=max_input).to(device)
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = generated[:, encoded["input_ids"].shape[1]:]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return [text.strip() for text in outputs]


_BERT_SCORERS = {}


def _bertscorer(model_type, device):
    key = (model_type, device)
    if key not in _BERT_SCORERS:
        from bert_score import BERTScorer

        _BERT_SCORERS[key] = BERTScorer(model_type=model_type, device=device, batch_size=16)
    return _BERT_SCORERS[key]


def generation_metrics(predictions, references, device, model_type):
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge = {"rouge1": [], "rouge2": [], "rougeL": []}
    for reference, prediction in zip(references, predictions):
        scores = scorer.score(reference, prediction)
        for key in rouge:
            rouge[key].append(scores[key].fmeasure)

    count = len(predictions)
    precision, recall, f1 = [0.0] * count, [0.0] * count, [0.0] * count
    valid = [i for i, prediction in enumerate(predictions) if prediction.strip()]
    if valid:
        p, r, f = _bertscorer(model_type, device).score(
            [predictions[i] for i in valid], [references[i] for i in valid])
        for index, value in enumerate(valid):
            precision[value] = float(p[index])
            recall[value] = float(r[index])
            f1[value] = float(f[index])

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    metrics = {
        "records": count,
        "rouge1_f1": mean(rouge["rouge1"]),
        "rouge2_f1": mean(rouge["rouge2"]),
        "rougeL_f1": mean(rouge["rougeL"]),
        "bertscore_precision": mean(precision),
        "bertscore_recall": mean(recall),
        "bertscore_f1": mean(f1),
        "bertscore_model": model_type,
    }
    per_case = {
        "rouge1": rouge["rouge1"],
        "rouge2": rouge["rouge2"],
        "rougeL": rouge["rougeL"],
        "bertscore_precision": precision,
        "bertscore_recall": recall,
        "bertscore_f1": f1,
    }
    return metrics, per_case


@torch.inference_mode()
def score_records(path, records, device, generate=False, max_new_tokens=32,
                  generation_batch_size=8, bertscore_model="distilbert-base-uncased"):
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    tokenizer, model = load_model(path, device)
    rows = []
    for rec in records:
        text = rec["premise"] + " " + rec["hypothesis"]
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded.input_ids
        boundary = len(rec["premise"]) + 1
        start = next((i for i, (_, end) in enumerate(encoded.offset_mapping) if end > boundary), len(ids))
        if start == len(ids) or encoded.offset_mapping[start][0] < len(rec["premise"]):
            raise ValueError(f"Could not isolate hypothesis tokens on line {rec['line_number']}")
        if len(ids) > model.config.max_position_embeddings:
            raise ValueError(f"Line {rec['line_number']} exceeds the model context length")
        # Position j predicts token j because inputs start with BOS and omit the final token.
        inputs = torch.tensor([[tokenizer.bos_token_id] + ids[:-1]], device=device)
        targets = torch.tensor(ids[start:], device=device)
        logits = model(inputs, use_cache=False, logits_to_keep=len(targets)).logits[0].float()
        nll = torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        if not math.isfinite(nll):
            raise ValueError(f"Nonfinite NLL on line {rec['line_number']} for {path}")
        rows.append({
            "line_number": rec["line_number"],
            "uid": rec["uid"],
            "premise": rec["premise"],
            "hypothesis": rec["hypothesis"],
            "gold": rec["gold"],
            "operator": rec["operator"],
            "trigger": rec["trigger"],
            "hypothesis_tokens": len(targets),
            "nll": nll,
            "nll_per_token": nll / len(targets),
        })

    predictions = None
    if generate:
        predictions = generate_outputs(model, tokenizer, records, device,
                                       max_new_tokens, generation_batch_size)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    generation = None
    if generate:
        generation, per_case = generation_metrics(
            predictions, [rec["hypothesis"] for rec in records], device, bertscore_model)
        for row, prediction, r1, r2, rL, precision, recall, f1 in zip(
                rows, predictions, per_case["rouge1"], per_case["rouge2"], per_case["rougeL"],
                per_case["bertscore_precision"], per_case["bertscore_recall"], per_case["bertscore_f1"]):
            row.update({
                "generated": prediction,
                "rouge1_f1": r1,
                "rouge2_f1": r2,
                "rougeL_f1": rL,
                "bertscore_precision": precision,
                "bertscore_recall": recall,
                "bertscore_f1": f1,
            })
    return rows, generation


def _summary(rows):
    tokens = sum(r["hypothesis_tokens"] for r in rows)
    total = math.fsum(r["nll"] for r in rows)
    return {
        "records": len(rows),
        "hypothesis_tokens": tokens,
        "mean_nll": total / len(rows),
        "nll_per_token": total / tokens,
    }


def compute_metrics(rows):
    metrics = _summary(rows)

    by_gold = {}
    for label in sorted({r["gold"] or "unknown" for r in rows}):
        by_gold[label] = _summary([r for r in rows if (r["gold"] or "unknown") == label])
    metrics["by_gold"] = by_gold

    by_trigger = {}
    for trigger in sorted({r["trigger"] or "unknown" for r in rows}):
        by_trigger[trigger] = _summary([r for r in rows if (r["trigger"] or "unknown") == trigger])
    metrics["by_trigger"] = by_trigger

    groups = {}
    for row in rows:
        base = row["uid"][:-4] if row["uid"].endswith("-neg") else row["uid"]
        groups.setdefault(base, []).append(row)
    correct, total, details = 0, 0, []
    for base, members in sorted(groups.items()):
        if len(members) != 2:
            continue
        labels = {m["gold"] for m in members}
        if len(labels) < 2 or "entailment" not in labels:
            continue
        entailed = next(m for m in members if m["gold"] == "entailment")
        other = next(m for m in members if m is not entailed)
        ok = entailed["nll"] < other["nll"]
        correct += ok
        total += 1
        details.append({
            "group": base,
            "entailed_uid": entailed["uid"],
            "other_uid": other["uid"],
            "entailed_nll": entailed["nll"],
            "other_nll": other["nll"],
            "correct": ok,
        })
    metrics["pairwise"] = {
        "groups": total,
        "correct": correct,
        "accuracy": correct / total if total else None,
        "details": details,
    }
    return metrics


def find_checkpoints(run, wanted=None):
    paths = [p for p in run.glob("checkpoint-*")
             if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()]
    paths.sort(key=lambda p: int(p.name.removeprefix("checkpoint-")))
    if wanted:
        by_name = {p.name: p for p in paths}
        missing = [name for name in wanted if name not in by_name]
        if missing:
            raise SystemExit(f"Unknown checkpoints {missing} in {run}; available: {sorted(by_name)}")
        paths = [by_name[name] for name in wanted]
    if not paths:
        raise ValueError(f"No saved training checkpoints in {run}")
    return paths


def main():
    parser = argparse.ArgumentParser(description="NLL evaluation on a JSONL NLI benchmark")
    parser.add_argument("--benchmark", type=Path, default=HERE / "data" / "benchmark.jsonl")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--llm", type=str, default="llama3.2-1B")
    parser.add_argument("--checkpoints", nargs="*", default=None,
                        help="Only evaluate these checkpoint directory names")
    parser.add_argument("--num_eval", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--require_cuda", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--generate", action=argparse.BooleanOptionalAction, default=True,
                        help="Continue the premise and score ROUGE/BERTScore against the hypothesis")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--generation_batch_size", type=int, default=8)
    parser.add_argument("--bertscore_model", type=str, default="distilbert-base-uncased")
    args = parser.parse_args()

    if args.require_cuda is None:
        args.require_cuda = True
    if args.require_cuda and not torch.cuda.is_available():
        parser.error("GPU execution requested but PyTorch cannot access a CUDA device")
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.num_eval is not None and args.num_eval < 1:
        parser.error("--num_eval must be positive")
    if not args.benchmark.is_file():
        parser.error(f"benchmark not found: {args.benchmark}")

    run = args.output_dir.resolve()
    if not args.model_path:
        base_file = run / "base_model.txt"
        args.model_path = base_file.read_text(encoding="utf-8-sig").strip() if base_file.is_file() else resolve_model_path(args.llm, None)
    checkpoints = find_checkpoints(run, args.checkpoints)

    data = args.benchmark.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    records = load_benchmark(args.benchmark, args.num_eval)
    output = run / "evaluation" / f"benchmark-{digest[:12]}-{len(records)}"
    output.mkdir(parents=True, exist_ok=True)
    print(f"Benchmark: {args.benchmark} ({len(records)} records)", flush=True)
    print(f"Device: {device}", flush=True)

    models = [("base", 0, args.model_path)]
    for path in checkpoints:
        state_file = path / "trainer_state.json"
        epoch = json.loads(state_file.read_text(encoding="utf-8"))["epoch"] if state_file.is_file() else None
        models.append((path.name, epoch, str(path)))

    summary = []
    for name, epoch, path in models:
        rows, generation = score_records(
            path, records, device,
            generate=args.generate,
            max_new_tokens=args.max_new_tokens,
            generation_batch_size=args.generation_batch_size,
            bertscore_model=args.bertscore_model,
        )
        metrics = compute_metrics(rows)
        if generation is not None:
            metrics["generation"] = generation
        payload = {
            "epoch": epoch,
            "checkpoint": path,
            "benchmark": str(args.benchmark.resolve()),
            "benchmark_sha256": digest,
            "metrics": metrics,
            "cases": rows,
        }
        target = output / f"{name}.json"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as tmp:
            json.dump(payload, tmp, indent=2, allow_nan=False)
        Path(tmp.name).replace(target)
        summary.append({"name": name, "epoch": epoch, "metrics": metrics})
        acc = metrics["pairwise"]["accuracy"]
        acc_text = "n/a" if acc is None else f"{acc:.3f}"
        line = (f"{name}: mean_nll={metrics['mean_nll']:.4f} "
                f"nll/token={metrics['nll_per_token']:.4f} pair_acc={acc_text}")
        if generation is not None:
            line += (f" rouge1={generation['rouge1_f1']:.4f}"
                     f" rouge2={generation['rouge2_f1']:.4f}"
                     f" rougeL={generation['rougeL_f1']:.4f}"
                     f" bertscore_f1={generation['bertscore_f1']:.4f}")
        print(line, flush=True)

    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as tmp:
        json.dump({"benchmark": str(args.benchmark.resolve()), "benchmark_sha256": digest,
                   "models": summary}, tmp, indent=2, allow_nan=False)
    Path(tmp.name).replace(output / "summary.json")
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
