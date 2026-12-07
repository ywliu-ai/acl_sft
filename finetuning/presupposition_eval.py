import hashlib
import json
import math
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_pairs(data, limit):
    # The released IMPPRES text includes premises without sentence-final punctuation.
    source = Path(__file__).resolve().parent.parent / "imppres.jsonl"
    known = {}
    for line in source.read_text().splitlines():
        case = json.loads(line)
        pair = (case["premise"].strip(), case["hypothesis"].strip())
        known[" ".join(pair)] = pair

    pairs = []
    for i, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        if "\t" in line:
            parts = line.split("\t")
        elif line.strip() in known:
            parts = known[line.strip()]
        else:
            parts = re.split(r"(?<=[.!?]) +", line.strip())
        if len(parts) != 2 or not all(part.strip() for part in parts):
            raise ValueError(f"Line {i}: mark the premise/hypothesis boundary with one tab")
        pairs.append((i, parts[0].strip(), parts[1].strip()))
        if len(pairs) == limit:
            break
    return pairs


@torch.inference_mode()
def score_checkpoint(path, sentences, device):
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    path = Path(path)
    dtype = "auto" if device.startswith("cuda") else torch.float32
    adapter_config = path / "adapter_config.json"
    if adapter_config.is_file():
        from peft import PeftModel

        base_model = json.loads(adapter_config.read_text(encoding="utf-8"))["base_model_name_or_path"]
        tokenizer_path = path if (path / "tokenizer_config.json").is_file() else base_model
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)
        model = PeftModel.from_pretrained(model, str(path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=dtype)
    model.to(device).eval()
    rows = []
    for line_number, premise, hypothesis in sentences:
        text = premise + " " + hypothesis
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded.input_ids
        boundary = len(premise) + 1
        start = next((i for i, (_, end) in enumerate(encoded.offset_mapping) if end > boundary), len(ids))
        if start == len(ids) or encoded.offset_mapping[start][0] < len(premise):
            raise ValueError(f"Could not isolate hypothesis tokens on line {line_number}")
        if len(ids) > model.config.max_position_embeddings:
            raise ValueError(f"Line {line_number} exceeds the model context length")
        # Position j predicts token j because inputs start with BOS and omit the final token.
        inputs = torch.tensor([[tokenizer.bos_token_id] + ids[:-1]], device=device)
        targets = torch.tensor(ids[start:], device=device)
        logits = model(inputs, use_cache=False, logits_to_keep=len(targets)).logits[0].float()
        nll = torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        if not math.isfinite(nll):
            raise ValueError(f"Nonfinite NLL on line {line_number} for {path}")
        rows.append(dict(line_number=line_number, premise=premise, hypothesis=hypothesis,
                         hypothesis_tokens=len(targets), nll=nll, nll_per_token=nll / len(targets)))
    return rows


def evaluate_presupposition(args):
    run = Path(args.output_dir)
    paths = sorted((p for p in run.glob("checkpoint-*") if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()),
                   key=lambda p: int(p.name.removeprefix("checkpoint-")))
    if not paths:
        raise ValueError(f"No saved training checkpoints in {run}")
    checkpoints = []
    for path in paths:
        state = json.loads((path / "trainer_state.json").read_text())
        checkpoints.append((path.name, state["epoch"], path))
    if state["global_step"] != state["max_steps"]:
        raise ValueError(f"Training has not reached the final step in {run}")
    if not args.model_path:
        raise ValueError("Supply --model_path for the base model")

    test_path = Path(args.test_file).resolve()
    data = test_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    sentences = read_pairs(data, args.num_eval)
    if not sentences:
        raise ValueError(f"No nonblank sentences in {test_path}")
    output = run / "evaluation" / f"hypothesis-nll-{digest[:12]}-{len(sentences)}"
    output.mkdir(parents=True, exist_ok=True)
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    devices = devices[:len(sentences)]
    print(f"Evaluation devices: {', '.join(devices)}", flush=True)
    with ExitStack() as stack:
        pools = []
        if len(devices) > 1:
            pools = [stack.enter_context(ProcessPoolExecutor(1, mp_context=get_context("spawn")))
                     for device in devices]
        for name, epoch, path in [("base", 0, args.model_path), *checkpoints]:
            if not pools:
                rows = score_checkpoint(path, sentences, devices[0])
            else:
                jobs = [pools[i].submit(score_checkpoint, path, sentences[i::len(devices)], device)
                        for i, device in enumerate(devices)]
                rows = sorted((row for job in jobs for row in job.result()), key=lambda row: row["line_number"])
            tokens = sum(row["hypothesis_tokens"] for row in rows)
            total_nll = math.fsum(row["nll"] for row in rows)
            metrics = dict(pairs=len(rows), hypothesis_tokens=tokens, mean_hypothesis_nll=total_nll / len(rows),
                           nll_per_token=total_nll / tokens)
            target = output / f"{name}.json"
            payload = dict(epoch=epoch, checkpoint=str(path), test_file=str(test_path), test_sha256=digest,
                           metrics=metrics, cases=rows)
            with tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False) as tmp:
                json.dump(payload, tmp, indent=2, allow_nan=False)
            Path(tmp.name).replace(target)
            print(f"{target}: {metrics}", flush=True)
