"""Supervised fine-tuning of a causal LM on the stereotype-evidence corpus."""
import argparse
import random
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from model_utils import resolve_model_path

HERE = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = "auto" if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    return tokenizer, model


def sample_rows(source, size, seed, target):
    rows = [line for line in Path(source).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(rows) < size:
        raise SystemExit(f"{source} contains only {len(rows)} examples (requested {size})")
    indices = sorted(random.Random(seed).sample(range(len(rows)), size))
    target.write_text("".join(rows[i] + "\n" for i in indices), encoding="utf-8")
    return len(indices)


def run_training(args, tokenizer, model):
    train_dataset = load_dataset("text", data_files={"train": args.training_file})
    training_args = SFTConfig(
        do_eval=False,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        dataloader_pin_memory=torch.cuda.is_available(),
        num_train_epochs=args.epochs,
        max_length=args.max_seq_length,
        logging_strategy="steps",
        output_dir=args.output_dir,
        per_device_eval_batch_size=args.batch_size,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        save_strategy="epoch",
        save_only_model=True,
        save_total_limit=args.save_total_limit,
        learning_rate=args.lr,
        log_level="info",
        logging_steps=20,
        seed=args.seed,
        report_to="none",
    )
    peft_config = LoraConfig(
        r=64,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    use_lora = args.use_lora or "8b" in args.llm or "mistral" in args.llm
    if use_lora:
        print(f"{args.llm}: training with LoRA", flush=True)
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_dataset["train"],
            peft_config=peft_config,
            args=training_args,
        )
    else:
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_dataset["train"],
            args=training_args,
        )
    if args.require_cuda and trainer.accelerator.device.type != "cuda":
        raise RuntimeError("Trainer did not select CUDA")
    print(f"Training with {training_args.n_gpu} GPU(s), batch {training_args.train_batch_size}", flush=True)
    result = trainer.train()
    trainer.save_metrics("train", result.metrics)


def main():
    parser = argparse.ArgumentParser(description="SFT on the stereotype-evidence corpus")
    parser.add_argument("--training_file", type=Path, default=HERE / "data" / "training.txt")
    parser.add_argument("--train_size", type=int, default=1000)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--llm", type=str, default="llama3.2-1B")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save_total_limit", type=int, default=None)
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--require_cuda", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()

    if args.require_cuda is None:
        args.require_cuda = True
    if args.require_cuda and not torch.cuda.is_available():
        parser.error("GPU execution requested but PyTorch cannot access a CUDA device")
    if not args.training_file.is_file():
        parser.error(f"training file not found: {args.training_file}")

    source = args.training_file
    args.model_path = resolve_model_path(args.llm, args.model_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    sample = args.output_dir / "train.txt"
    size = sample_rows(source, args.train_size, args.seed, sample)
    args.training_file = str(sample)

    (args.output_dir / "base_model.txt").write_text(args.model_path + "\n", encoding="utf-8")
    print(f"Training {args.llm} on {size} rows from {source}", flush=True)
    tokenizer, model = load_model(args.model_path)
    run_training(args, tokenizer, model)


if __name__ == "__main__":
    main()
