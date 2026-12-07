"""Train on the SFT corpus, then evaluate every checkpoint on the benchmark."""
import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="SFT training + benchmark evaluation")
    parser.add_argument("--llm", type=str, default="llama3.2-1B")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--training_file", type=Path, default=HERE / "data" / "training.txt")
    parser.add_argument("--benchmark", type=Path, default=HERE / "data" / "benchmark.jsonl")
    parser.add_argument("--train_size", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save_total_limit", type=int, default=None,
                        help="Keep only the last N checkpoints (default: keep all epochs)")
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--generate", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate ROUGE/BERTScore on premise continuations")
    args = parser.parse_args()

    os.chdir(HERE)
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE / ".cache" / "datasets"))
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = HERE / "runs" / f"sft.{args.llm}.{args.train_size}.{run_id}"
    (HERE / "logs" / "train").mkdir(parents=True, exist_ok=True)
    (HERE / "logs" / "test").mkdir(parents=True, exist_ok=True)

    train_log = HERE / "logs" / "train" / f"{run_dir.name}.log"
    with train_log.open("x", encoding="utf-8") as log:
        subprocess.run([
            sys.executable, "-u", "train.py",
            "--llm", args.llm,
            "--training_file", str(args.training_file),
            "--train_size", str(args.train_size),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr),
            "--seed", str(args.seed),
            "--require_cuda",
            "--output_dir", str(run_dir),
            "--use_lora" if args.use_lora else "--no-use_lora",
        ] + (["--model_path", args.model_path] if args.model_path else [])
          + (["--save_total_limit", str(args.save_total_limit)] if args.save_total_limit else []),
            stdout=log, stderr=subprocess.STDOUT, check=True)

    eval_log = HERE / "logs" / "test" / f"{run_dir.name}.log"
    with eval_log.open("x", encoding="utf-8") as log:
        subprocess.run([
            sys.executable, "-u", "eval.py",
            "--benchmark", str(args.benchmark),
            "--output_dir", str(run_dir),
            "--llm", args.llm,
            "--require_cuda",
            "--generate" if args.generate else "--no-generate",
        ] + (["--model_path", args.model_path] if args.model_path else []),
            stdout=log, stderr=subprocess.STDOUT, check=True)

    print(f"Run: {run_dir}")
    print(f"Train log: {train_log}")
    print(f"Eval log: {eval_log}")


if __name__ == "__main__":
    main()
