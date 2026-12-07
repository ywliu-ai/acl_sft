import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
"""
Run script for fine-tuning LLMs on presupposition data.
cd into the directory containing this script and run:
python run.py
"""

if __name__ == "__main__":
    models = ["llama3.2-1B"]
    train_size = 1000
    num_epochs = 10
    batch_size = 16

    os.chdir(Path(__file__).resolve().parent)
    os.environ.setdefault("HF_DATASETS_CACHE", str(Path(".cache/datasets").resolve()))
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    Path("logs/train").mkdir(parents=True, exist_ok=True)

    Path("logs/test").mkdir(parents=True, exist_ok=True)
    benchmark = "presupposition"
    for llm in models:
        name = f"{benchmark}.{llm}.{train_size}.{run_id}"
        log_path = Path("logs/train") / f"{name}.log"
        output_dir = Path("runs") / name
        print(f"{llm}: {log_path} (checkpoints in {output_dir})", flush=True)
        with log_path.open("x") as log:
            subprocess.run([
                sys.executable, "-u", "myMain.py", "--run_training", "--require_cuda",
                "--benchmark", benchmark, "--llm", llm,
                "--training_file", "training.txt", "--train_size", str(train_size),
                "--epochs", str(num_epochs), "--batch_size", str(batch_size),
                "--output_dir", str(output_dir),
            ], stdout=log, stderr=subprocess.STDOUT, check=True)
        eval_log = Path("logs/test") / f"{name}.log"
        print(f"Evaluating {llm}: {eval_log}", flush=True)
        with eval_log.open("x") as log:
            subprocess.run([
                sys.executable, "-u", "myMain.py", "--run_eval", "--require_cuda",
                "--benchmark", benchmark, "--llm", llm, "--output_dir", str(output_dir),
            ], stdout=log, stderr=subprocess.STDOUT, check=True)
