#!/usr/bin/env bash
# Launch SFT training (train.py) followed by benchmark evaluation (eval.py).
#
# Models are read from sft/models/<name>/. Nothing is downloaded.
#
# Examples:
#   ./train.sh
#   LLM=olmo-3b ./train.sh
#   MODEL_PATH=models/Llama-3.2-1B N=1000 EPOCHS=10 BATCH=16 ./train.sh
#   CUDA_VISIBLE_DEVICES=0,1 ./train.sh --use_lora
#   PYTHON=/opt/conda/bin/python ./train.sh --save_total_limit 2
set -eo pipefail
cd "$(dirname "$0")"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x ./.venv/bin/python ]]; then
    PYTHON=./.venv/bin/python
  elif [[ -x ../.venv/bin/python ]]; then
    PYTHON=../.venv/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
  else
    PYTHON=python
  fi
fi

LLM="${LLM:-llama3.2-1B}"

export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$PWD/.cache/datasets}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

EXTRA=()
[[ -n "${MODEL_PATH:-}" ]] && EXTRA+=(--model_path "$MODEL_PATH")
[[ "${LORA:-0}" == "1" ]] && EXTRA+=(--use_lora)

set -x
"$PYTHON" -u run.py \
  --llm "$LLM" \
  --training_file "${TRAIN_FILE:-data/training.txt}" \
  --benchmark "${BENCHMARK:-data/benchmark.jsonl}" \
  --train_size "${N:-1000}" \
  --epochs "${EPOCHS:-10}" \
  --batch_size "${BATCH:-16}" \
  --lr "${LR:-5e-5}" \
  --seed "${SEED:-1}" \
  "${EXTRA[@]}" \
  "$@"
