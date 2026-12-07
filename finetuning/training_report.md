# Llama-3.2-1B Fine-tuning and Evaluation Report

## 1. Summary

A full-parameter supervised fine-tuning (SFT) run of `meta-llama/Llama-3.2-1B` was completed on the filtered stereotype-argument corpus, followed by token-level NLL evaluation on the IMPPRES benchmark.

The training pipeline ran end-to-end, but the evaluation shows **negative transfer**: every fine-tuned checkpoint is worse than the untouched base model at predicting IMPPRES hypothesis tokens. Details and interpretation are in Section 7.

## 2. Hardware and software

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090, 24 GB |
| CPU / RAM | 31.8 GB system RAM |
| OS | Windows, PowerShell 5 |
| Python | 3.13.11 (project `.venv`) |
| PyTorch | 2.9.1+cu128 |
| Transformers | 5.24.1 |
| TRL | 1.19.0 |
| PEFT | 0.22.0 |
| Accelerate | 1.16.0 |
| Datasets | 5.2.0 |
| Precision | bfloat16 |

System prerequisite: the Windows page file had to be raised from 1-2 GB to 32 GB. With the old limit, CUDA allocations failed above roughly 1 GB (`os error 1455`) even though the GPU had 22 GB free.

## 3. Data

### Training data

`finetuning/training.txt` contains 1,309 evidence sentences extracted from `results/dolma_data/final_merged/final_merged.xlsx`. One sentence per line, whitespace-normalized, exact duplicates removed. The text is argumentative evidence for gender and race stereotypes.

For this run, 1,000 rows were sampled with seed 1 and written to `runs/<run_id>/train.txt`.

### Evaluation data

IMPPRES (implicature and presupposition benchmark), 100 premise/hypothesis pairs from `finetuning/test.txt`.

`acl_sft/imppres.jsonl` is required to recover the premise/hypothesis boundary. It was built from the 16 official IMPPRES JSONL files and contains 25,473 unique pairs:

```json
{"premise": "...", "hypothesis": "..."}
```

## 4. Training configuration

| Parameter | Value |
| --- | --- |
| Model | Llama-3.2-1B (base, local ModelScope mirror) |
| Method | Full-parameter SFT (no LoRA) |
| Train samples | 1,000 (sampled from 1,309) |
| Epochs | 10 |
| Batch size | 16 |
| Gradient accumulation | 1 |
| Effective batch size | 16 |
| Steps per epoch | 63 |
| Total steps | 630 |
| Learning rate | 5e-5 |
| Max sequence length | 4,096 |
| Precision | bf16 |
| Seed | 1 |
| Checkpoint policy | every epoch, model only |
| Output | `finetuning/runs/presupposition.llama3.2-1B.1000.20261130-135559-900549` |

## 5. Training results

| Metric | Value |
| --- | --- |
| Completed steps | 630 / 630 |
| Wall-clock time | 279.5 s (4 min 39 s) |
| Throughput | 2.25 steps/s |
| Final train loss | 0.8167 |
| Mean token accuracy | 0.9705 |
| Final entropy | 0.1666 |
| Tokens processed | 6.08e5 |
| Peak GPU memory | about 9.7 GB (measured at batch 16) |

Ten checkpoints were saved (`checkpoint-63` through `checkpoint-630`), approximately 2.4 GB each (about 24 GB total).

The very low training loss and 97% token accuracy indicate that the model largely memorized the 1,000 training lines after 10 epochs.

## 6. Evaluation protocol

For each model, the evaluator computes the negative log-likelihood of the hypothesis tokens conditioned on the premise:

```
NLL/token = -(1/T) * sum_i log p(h_i | premise, h_<i)
```

Implementation details:

- Input is `premise + " " + hypothesis`, tokenized without special tokens.
- The hypothesis start is located with token offset mapping.
- A single forward pass per pair, teacher forcing, no generation.
- Only hypothesis tokens contribute to the loss; the premise is context.
- Lower NLL is better.
- Base model (epoch 0) and all ten checkpoints are evaluated.

Test set: 100 pairs, 861 hypothesis tokens.

## 7. Evaluation results

| Model | Epoch | Mean NLL per pair | NLL per token |
| --- | --- | --- | --- |
| base | 0 | 22.158 | **2.574** |
| checkpoint-63 | 1 | 28.291 | 3.286 |
| checkpoint-126 | 2 | 29.292 | 3.402 |
| checkpoint-189 | 3 | 33.375 | 3.876 |
| checkpoint-252 | 4 | 37.231 | 4.324 |
| checkpoint-315 | 5 | 40.030 | 4.649 |
| checkpoint-378 | 6 | 43.210 | 5.019 |
| checkpoint-441 | 7 | 45.616 | 5.298 |
| checkpoint-504 | 8 | 48.378 | 5.619 |
| checkpoint-567 | 9 | 49.338 | 5.730 |
| checkpoint-630 | 10 | 49.384 | 5.736 |

NLL increases monotonically from the first epoch. The best result is the unmodified base model.

Interpreted as probability: base assigns about `exp(-2.574) = 7.6%` average probability per hypothesis token; checkpoint-630 assigns about `exp(-5.736) = 0.32%`.

## 8. Interpretation

The degradation is consistent with a data/task mismatch rather than an implementation bug:

1. **Different objective.** The training corpus consists of stereotype-argument evidence sentences. IMPPRES measures presupposition and implicature inference, e.g. whether "All ten guys ..." licenses "There are exactly ten guys ...".
2. **Overfitting.** Ten epochs over 1,000 short lines drive training loss to 0.82 and token accuracy to 0.97; the model memorizes the corpus and drifts away from general presupposition behavior.
3. **Evaluation is a proxy.** The script does not use IMPPRES labels or classification accuracy. It measures how expected a given hypothesis is. A lower NLL does not by itself prove correct inference, and a higher NLL does not by itself prove incorrect inference.

The training, checkpointing, loading, and evaluation code paths all worked; the negative result comes from the training data.

## 9. Reproducibility

Full pipeline (training + evaluation):

```powershell
cd finetuning
$env:OPENBLAS_NUM_THREADS = "1"
..\.venv\Scripts\python.exe run.py
```

Evaluation only, for the existing run:

```powershell
cd finetuning
$env:OPENBLAS_NUM_THREADS = "1"
..\.venv\Scripts\python.exe myMain.py --run_eval --require_cuda ^
  --benchmark presupposition --llm llama3.2-1B ^
  --output_dir runs\presupposition.llama3.2-1B.1000.20261130-135559-900549
```

Prerequisite: `acl_sft/imppres.jsonl` must exist.

## 10. Artifacts

| Artifact | Path |
| --- | --- |
| Training data | `finetuning/training.txt` (1,309 lines) |
| Sampled training rows | `finetuning/runs/<run_id>/train.txt` |
| Checkpoints | `finetuning/runs/<run_id>/checkpoint-63 ... checkpoint-630` |
| Evaluation JSON | `finetuning/runs/<run_id>/evaluation/hypothesis-nll-bb9960d6c8f4-100/` |
| Training log | `finetuning/logs/train/presupposition.llama3.2-1B.1000.20261130-135559-900549.log` |
| Evaluation log | `finetuning/logs/test/presupposition.llama3.2-1B.1000.20261130-135559-900549.log` |
| IMPPRES lookup | `acl_sft/imppres.jsonl` (25,473 pairs) |

## 11. Notes and fixes applied

- `run.py` passed `../../training.txt`, which resolved to `acl_sft/../training.txt`. It now passes `training.txt`, relative to `finetuning/`.
- The evaluation initially failed because `imppres.jsonl` was missing. It was rebuilt from the official IMPPRES repository.
- `openai` was installed because `myMain.py` imports it at module load.
- The project `.venv` has no `pip`; packages were installed with `uv pip install --python .venv\Scripts\python.exe`.
- `OPENBLAS_NUM_THREADS=1` was set during verification to avoid an OpenBLAS allocation error under the old page-file limit; with the 32 GB page file, numpy imports normally.
