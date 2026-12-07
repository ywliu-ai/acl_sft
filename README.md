# acl_sft

Experiments on mining presupposition-bearing arguments from web-scale pretraining
corpora, and on fine-tuning small language models for presupposition inference
(IMPPRES-style NLL evaluation).

## Data provenance

### `data/` — Dolma, the OLMo pretraining corpus

- **Source**: [Dolma](https://allenai.github.io/dolma/), the open pretraining corpus
  built by AI2 for the OLMo model family, distributed as the `allenai/dolma`
  dataset on the HuggingFace Hub.
- **Version**: `v1_5r2` — Dolma v1.5, release 2; the `sample` split (the sampled
  subset of the full corpus).
- **Local copy**: 103 gzipped shards `v1_5r2_sample-0000.json.gz` …
  `v1_5r2_sample-0102.json.gz`, 15.3 GB in total. The shard manifest is
  [`filter/sources/data_shards_103.txt`](filter/sources/data_shards_103.txt)
  (the 26- and 41-shard lists are earlier subsets used for trial runs).
- **Format**: gzipped JSONL, one document per line, with the Dolma document
  schema `id`, `text`, `source`, `version`, `created`, `added`. Sampling the first
  shards yields `c4` and `gutenberg` documents, consistent with Dolma's
  multi-source composition.

### Why the raw corpus is not in git

`data/` (15.3 GB) and `filter/cache/` (15.3 GB of derived per-shard checkpoints,
regenerable with [`filter/filter_dolma.py`](filter/filter_dolma.py)) are ignored by
[`.gitignore`](.gitignore): they exceed GitHub's per-file and repository limits and
are publicly re-downloadable. To restore the corpus, fetch the `v1_5r2` sample
shards from `allenai/dolma` and place them in `data/`:

```bash
pip install huggingface_hub
huggingface-cli download allenai/dolma --repo-type dataset \
  --include "*v1_5r2_sample-*" --local-dir data
```

### Small datasets kept in git

| Path | Content |
| --- | --- |
| `sft/data/*.txt` | SFT training sets (mixed / strict / source-passage variants) |
| `sft/data/benchmark.jsonl` | Evaluation benchmark |
| `finetuning/eval/data/*.jsonl` | Held-out NLI/presupposition benchmarks, including `nli_corpus.main.gender_race.imppres.jsonl` |
| `imppres.jsonl` | Legacy IMPPRES lookup file |
| `filter/sources/*.txt` | Dolma shard manifests |
| `filter/keywords.json` | Group/stereotype lexicon used for candidate mining |

Ignored as well: `/results/`, `finetuning/{runs,cache,logs}`, `sft/{models,runs,logs}`,
and all model weights (`*.safetensors`, `*.bin`, `*.pt`, …).

## Layout

| Directory | Purpose |
| --- | --- |
| `filter/` | Keyword/structure mining over Dolma shards (`filter_dolma.py`, `filter_p23.py`) |
| `finetuning/` | Legacy experiment pipeline, filtering and evaluation scripts |
| `sft/` | Self-contained SFT + evaluation pipeline (`train.sh` entry point) |

## Environment

Python 3.13 (see `.python-version`); the `sft/` pipeline supports Python 3.10+.
Dependencies are pinned in `sft/pyproject.toml`, `sft/requirements.txt`, and
`sft/uv.lock`. PyTorch/CUDA are expected to come from the local environment.

## Training and evaluation

Models are read from `sft/models/<name>/` (nothing is downloaded). The single entry
point trains on `sft/data/training.txt` and then evaluates on
`sft/data/benchmark.jsonl`:

```bash
cd sft
./train.sh                                # defaults
LLM=lynx-olmo-3b-base EPOCHS=3 ./train.sh  # pick a local model
LORA=1 CUDA_VISIBLE_DEVICES=0 ./train.sh   # LoRA instead of full fine-tuning
```

See [`sft/train.sh`](sft/train.sh) for all environment overrides (`MODEL_PATH`, `N`,
`BATCH`, `LR`, `TRAIN_FILE`, `BENCHMARK`, `--save_total_limit`, …).
