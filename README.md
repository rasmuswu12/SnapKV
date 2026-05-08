# SnapKV Cache Compression Evaluation

This repository contains a compact implementation of SnapKV-style KV cache compression for causal language model inference, together with an evaluation script for comparing it against the normal KV cache baseline.

The current experiment uses a local `pythia-70m` checkpoint and evaluates on PG-19 plus WikiText-103. The report below is generated from `eval_results.json`.

## What is included

- `snapkv.py`: SnapKV cache compression, CUDA/CPU timing helper, and FLOPs estimator.
- `eval.py`: evaluation entry point for baseline and SnapKV runs.
- `eval_results.json`: saved benchmark results used in the report.
- `.gitignore`: excludes local model/data folders and course-only artifacts.

## Repository layout

```text
SnapKV/
  eval.py
  snapkv.py
  eval_results.json
  README.md
```

Local model files and datasets are intentionally ignored by git. Put them under the paths below before running the evaluation:

```text
SnapKV/
  pythia-70m/
  data/
    pg19/
    wikitext-103-raw-v1/
```

`eval.py` uses `local_files_only=True`, so the model checkpoint must already exist locally.

## Installation

Python 3.10+ is recommended. Install the main dependencies:

```bash
pip install torch transformers datasets safetensors huggingface_hub
```

For CUDA evaluation, install the PyTorch build matching your CUDA version from the official PyTorch instructions.

## Download local assets

The evaluation script reads local files only. The commands below rebuild the same directory format used by this repository.

### 1. Download Pythia-70M

The expected model folder is a normal Hugging Face snapshot of [`EleutherAI/pythia-70m`](https://huggingface.co/EleutherAI/pythia-70m), placed directly at `pythia-70m/`:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='EleutherAI/pythia-70m', local_dir='pythia-70m', local_dir_use_symlinks=False)"
```

After downloading, the directory should contain files such as:

```text
pythia-70m/
  config.json
  tokenizer.json
  tokenizer_config.json
  special_tokens_map.json
  model.safetensors
  pytorch_model.bin
```

The current local copy has both `model.safetensors` and `pytorch_model.bin`. Keeping both is fine; Transformers will choose a compatible weight file when loading the model.

### 2. Download WikiText-103

`eval.py` loads WikiText with `datasets.load_from_disk`, so the dataset must be saved as a Hugging Face Arrow dataset directory, not as raw text files. This matches the current `data/wikitext-103-raw-v1/` format.

```bash
python - <<'PY'
from pathlib import Path
from datasets import load_dataset

out = Path("data/wikitext-103-raw-v1")
out.parent.mkdir(parents=True, exist_ok=True)

dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
dataset.save_to_disk(str(out))
print(f"saved {out}")
PY
```

Expected layout:

```text
data/wikitext-103-raw-v1/
  dataset_dict.json
  train/
  validation/
  test/
```

### 3. Create the PG-19 validation sample

This repo does not use the full PG-19 dataset. The current `data/pg19/` folder contains one extracted validation sample:

```text
data/pg19/
  validation_sample.jsonl
  raw/
    1022.txt
```

`eval.py` first looks for `data/pg19/validation_sample.jsonl`. If that file exists, it reads the `text` field from the JSONL file and does not need the full PG-19 split. The sample used here is Project Gutenberg book `1022`, "Walking" by Henry David Thoreau.

Generate the same sample from [`deepmind/pg19`](https://huggingface.co/datasets/deepmind/pg19):

```bash
python - <<'PY'
import csv
import json
from pathlib import Path
from datasets import load_dataset

out = Path("data/pg19")
raw = out / "raw"
out.mkdir(parents=True, exist_ok=True)
raw.mkdir(parents=True, exist_ok=True)

dataset = load_dataset("deepmind/pg19", split="validation", trust_remote_code=True)
sample = next(row for row in dataset if row["url"].rstrip("/").endswith("/1022"))

book_id = "1022"
record = {
    "_id": book_id,
    "short_book_title": sample["short_book_title"],
    "publication_date": int(sample["publication_date"]),
    "url": sample["url"],
    "text": sample["text"],
    "source_files_txt": f"validation/{book_id}.txt",
}

(out / "validation_sample.jsonl").write_text(
    json.dumps(record, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
(raw / f"{book_id}.txt").write_text(sample["text"], encoding="utf-8")

with (out / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([book_id, sample["short_book_title"], int(sample["publication_date"]), sample["url"]])

(out / "validation_files.txt").write_text(f"validation/{book_id}.txt\n", encoding="utf-8")
print(f"saved {out / 'validation_sample.jsonl'}")
PY
```

The full PG-19 dataset is much larger than this repo needs. Keeping only `validation_sample.jsonl` is enough for the default evaluation.

### 4. Check the local format

Run this from the repository root:

```bash
python - <<'PY'
from pathlib import Path
import json

required = [
    "pythia-70m/config.json",
    "pythia-70m/tokenizer.json",
    "data/wikitext-103-raw-v1/dataset_dict.json",
    "data/wikitext-103-raw-v1/test/data-00000-of-00001.arrow",
    "data/pg19/validation_sample.jsonl",
]

for name in required:
    path = Path(name)
    print(f"{name}: {'ok' if path.exists() else 'missing'}")

sample_path = Path("data/pg19/validation_sample.jsonl")
if sample_path.exists():
    sample = json.loads(sample_path.read_text(encoding="utf-8").splitlines()[0])
    print("pg19 sample keys:", sorted(sample.keys()))
    print("pg19 sample id:", sample.get("_id"))
PY
```

## Quick start

Run the default evaluation:

```bash
python eval.py
```

The default configuration is:

- model path: `pythia-70m`
- data directory: `data`
- sequence length: `2048`
- prefill tokens: `1536`
- number of sequences per dataset: `4`
- SnapKV capacity: `256`
- SnapKV recent window: `64`
- SnapKV score mode: `recent`
- output file: `eval_results.json`

Equivalent explicit command:

```bash
python eval.py --seq-len 2048 --prefill-tokens 1536 --num-sequences 4 --snapkv-capacity 256 --snapkv-window 64 --snapkv-score recent
```

To try attention-based scoring:

```bash
python eval.py --snapkv-score attention --snapkv-pooling avgpool --snapkv-kernel 7
```

`recent` is the fastest mode and keeps the latest cache entries. `attention` uses attention scores for cache selection, which is closer to the original SnapKV idea but adds extra prefill overhead.

## Command line options

Some useful arguments in `eval.py`:

| Argument | Default | Description |
| --- | --- | --- |
| `--model-path` | `pythia-70m` | Local Hugging Face model directory |
| `--data-dir` | `data` | Local dataset directory |
| `--seq-len` | `2048` | Total tokens per evaluated sequence |
| `--prefill-tokens` | `1536` | Tokens used in the prefill stage |
| `--num-sequences` | `4` | Number of sampled sequences per dataset |
| `--snapkv-capacity` | `256` | Maximum retained KV cache length |
| `--snapkv-window` | `64` | Recent token window always kept by SnapKV |
| `--snapkv-score` | `recent` | Cache scoring mode: `recent`, `keynorm`, or `attention` |
| `--compress-interval` | `64` | Recompression interval during decode; `0` disables it |
| `--output-json` | `eval_results.json` | Where to save benchmark results |

## Benchmark report

The following numbers come from the checked-in `eval_results.json`. The run used `seq_len=2048`, `prefill_tokens=1536`, `num_sequences=4`, `snapkv_capacity=256`, `snapkv_window=64`, and `snapkv_score=recent`.

| Dataset | Method | PPL | TTFT(s) | TPOT(s) | Throughput(tok/s) | Total FLOPs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PG-19 | baseline | 60.41 | 0.0628 | 0.00476 | 820.79 | 891.83 GFLOPs |
| PG-19 | SnapKV | 73.91 | 0.0457 | 0.00426 | 921.44 | 854.07 GFLOPs |
| WikiText | baseline | 35.28 | 0.0515 | 0.00519 | 757.50 | 891.83 GFLOPs |
| WikiText | SnapKV | 48.71 | 0.0461 | 0.00453 | 867.00 | 854.07 GFLOPs |

In this run, SnapKV improves throughput on both datasets:

- PG-19: `820.79 tok/s` to `921.44 tok/s`, about `1.12x` faster.
- WikiText: `757.50 tok/s` to `867.00 tok/s`, about `1.14x` faster.
- TTFT drops by `27.2%` on PG-19 and `10.5%` on WikiText.
- TPOT drops by `10.5%` on PG-19 and `12.7%` on WikiText.
- Estimated total FLOPs decrease from `891.83 GFLOPs` to `854.07 GFLOPs`, about `4.2%`.

The trade-off is quality. Since SnapKV keeps only part of the KV cache, some context is discarded. PPL rises from `60.41` to `73.91` on PG-19, and from `35.28` to `48.71` on WikiText. With the current `capacity=256`, the setting is more speed-oriented than quality-oriented. Increasing `--snapkv-capacity` or using `--snapkv-score attention` should reduce the quality loss, but the runtime benefit will usually become smaller.

Overall, this implementation shows the main effect of KV cache compression: shorter cached context leads to lower attention cost during decoding, giving better latency and throughput without changing model weights.
