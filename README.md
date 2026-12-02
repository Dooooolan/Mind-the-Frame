# Mind the Frame: Evaluating and Improving Multi-View Spatial and Occlusion Reasoning in Vision-Language Models

Code, evaluation suite, and cached predictions for the DSAI4207 course project
**"Mind the Frame: Evaluating and Improving Multi-View Spatial and Occlusion
Reasoning in Vision-Language Models"**.

The benchmark contains 170 multiple-choice questions built from 31 ScanNet
scenes (217 rendered views), covering three tasks: world-frame direction
(`frame_shift`), cross-view occlusion attribution (`occlusion`), and object
affordance (`affordance`). Seven prompting conditions are compared: three
baselines (`single_view`, `direct_multi`, `cot`), the proposed
viewpoint-aware condition (`ours`), and three controlled ablations
(`ours_no_hint`, `ours_no_cot`, `ours_no_abstain`).

---

## 1. Directory Structure

```text
.
├── configs/                  # Experiment configurations (hyperparameters, paths)
│   ├── default.yaml          # All defaults; matches the shipped benchmark
│   ├── local.example.yaml    # Template for machine-specific overrides
│   ├── local.yaml            # Local overrides used for the reported runs
│   └── qwen2vl.yaml          # Minimal Qwen2-VL override
├── data/                     # Benchmark questions (JSONL) and build manifest
├── data_pipeline/            # Earliest stage: raw ScanNet download + preprocessing
│   └── scannet_tools/        #   download-scannet.py / prepare_data_inst.py / mv_split.py
├── results/                  # Cached model predictions (JSONL) and metrics
│   ├── predictions/          # One JSONL per condition (prompt + raw response)
│   └── metrics/              # metrics.json / metrics.csv / table.md
├── scripts/                  # Entry points
│   ├── build_benchmark.py    # Rebuild questions + images from raw ScanNet
│   ├── run_experiment.py     # Inference runner (resumable, per-condition JSONL)
│   ├── evaluate.py           # Metrics: accuracy, selective accuracy, CIs, McNemar
│   ├── verify.py             # Recompute gold answers from raw ScanNet + prompt audit
│   ├── check_data.py         # Inventory of a local ScanNet snapshot
│   ├── qwen_smoke_test.py    # One-image installation check for Qwen2-VL
│   ├── download_data.sh      # Download the rendered benchmark images
│   └── run_qwen2vl.*         # Shell wrappers (bash / cmd / PowerShell)
├── src/mvspatial/            # Source package (data, geometry, render, prompts, LLM, eval)
├── tests/                    # Unit tests (pytest)
├── requirements.txt          # Python package dependencies
└── README.md                 # This file
```

---

## 2. Environment Setup (How to Install Dependencies)

### Prerequisites

- Python >= 3.10
- For evaluation only: a CPU is enough (no GPU, no torch required at import
  time; `numpy`, `pyyaml`, `pillow`, `requests` suffice)
- For inference with Qwen2-VL-7B: an NVIDIA GPU with >= 24 GB VRAM and
  CUDA >= 12.1 is recommended (CPU inference is possible but very slow)

### Installation

```bash
pip install -r requirements.txt
```

---

## 3. Pretrained Models and APIs

This project uses open-source models and **requires no proprietary paid APIs**.

- **Model**: `Qwen/Qwen2-VL-7B-Instruct`
- **Source**: Hugging Face Hub or ModelScope
- **Download**: automatic via `transformers` when `llm.model` is the HF id, or
  point `llm.model` in `configs/local.yaml` to a local copy.

---

## 4. Data Access (How to Obtain Data)

### 4.1 Benchmark questions and images (needed for evaluation + inference)

- The 217 rendered dual-view images are bundled in `data/views/`, so a
  plain `git clone` already contains everything needed for evaluation and
  inference; no download step is required.
- The same images are also hosted on Hugging Face as an optional mirror:
  - Repository: <https://huggingface.co/datasets/Dooolan/DSAI4207_Project>
  - Archive: `scannet_images_170.tar.gz`
- To re-download and unpack them into `./data` (only needed if `data/views/`
  is missing):

  ```bash
  bash scripts/download_data.sh
  ```

### 4.2 Raw ScanNet (only needed to rebuild or verify the benchmark)

`build_benchmark.py` and `verify.py` require the raw ScanNet data, which is
license-gated:

1. Request access at <http://www.scan-net.org/> and download the v2 release
   (`data_pipeline/scannet_tools/download-scannet.py` automates this once you
   have agreed to the license).
   - Mirror actually used for this project: the ScanNet v2 data was obtained
     from the community mirror at <https://aistudio.baidu.com/datasetdetail/186113>
     (identical content; listed for convenient access, especially where the
     official server is slow). The official channel above remains the
     license-authoritative source.
2. Preprocess the labelled train/val scans into per-scene `*.pth` files with
   `coord` / `color` / `semantic_gt20` / `instance_gt` arrays using
   `data_pipeline/scannet_tools/prepare_data_inst.py` (adapted from the
   SparseConvNet ScanNet preparation script), then split them under
   `<pth_root>/train` and `<pth_root>/val` with
   `data_pipeline/scannet_tools/mv_split.py`.
3. Point `scannet_root` / `pth_root` in `configs/local.yaml` at your copy.

The shipped `data/` folder plus the hosted images are sufficient for all
evaluation and inference steps; raw ScanNet is only needed to regenerate or
independently re-verify the questions:

```bash
PYTHONPATH=src python3 scripts/build_benchmark.py --config configs/local.yaml
PYTHONPATH=src python3 scripts/verify.py --config configs/local.yaml
```

---

## 5. Reproduce the Main Results (CPU, No GPU Required)

All reported numbers are recomputed from the cached predictions:

```bash
PYTHONPATH=src python3 scripts/evaluate.py --config configs/local.yaml
```

This regenerates `results/metrics/table.md` (accuracy, abstention rate,
selective accuracy, bootstrap 95% CIs, and exact paired McNemar tests against
`ours`) and prints it. The evaluation is deterministic (fixed bootstrap seed).

---

## 6. Re-run the Experiments (Inference)

Inspect the exact prompts without calling any model (writes to
`results/dryrun/`):

```bash
PYTHONPATH=src python3 scripts/run_experiment.py --dry-run --limit 5
```

Full inference across all 7 conditions (170 x 7 = 1,190 calls). A GPU is
strongly recommended; on CPU use `device: cpu` + `dtype: float32` in
`configs/local.yaml` and expect minutes per question:

```bash
PYTHONPATH=src python3 scripts/run_experiment.py --config configs/local.yaml --fresh
PYTHONPATH=src python3 scripts/evaluate.py --config configs/local.yaml
```

Notes:

- `--fresh` **deletes** the cached predictions for the selected conditions
  before re-running; back up `results/predictions/` first if you want to keep
  the shipped outputs.
- Without `--fresh` the runner resumes: questions already present in a
  condition's JSONL are skipped.
- A text-only backend (e.g. Ollama) can be selected with
  `--backend ollama`; the model then receives the structured evidence instead
  of images.
