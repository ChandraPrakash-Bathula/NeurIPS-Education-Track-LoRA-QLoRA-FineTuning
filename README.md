# Interactive Fine-Tuning: Full Fine-Tuning, LoRA, and QLoRA

**Accepted at NeurIPS 2026, Education Track.**

[OpenReview](https://openreview.net/forum?id=doKkjRT1wm) ·
[NeurIPS virtual page](https://neurips.cc/virtual/2026/loc/sydney/180242) ·
[Live laboratory](https://huggingface.co/spaces/ChandraPrakashBathula/finetuning-laboratory) ·
[Models and artifacts](https://huggingface.co/ChandraPrakashBathula/wikisql-qwen7b-finetuning-lab)

An interactive four-part lesson based on eleven fine-tuning experiments with
`Qwen/Qwen2.5-7B-Instruct` on WikiSQL. It compares full fine-tuning, LoRA, and
QLoRA across execution accuracy, GPU memory, training time, trainable parameters,
checkpoint size, and adapter rank.

The published laboratory runs entirely from recorded experiment artifacts and
does not require a GPU. An optional CUDA inference service is included for
developers who want to extend it with newly generated responses.

## Run locally

Requirements: Node.js and npm.

```bash
cd frontend
npm install
npm run dev
```

For a production build:

```bash
cd frontend
npm run build
```

## Lesson structure

1. **Why fine-tune?** Introduces task adaptation and the measured cost of full
   fine-tuning: 76.4 GB peak allocated GPU memory and a 15.24 GB checkpoint.
2. **LoRA.** Covers PEFT families, walks through `Delta W = BA` on a real
   `q_proj`, and explores rank, parameter counts, accuracy, and checkpoint size.
3. **QLoRA.** Introduces low-bit quantization, NF4, memory arithmetic, and the
   effect of serving a QLoRA adapter on a different base precision.
4. **Playground.** Replays training curves, compares variants, runs paired
   statistical analyses, and explores all 1,000 held-out SQL examples.

The included notebook, `notebooks/mini_lab.ipynb`, reproduces a smaller LoRA
experiment with `Qwen2.5-0.5B-Instruct` and is designed for a free Colab T4.

## Evidence and provenance

Every displayed value is labelled by provenance:

| Label | Meaning |
|---|---|
| `measured` | Read from a recorded experiment artifact |
| `calculated` | Derived from model configuration or recorded values |
| `estimated` | Computed from a recorded value and a stated assumption |
| `recorded` | Stored output from a model probe run |

The raw experiment registry is stored in `data/registry.json`. The application
uses `frontend/public/registry.json`, whose SQL metrics are synchronized with the
per-question probe runs so that displayed accuracies and paired tests use the same
evaluation pass. The original in-training evaluation remains available under
`evaluation_at_training`.

## Experimental scope

The findings are specific to:

- `Qwen/Qwen2.5-7B-Instruct`;
- WikiSQL;
- one seed (42) per variant;
- approximately 56,000 training examples;
- one learning rate per method (`1e-5` for full fine-tuning and `2e-4` for
  LoRA/QLoRA); and
- 1,000 shared held-out questions.

Because the learning rate differs by method and each variant has only one seed,
the results do not establish that one fine-tuning method is generally more
accurate than another. The statistical tests quantify uncertainty over the shared
evaluation questions; they do not capture variation from retraining.

## Main findings

### Accuracy and storage

Execution accuracy ranges from 75.4% to 78.3%. In these runs, all ten adapters
score above the full fine-tuned model. Averaged per question across the adapters,
the observed difference is +2.0 percentage points (paired sign-flip permutation
test, `p = 0.013`; 95% bootstrap interval: +0.4 to +3.6 points).

Checkpoint sizes differ by as much as 707x, and trainable parameter counts differ
by as much as 3,018x. These are measured properties of the trained variants, not
estimates of general performance.

### Paired comparisons

All variants answer the same 1,000 questions, so the analysis preserves pairing.
`scripts/paired_stats.py` computes McNemar's exact test, paired bootstrap
intervals, paired sign-flip permutation tests, Cochran's Q, and Holm-adjusted
pairwise p-values from `frontend/public/probes`.

Six of 55 pairwise comparisons have an unadjusted McNemar `p < 0.05`, but none
remain significant after Holm correction. Across ranks, Cochran's Q detects no
rank effect in this sample (`p = 0.46` for LoRA and `p = 0.14` for QLoRA). These
results indicate that the experiment did not detect a rank effect; they do not
prove that the ranks are equivalent.

### Evaluation pass

The per-question probe runs regenerate outputs after loading the saved
checkpoints. Their accuracies differ from the aggregate evaluation performed
during training by at most 0.4 percentage points. The probe results are canonical
for the application, paper, and paired analyses because they retain the outcome
for every question.

### QLoRA serving precision

QLoRA was trained against a 4-bit NF4 base. Serving the same adapters on a bf16
base changes their predictions: across the five ranks, accuracy is 1.0 percentage
point lower on average in the bf16 probe run (paired sign-flip permutation test,
`p = 0.009`). The backend therefore assigns LoRA adapters to a bf16 base and QLoRA
adapters to a 4-bit base.

### SQL execution versus exact match

Different SQL strings can return the same result. Among the 1,000 held-out
questions:

- 635 produce identical SQL across all eleven variants;
- 263 split the variants into correct and incorrect groups;
- 48 produce different SQL while all eleven variants are execution-correct;
- 54 produce different SQL while all eleven variants are execution-incorrect;
  and
- 109 are missed by all eleven variants when identical-SQL cases are also counted.

Question 603 is a representative example: the variants produce four distinct
`COUNT(colN)` queries that differ from the reference SQL but return the correct
result.

## Reproduce the derived artifacts

```bash
python3 scripts/fetch_artifacts.py
python3 scripts/build_probes.py <export-dir> <4bit-dir>
python3 scripts/check_disagreement.py
python3 scripts/paired_stats.py
python3 scripts/paired_figure.py
```

- `fetch_artifacts.py` downloads the registry and figures from the Hugging Face
  artifact repository.
- `build_probes.py` converts the exported probe runs into a shared question file
  and compact per-variant files, validates their aggregates, and refreshes the
  frontend registry.
- `check_disagreement.py` identifies teaching examples in which the generated SQL
  strings disagree.
- `paired_stats.py` regenerates the paired statistical analysis.
- `paired_figure.py` regenerates the paired-accuracy figure.

To refresh only the application registry, run:

```bash
python3 scripts/registry_from_probes.py
```

This command does not modify the raw `data/registry.json` artifact.

## Deploy to Hugging Face Spaces

A write-scoped `HF_TOKEN` is required.

### Static deployment

The static deployment contains the complete lesson, all comparisons, and all
1,000 recorded questions. It runs on free CPU Basic hardware.

```bash
HF_TOKEN=hf_xxx python3 scripts/deploy_space.py static <user>/<space-name>
```

### Docker deployment

The Docker deployment serves the built frontend and FastAPI service from one
origin. It also reports model-loading state through `/api/health`.

```bash
HF_TOKEN=hf_xxx python3 scripts/deploy_space.py docker <user>/<space-name>
```

GPU requirements depend on the loaded variants:

| Configuration | Variants | Minimum GPU memory |
|---|---|---:|
| `LOAD_BASES=qlora` | Five QLoRA adapters | 16 GB |
| `LOAD_BASES=both` | LoRA and QLoRA adapters | 24 GB |
| `LOAD_BASES=both`, `LOAD_FULL_FT=1` | All eleven variants | 48 GB |

Free CPU hardware can serve the complete recorded laboratory but cannot perform
7B-model inference. `/api/health` reports `cold`, `loading`, `ready`, `error`, or
`no_gpu` so clients can display the service state without blocking.

## Design and implementation notes

- **Matrix geometry:** Diagram dimensions come from the Qwen2.5 configuration:
  hidden size 3,584, 28 layers, and grouped-query attention with 512-output
  `k_proj` and `v_proj` matrices. The resulting counts reproduce the registry
  exactly (`r=4`: 2,523,136; `r=64`: 40,370,176 trainable parameters).
- **Units:** Resource values use the registry's decimal GB and MB units. For
  example, 76.4 GB is not relabelled as 71.2 GiB.
- **Training curves:** Loss uses a logarithmic axis. Recorded spikes, including
  the QLoRA `r=64` value of 5.28 at step 3,025, are preserved rather than smoothed.
- **SQL comparison:** SQL keywords are compared case-insensitively, while string
  literals remain case-sensitive.
- **Visual encoding:** Method determines hue and rank determines lightness, so
  filtering variants does not change their assigned colors.

## Optional live inference

The published interface intentionally uses recorded outputs so the complete lesson
works without specialized hardware. `backend/app.py` provides an experimental
FastAPI service for developers who want to add newly generated responses.

```bash
pip install -r backend/requirements.txt
uvicorn backend.app:app --port 8000
```

The service exposes:

```text
GET  /api/health
GET  /api/registry
GET  /api/examples
POST /api/run
```

Use `LOAD_BASES=qlora` on a 16 GB CUDA GPU or the default `LOAD_BASES=both` on a
GPU with at least 24 GB. Set `LOAD_FULL_FT=1` only when sufficient additional GPU
memory is available. The service keeps base models loaded and switches adapters
without reloading the full model for every request.

The current frontend reports backend health but uses the recorded probe outputs.
An application that needs new live generations can connect a frontend control to
`POST /api/run` after validating the service on its target CUDA environment.
