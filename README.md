# scratch-hybrid-file-search

I built a fast, **100% offline local file search engine from scratch** with zero downloaded AI models, zero internet calls, and everything stored in **one single SQLite database file**.

I got tired of watching built-in OS search spin up my laptop fan for thirty seconds just to tell me `invoice.pdf` does not exist while I am staring directly at `invoice.pdf` on my desktop. Half the time I do not remember the filename anyway; I am typing vague guilt-ridden memories like *"that delayed vendor bill during the audit"* and hoping my machine knows what I meant.

So I paired instant SQLite keyword search with two meaning-search engines I built myself (a fast math-only SVD projector and a tiny neural bi-encoder trained from scratch). This is **Part 3** of a 6-part self-built toolkit powering my standalone Rust desktop app.

---

## How well it works (60 real office search queries, laptop CPU)

I tested every mode on the exact same **52 emails and PDFs (`154` searchable sections)** and **60 search queries** (a mix of exact keywords and vague descriptions) from my earlier pre-built model baseline [`local-hybrid-file-search`](https://github.com/codexversailles/local-hybrid-file-search). Every model here was trained strictly on separate documents with zero test overlap.

![Offline File Search Accuracy and Speed](docs/charts/retrieval_accuracy_latency_v2.svg)

| Search mode (zero downloaded AI) | Found in Top 5 | Ranked near #1 | Vague queries (Top 5) | Typical speed | Index size | Model size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fast Keyword Search (RAM)** | `100%` | `100%` | `100%` | `0.25 ms` | - | `0 MB` |
| **SQLite Keyword Search** | `100%` | `100%` | `100%` | `0.78 ms` | `824 KB` | `0 MB` |
| **Math Meaning Search Only** *(no neural net)* | `96.7%` | `87.4%` | `100%` | `0.65 ms` | `440 KB` | `6.1 MB` |
| **Keywords + Math Smart Search** *(best zero-AI pick)* | **`100%`** | **`97.1%`** | **`100%`** | **`1.12 ms`** | **`440 KB`** | `6.1 MB` |
| **Tiny Self-Trained Neural Search Only** | `50.0%` | `34.4%` | `40.0%` | `3.89 ms` | `504 KB` | `3.7 MB` |
| **Keywords + Tiny Neural Smart Search** | **`96.7%`** | **`90.8%`** | `90.0%` | **`1.52 ms`** | `504 KB` | `3.7 MB` |
| *Pre-Built AI Baseline (`local-hybrid-file-search`)* | *`100%`* | *`96.1%`* | *`100%`* | *`1.86 ms`* | *`564 KB`* | *`~137 MB`* |

---

## What I learned (honest trade-offs)

![Keyword-First Blending and Live Index Upgrade](docs/charts/ablations_and_migration_v2.svg)

1. **You do not need a heavy neural network for great local file search:** My simple math-based meaning search fits in **`1.36 seconds`** on a laptop CPU, finds `96.7%` of files on its own, and when paired with SQLite keywords hits **`100%` Top-5 accuracy in `1.12 ms`** inside a **`440 KB`** database, matching a `137 MB` downloaded AI model while running faster.
2. **Being honest about a tiny self-trained neural network:** My tiny neural search model (`1.4M` weights, `3.7 MB`) trained from scratch on `2,311` document pairs only hits `50.0%` solo because it has not read half the internet to memorize every English synonym.
3. **Putting keywords first fixes almost all of that gap:** Blending `70%` keywords + `30%` meaning (instead of `50/50`) and skipping vector lookup whenever keywords already have an obvious winner lifts my tiny neural search from **`50.0%` → `96.7%`** at **`1.52 ms`** typical speed. Letting SQLite do the obvious work saves the neural net from overthinking exact part numbers.
4. **Swapping search engines later is painless:** Upgrading an existing SQLite index from math vectors to compressed neural vectors shrank the database from **`824 KB → 504 KB` (`-39%`) in `0.42 seconds`** without re-reading the original files.

---

## Where this fits in my 6-part stack

| Part | Project | Job in my standalone Rust desktop app | Status |
| :---: | :--- | :--- | :---: |
| **1** | [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab) | Find exact and near-duplicate files (`100%` test score) | Done |
| **2** | [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger) | Clean messy text and share the `4,096`-token vocabulary | Done |
| **3** | **[`scratch-hybrid-file-search`](https://github.com/codexversailles/scratch-hybrid-file-search)** *(this repo)* | Fast offline search combining keywords and meaning | **Done** |
| **4** | [`tiny-doc-router-scratch`](https://github.com/codexversailles/tiny-doc-router-scratch) | Sort, date, and safely rename files offline | Done |
| **5** | `mini-file-action-lm` *(Private)* | Tiny self-built command model turning plain requests into safe JSON plans | Done |
| **6** | `mcp-sandboxed-file-janitor` *(Private)* | Sandboxed runner with confirmation, quarantine, and one-command undo | Done |

See [`docs/ROADMAP_AND_HANDOFF.md`](docs/ROADMAP_AND_HANDOFF.md) for the complete multi-repo plan.

---

## Run it yourself (Windows PowerShell)

Requires Python `3.11-3.13`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Run all 7 offline checks
.\.venv\Scripts\python.exe -m pytest -v

# Run full 60-query benchmark (trains models from scratch on CPU)
.\.venv\Scripts\python.exe -m eval.run_eval --epochs 6 --max-pairs 2311

# Fast re-check using already-exported models
.\.venv\Scripts\python.exe -m eval.run_eval --skip-train
```

<details>
<summary><strong>Under the hood and tech specs (for Rust integration)</strong></summary>

- **Storage:** Single SQLite WAL `.db` using `contracts/schema.sql` (`documents`, `chunks`, `FTS5`, and `sqlite-vec` `vec0` float/int8 vectors) + `contracts/rrf_config.json` (weighted RRF `1.4 : 0.6` + BM25 cascade gate).
- **Math Meaning Tier (`6.10 MB`):** Word `(1,2)` TF-IDF + TruncatedSVD `128d` exported to `svd_projector.safetensors` + `svd_vocab.json` for sub-millisecond pure-Rust lookup.
- **Tiny Neural Tier (`3.72 MB` INT8 / `5.38 MB` FP32):** 2-layer scratch InfoNCE Bi-Encoder (`1.41M` params, `d=192`, `LayerNorm + GELU(tanh)`, static `128`-token head+tail window, PPMI-SVD init, `bm25s` semi-hard negatives) using Part 2's shared `4,096`-vocab `uint16` BPE; exported to ONNX opset 17 (`6.52e-8` FP32 parity, `0.99990` INT8 cosine) for Rust `tract-onnx = "0.23.12"` or `candle-core = "0.11.1"` paired with `rusqlite = "0.44.0"` + `sqlite-vec = "0.1.9"`.

</details>
