# scratch-hybrid-file-search

Zero-pretrained-weights local hybrid search engine (`bm25s` + SQLite FTS5 + TF-IDF SVD/LSA `128d` + from-scratch 2-layer InfoNCE Transformer Bi-Encoder `192d` + `sqlite-vec` asymmetric RRF) built as **Stage 3b** of a strictly self-built 6-repository local file-intelligence stack for a standalone native **Rust + Tauri v2 / Iced / egui** desktop application.

> **Zero Outsourced Neural Weights:** Public corpora (`corbt/enron-emails`, `docling-project/DocLayNet-v1.2`) provide raw training and evaluation text only. Zero pretrained embeddings or LLM weights (`fastembed`, `nomic`, `BGE`, `Qwen`, `Gemma`, `Llama`) are imported or downloaded anywhere in this repository.

---

## Measured Benchmark Results (60 Office Queries, 4-Core Laptop CPU)

Evaluated on the exact same **52-document (`154`-chunk) Enron + DocLayNet corpus** and **60 hand-written queries** (`exact_lexical` + `vague_semantic`) used in the pretrained baseline [`local-hybrid-file-search`](https://github.com/codexversailles/local-hybrid-file-search). All training pairs (`2,311` deduplicated self-supervised pairs across `1,710` passages) are streamed strictly from disjoint Enron offsets (`>=100`) and DocLayNet `train` pages with **zero overlap** against the eval corpus or queries.

![Zero-Weights Retrieval Accuracy and Latency](docs/charts/retrieval_accuracy_latency_v1.svg)

| Mode | Weights Source | Dim / Type | Recall@5 | MRR@10 | NDCG@10 | Vague R@5 | Exact R@5 | Gate Fast% | p50 (ms) | `.db` (KB) | Artifact (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25S (In-Memory NumPy)** | Zero neural | Lexical | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `100%` | `0.25` | — | `0.00` |
| **SQLite FTS5 BM25 Only** | Zero neural | Lexical | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `100%` | `0.78` | `824` | `0.00` |
| **SVD/LSA `128d` `int8` Dense Only** | Self-fit (`1.36 s`) | `128d int8` | `0.967` | `0.874` | `0.900` | `1.000` | `1.000` | `0%` | `0.65` | `440` | `6.10` |
| **SVD/LSA `128d` `int8` + FTS5 RRF** | Self-fit (`1.36 s`) | `128d int8` | `1.000` | `0.963` | `0.972` | `1.000` | `1.000` | `0%` | `1.59` | `440` | `6.10` |
| **SVD/LSA `128d` `int8` Cascaded Gate** | Self-fit (`1.36 s`) | `128d int8` | **`1.000`** | **`0.971`** | **`0.978`** | **`1.000`** | **`1.000`** | `67%` | **`1.12`** | **`440`** | `6.10` |
| **Scratch Bi-Enc `192d` ONNX FP32 Dense** | Scratch (`1.41M`, `412 s`) | `192d f32` | `0.500` | `0.342` | `0.427` | `0.400` | `0.500` | `0%` | `5.44` | `1,080` | `5.38` |
| **Scratch Bi-Enc `192d` ONNX INT8 Dense** | Scratch (`1.41M`, `412 s`) | `192d int8` | `0.500` | `0.344` | `0.431` | `0.400` | `0.500` | `0%` | `3.89` | `504` | `3.72` |
| **Scratch Bi-Enc `192d` INT8 + FTS5 RRF** | Scratch (`1.41M`) | `192d int8` | `0.950` | `0.803` | `0.852` | `0.900` | `1.000` | `0%` | `5.15` | `504` | `3.72` |
| **Scratch Bi-Enc `192d` INT8 Cascaded Gate** | Scratch (`1.41M`) | `192d int8` | **`0.967`** | **`0.908`** | **`0.931`** | `0.900` | `1.000` | `67%` | **`1.52`** | `504` | `3.72` |
| *`nomic-embed-text-v1.5-Q` Cascaded (Ref)* | *Pretrained (`local-hybrid-file-search`)* | *`256d int8`* | *`1.000`* | *`0.961`* | *`0.971`* | *`1.000`* | *`1.000`* | *`67%`* | *`1.86`* | *`564`* | *`~137`* |

### Honest Engineering Findings & Ablations

![Ablations, Loss Convergence, and Migration](docs/charts/ablations_and_migration_v1.svg)

1. **Statistical SVD/LSA (`128d int8`) is the clear zero-weights winner for local desktop search:** Fitting TF-IDF `(1,2)`-gram + TruncatedSVD on unlabeled domain text takes **`1.36 s`** on CPU, hits **`0.967` dense Recall@5** (`1.000` vague Recall@5), and when paired with SQLite FTS5 + BM25 Cascade Gate delivers **`1.000` Recall@5 / `0.971` MRR@10 at `1.12 ms` `p50` in a `440 KB` single `.db`** — matching the `~137 MB` pretrained `nomic-embed-text-v1.5-Q` baseline at `1.66x` lower latency and zero neural runtime overhead.
2. **Honest limit of a tiny `1.41M`-param from-scratch Transformer Bi-Encoder:** Trained from random weights + PPMI-SVD token init on `2,311` self-supervised pairs (`loss 2.881 -> 0.074` in `412 s` on 4 CPU cores), pure dense retrieval scores **`0.500` Recall@5** vs `0.983` for web-scale pretrained `nomic-embed-text-v1.5-Q`. Without billions of web pairs, a tiny scratch encoder lacks broad synonym priors (e.g., *"surgeon"* <-> *"orthopedic"*).
3. **Asymmetric RRF (`1.4 : 0.6`) + BM25 Cascade Gate recovers `+46.7` points R@5:** Equal `1.0 : 1.0` RRF lets noisy rank-1/2 scratch neural hits demote exact lexical matches (`0.740` MRR@10). Shifting to `1.4 : 0.6` boosts Bi-Encoder Hybrid MRR@10 by **`+7.3` points** (`0.813`, `0.950` R@5), and the BM25 Cascade Gate lifts it to **`0.967` R@5 / `0.908` MRR@10 at `1.52 ms` `p50`**.
4. **BM25 hard-negative trade-off:** Adding `2` BM25 semi-hard negatives (`Jaccard <= 0.55`) improved **vague semantic dense Recall@5 (`0.300 -> 0.400`, `+10` pts)** by separating lookalike lexical distractors, while lowering exact-keyword dense recall (`0.600 -> 0.500` overall) under a small `2,311`-pair training budget.
5. **Exact `tract-onnx` Parity & Live SQLite Migration:** Exporting the static-bucket (`128` tokens, `LayerNorm` + `GELU(tanh)`, explicit matmul attention, pure opset-17 L2 norm) encoder yields **`6.52e-8` max abs error (`1.000000` cosine)** in FP32 ONNX (`5.38 MB`) and **`0.99990` mean cosine** in INT8 ONNX (`3.72 MB`, `1.4x` faster). Migrating an active SQLite `.db` from `SVD 128d float32` -> `Bi-Encoder 192d int8` shrunk disk usage **`824 KB -> 504 KB` (`-38.8%`) in `422.6 ms`** with zero document re-ingestion.
6. **Dataset Caveat:** Because the 52-doc eval corpus has distinctive office terms and sanitized heading-aware chunks, lexical BM25 (`BM25S` / `FTS5`) achieves `1.000` Recall@5 on its own. Evaluating **Dense Only** isolates true semantic capacity; in production desktop folders with larger synonym drift, pairing FTS5 with `SVD/LSA 128d` (fast tier) or `Bi-Encoder 192d` (neural tier) provides zero-weight semantic recall.

---

## Full 6-Stage Zero-Weights Roadmap

| Stage | Repository | Role in Standalone Rust App | Status | GitHub / Result |
| :---: | :--- | :--- | :--- | :--- |
| **1** | [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab) | **Clean** — SHA-256 + MinHash LSH / Ensemble + SpotSigs template guard | **Done & Pushed** | `100.00%` accuracy (`3,500/3,500` pairs, `0.00%` template FP), `0 MB` weights |
| **2** | [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger) | **Prep & Shared Tokenizer** — Rust-safe cleaners + `4,096`-vocab `uint16` BPE | **Done & Pushed** | `21 passed`; `90.5%` Enron token reduction; exports shared `vocab.json` + `merges.txt` |
| **3a** | [`local-hybrid-file-search`](https://github.com/codexversailles/local-hybrid-file-search) *(Baseline)* | Pretrained reference (`nomic-embed-text-v1.5-Q` INT8 ONNX + SQLite FTS5 + `sqlite-vec`) | **Done & Pushed** | `12 passed`; `1.000` Hybrid R@5, `1.86 ms` gated `p50`, `564 KB` `256d int8` DB |
| **3b** | **`scratch-hybrid-file-search`** *(This Repo)* | **Find (Zero Weights)** — `bm25s` + FTS5 + `128d` SVD/LSA + `192d` scratch InfoNCE Bi-Encoder | **Done & Benchmarked** | `7 passed`; `1.000` SVD Cascaded R@5 (`1.12 ms`, `440 KB` DB); `0.967` Bi-Enc Cascaded R@5 (`3.72 MB` INT8 ONNX) |
| **4b** | `tiny-doc-router-scratch` *(Next)* | **Sort (Zero Weights)** — Word+Char TF-IDF + scratch `4`-layer layout Encoder + deterministic regex ISO dates + CSV dry-run | **Next Up** | Reuses `route_plan.schema.json`, OS path guards, date anchors + `Windows.Media.Ocr` in Rust (`0 MB`) |
| **5** | `mini-file-action-lm` | **Command Brain (Zero Weights)** — `~5M–6.5M` scratch RoPE/RMSNorm/SwiGLU Decoder + byte-walk JSON FSM logit mask | **Planned** | Maps NL file commands to strict JSON tool calls via `.safetensors` (`candle-core`) |
| **6** | `mcp-sandboxed-file-janitor` | **Capstone Safety Layer** — Composes Stages 1–5 + Read/Plan/Execute split + SQLite Undo Journal + red-team | **Planned** | MCP Python SDK `v2.4.1` (`MCPServer`) + Windows NTFS guards + prompt-injection suite |
| **App** | Standalone Rust Desktop App | **Final Binary** — Compiles all JSON/SQL/BPE/ONNX/safetensors contracts natively | **Final Target** | **Rust + Tauri v2** (or `Iced` / `egui`), `rusqlite`, `sqlite-vec`, `tract-onnx`, `candle-core`, `notify`, `blake3` |

See [`docs/ROADMAP_AND_HANDOFF.md`](docs/ROADMAP_AND_HANDOFF.md) for the complete multi-repo engineering ledger and risk mitigations.

---

## Repository Layout & Rust Contract Handoff

```text
scratch-hybrid-file-search/
├── contracts/
│   ├── vocab.json            # Shared 4,096-vocab uint16 byte-level BPE (Stage 2)
│   ├── merges.txt            # 3,832 BPE merge rules (Stage 2)
│   ├── schema.sql            # Single-file SQLite WAL schema (documents + chunks + FTS5 + vec0)
│   ├── rrf_config.json       # Asymmetric RRF (1.4 : 0.6), BM25 cascade gate, SVD & Bi-Encoder spec
│   └── eval_queries.jsonl    # 60 evaluation queries (exact lexical + vague semantic)
├── src/scratch_search/
│   ├── tokenizer.py          # SharedTokenizer (uint16 BPE + head+tail 128-token windowing)
│   ├── chunker.py            # Office text sanitizer + heading-aware chunking with BPE token counts
│   ├── models_svd.py         # Vector Stage A: TF-IDF (1,2)-gram + TruncatedSVD 128d (.safetensors + JSON vocab)
│   ├── models_biencoder.py   # Vector Stage B: tract-friendly 2-layer Bi-Encoder (192d, ONNX FP32/INT8 & .safetensors)
│   ├── index_sqlite.py       # BM25SIndex + HybridSQLiteIndex (FTS5 + dynamic vec0 + cascade gate + migration)
│   └── rrf.py                # Document-deduplicated weighted Reciprocal Rank Fusion
├── eval/
│   ├── corpus_builder.py     # 52-doc eval loader + zero-overlap Enron/DocLayNet self-supervised pair builder
│   ├── run_eval.py           # Full training, ablations, ONNX parity, migration & 60-query benchmark
│   └── results/benchmark_summary.json
├── docs/
│   ├── charts/               # Editorial monochrome SVGs (*_v1.svg)
│   └── ROADMAP_AND_HANDOFF.md
└── tests/                    # 7 offline unit & contract parity tests
```

### Rust Integration Map (`Cargo.toml` Targets)
- **Storage + Hybrid Search:** `rusqlite = "0.44.0"` + `sqlite-vec = "0.1.9"` loading `contracts/schema.sql` and `contracts/rrf_config.json`.
- **Zero-Neural Fast Tier (`SVD/LSA 128d`):** Load `svd_projector.safetensors` (`idf`, `components`) + `svd_vocab.json` for `<0.1 ms` pure-Rust sparse-to-dense projection.
- **Neural Tier (`Scratch Bi-Encoder 192d`):** Load `biencoder_fp32.onnx` / `biencoder_int8.onnx` directly via `tract-onnx = "0.23.12"` (static `[batch, 128]` input, `LayerNorm + GELU(tanh)`, zero RoPE/dynamic-shape ops) or `biencoder.safetensors` via `candle-core = "0.11.1"`.

---

## Setup & Reproduction

Requires Python `3.11–3.13` (tested on Python `3.13.7` Windows x64).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Compile check + offline tests (7 passed)
.\.venv\Scripts\python.exe -m compileall -q src eval tests
.\.venv\Scripts\python.exe -m pytest -v

# Run full benchmark (6-epoch scratch training + hard-neg ablation + 60-query eval)
.\.venv\Scripts\python.exe -m eval.run_eval --epochs 6 --max-pairs 2311

# Fast re-eval using already-exported artifacts
.\.venv\Scripts\python.exe -m eval.run_eval --skip-train
```
