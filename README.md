# scratch-hybrid-file-search

Zero-pretrained-weights local hybrid search engine (`bm25s` + SQLite FTS5 + TF-IDF SVD/LSA `128d` + from-scratch 2-layer InfoNCE Transformer Bi-Encoder `192d` + `sqlite-vec` asymmetric RRF) built as **Stage 3b** of a strictly self-built 6-repository local file-intelligence stack for a standalone native **Rust + Tauri v2 / Iced / egui** desktop application.

> **Zero Outsourced Neural Weights:** Public datasets (`corbt/enron-emails`, `docling-project/DocLayNet-v1.2`) are used strictly as raw training and evaluation text. Zero pretrained embeddings or LLM weights (`fastembed`, `nomic`, `BGE`, `Qwen`, `Gemma`, `Llama`) are downloaded or imported anywhere in this repository.

---

## Current Project Stage & Full 6-Stage Roadmap

This repository currently sits at the **Stage 3b — Implementation Complete, Benchmark Queued** checkpoint. All source modules, contracts, export pipelines, and offline unit tests are compiled and passing; the full CPU neural training + 60-query benchmark run is staged to execute next.

| Stage | Repository | Role in Rust Desktop App | Current Status | GitHub / Result |
| :---: | :--- | :--- | :--- | :--- |
| **1** | [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab) | **Clean** — SHA-256 + MinHash LSH / Ensemble + SpotSigs template-sibling guard | **Done & Pushed** | `100.00%` accuracy (`3,500/3,500` pairs, `0.00%` template FP), `0 MB` weights |
| **2** | [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger) | **Prep & Shared Tokenizer** — Rust-safe text cleaners + `4,096`-vocab `uint16` byte-level BPE | **Done & Pushed** | `21 passed`; `90.5%` Enron token reduction; exports shared `vocab.json` + `merges.txt` |
| **3a** | [`local-hybrid-file-search`](https://github.com/codexversailles/local-hybrid-file-search) *(Pretrained Baseline)* | Reference pretrained comparison (`nomic-embed-text-v1.5-Q` INT8 ONNX + SQLite FTS5 + `sqlite-vec`) | **Done & Pushed** | `12 passed`; `1.000` Hybrid R@5, `1.86 ms` BM25-gated `p50`, `564 KB` `256d int8` DB |
| **3b** | **`scratch-hybrid-file-search`** *(Current Repo)* | **Find (Zero Weights)** — `bm25s` + FTS5 + `128d` SVD/LSA + `192d` scratch InfoNCE Bi-Encoder | **In Progress (Code & Tests Done)** | `7/7` offline tests passing; `2,311` self-supervised pairs cached; full CPU eval + SVG charts next |
| **4b** | `tiny-doc-router-scratch` *(Next)* | **Sort (Zero Weights)** — Word+Char TF-IDF baseline + scratch `4`-layer layout-aware Encoder + deterministic regex ISO dates + dry-run CSV diff | **Up Next** | Reuses `route_plan.schema.json`, OS path guards, and date anchors; pairs with Windows native `Windows.Media.Ocr` in Rust (`0 MB`) |
| **5** | `mini-file-action-lm` | **Command Brain (Zero Weights)** — `~5M–6.5M` param scratch RoPE/RMSNorm/SwiGLU Decoder + byte-walk multi-token JSON FSM logit mask + abstention gate | **Planned** | Maps natural-language file commands to `search_files`, `propose_move`, `flag_dups`, `ask_user`, `cannot_answer` via `.safetensors` (`candle`) |
| **6** | `mcp-sandboxed-file-janitor` | **Safe Execution Capstone** — Composes Stages 1–5 + Read/Plan/Execute split + Windows NTFS path guards + SQLite Undo Journal + prompt-injection red-team | **Planned** | Uses MCP Python SDK `v2.4.1` (`MCPServer`) and mirrors to Rust (`rusqlite` + `rmcp`) |
| **App** | Standalone Rust Desktop App | **Final Integration** — Compiles all JSON/SQL/BPE/ONNX/safetensors contracts natively | **Final Target** | **Rust + Tauri v2** (or `Iced` / `egui`), `rusqlite`, `sqlite-vec`, `tract-onnx`, `candle-core`, `notify`, `blake3` |

For the full compiled engineering roadmap, live ecosystem version checks, risk audit, and git commit ledger across all repositories, see [`docs/ROADMAP_AND_HANDOFF.md`](docs/ROADMAP_AND_HANDOFF.md).

---

## What Is Built in This Repository (`Stage 3b`)

```text
scratch-hybrid-file-search/
├── contracts/
│   ├── vocab.json            # Shared 4,096-vocab uint16 byte-level BPE (from Stage 2)
│   ├── merges.txt            # 3,832 BPE merge rules (from Stage 2)
│   ├── schema.sql            # Single-file SQLite WAL schema (documents + chunks + FTS5 + vec0)
│   ├── rrf_config.json       # Asymmetric RRF (1.4 : 0.6), BM25 cascade gate, SVD & Bi-Encoder spec
│   └── eval_queries.jsonl    # 60 evaluation queries (exact lexical + vague semantic)
├── src/scratch_search/
│   ├── tokenizer.py          # SharedTokenizer (uint16 BPE + head+tail 128-token windowing)
│   ├── chunker.py            # Office text sanitizer + heading-aware chunking with exact BPE counts
│   ├── models_svd.py         # Vector Stage A: TF-IDF (1,2)-gram + TruncatedSVD 128d + pure-NumPy/.safetensors export
│   ├── models_biencoder.py   # Vector Stage B: tract-friendly 2-layer Bi-Encoder (192d, LayerNorm, GELU, PPMI-SVD init, BM25 hard negatives, ONNX FP32/INT8 & .safetensors)
│   ├── index_sqlite.py       # BM25SIndex + HybridSQLiteIndex (FTS5 + dynamic vec0 + cascade gate + model-swap migration)
│   └── rrf.py                # Document-deduplicated weighted Reciprocal Rank Fusion
├── eval/
│   ├── corpus_builder.py     # 52-doc eval loader + zero-overlap self-supervised Enron/DocLayNet pair builder
│   └── run_eval.py           # Full retrieval benchmark, hard-negative & RRF ablations, ONNX parity, SVD->Bi-Encoder migration
├── docs/
│   └── ROADMAP_AND_HANDOFF.md # Compiled multi-repo progress, risk audit, and upcoming stages
└── tests/                    # 7 offline unit & contract parity tests (100% passing)
```

### Key Architectural Choices

1. **`tract-onnx`-Safe Encoder Architecture:** Uses static-bucket (`128` tokens) `LayerNorm` + `GELU(tanh)` + learned positional embeddings + explicit matmul attention + pure opset-17 L2 normalization (`torch.onnx.export(..., opset_version=17, dynamo=False)`), verified against `onnxruntime` so it loads directly in Rust `tract-onnx = "0.23.12"` on Windows without needing Linux-only NNEF CLI tools.
2. **Zero-Neural-Net Statistical Mode (`SVD/LSA 128d`):** Exports `svd_projector.safetensors` + `svd_vocab.json` and runs inference via sparse TF-IDF projection in pure NumPy (exact mirror for sub-millisecond pure-Rust lookup).
3. **Asymmetric RRF (`1.4 : 0.6`) + BM25 Cascade Gate:** Protects high-confidence lexical hits from smaller scratch-encoder rank noise while retaining semantic fallback for vague queries.
4. **PPMI-SVD Token Initialization + BM25 Hard Negatives:** Initializes the `4096 x 192` token embedding table from an in-domain BPE co-occurrence PPMI-SVD (100% from scratch) and mines semi-hard negatives with `bm25s` (`Jaccard <= 0.55`) to sharpen contrastive margins on modest CPU budgets.

---

## Next Steps to Complete Stage 3b

1. **Run the full 60-query CPU benchmark** (training data is already cached locally, ~1.5–4.5 min on a 4-core laptop CPU):
   ```powershell
   # Fast run (single Bi-Encoder training + SVD + FTS5 + BM25S + ONNX parity + migration)
   .\.venv\Scripts\python.exe -m eval.run_eval --epochs 6 --max-pairs 2311 --no-hard-neg-ablation

   # Full run including in-batch-only vs BM25 hard-negative ablation
   .\.venv\Scripts\python.exe -m eval.run_eval --epochs 6 --max-pairs 2311
   ```
2. **Publish benchmark numbers & monochrome editorial SVG charts** comparing `BM25S`, `SQLite FTS5`, `SVD/LSA 128d`, `Scratch Bi-Encoder 192d (ONNX FP32/INT8)`, `Asymmetric RRF`, `Cascaded Gate`, and the pretrained baseline from [`local-hybrid-file-search`](https://github.com/codexversailles/local-hybrid-file-search).
3. **Proceed to Stage 4b (`tiny-doc-router-scratch`)** once Stage 3b metrics are locked in.

---

## Setup & Verification

Requires Python `3.11–3.13` (tested on Python `3.13.7` Windows x64).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Bytecode compile check + offline unit & contract suite
.\.venv\Scripts\python.exe -m compileall -q src eval tests
.\.venv\Scripts\python.exe -m pytest -v
```

### Verified Offline Test Coverage (`7 passed`)
- `test_shared_tokenizer_uint16_roundtrip_and_specials` — lossless `4,096`-vocab `uint16` BPE round-trip and special token IDs (`<|pad|>`, `<|doc|>`, `<|query|>`).
- `test_shared_tokenizer_head_tail_window_preserves_end_of_document` — preserves document header and footer spans inside static `128`-token windows.
- `test_sanitizer_and_heading_chunker_with_shared_token_counts` — MIME/hyphen cleanup, heading hierarchy tracking, and exact BPE `token_count`.
- `test_svd_lsa_fit_save_load_numpy_parity_and_int8_bounds` — `.safetensors`/`.npz` pure-NumPy inference parity (`<1e-5`) and `int8` bounds.
- `test_biencoder_train_length_invariance_and_onnx_safetensors_parity` — dynamic training length (`24`) vs static ONNX length (`64`) invariance (`<1e-5`), PPMI-SVD init, BM25 hard negatives, `.safetensors` parity, and ONNX FP32/INT8 `onnxruntime` verification.
- `test_asymmetric_rrf_prioritizes_lexical_anchor_when_dense_is_noisy` — verifies `1.4 : 0.6` RRF protection.
- `test_bm25s_sqlite_hybrid_cascade_and_dim_migration` — `BM25SIndex`, `HybridSQLiteIndex` (`contracts/schema.sql`), BM25 cascade gate, and live `32d float32 -> 16d int8` `vec0` migration.
