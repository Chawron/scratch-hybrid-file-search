# Zero-Weights Local File Intelligence Stack — Compiled Roadmap & Stage Handoff

Last Updated: `2026-12-28`  
GitHub Namespace: `https://github.com/codexversailles`

---

## 1. End Goal & Architectural Rules

1. **Standalone Native Rust Desktop Application:**
   - Every Python laboratory in this 6-stage stack exports portable contracts (`JSON`, `SQL`, `merges.txt`, `.onnx`, `.safetensors`) designed to compile directly into our own standalone local file-deduplication, hybrid-search, and sorting desktop app built with **Rust + Tauri v2 (`2.13.1`)** (or pure-Rust **`Iced 0.14.0`** / **`egui` `eframe 0.38.1`**).
2. **Zero Outsourced Neural Weights (Core 6-Repo Stack):**
   - Public corpora (`JimmyParker-Verycore/near-duplicate-text-benchmark`, `corbt/enron-emails`, `docling-project/DocLayNet-v1.2`, `HAMMALE/rvl_cdip_OCR`, `Navneetkumar11/rvl-cdip-invoice-extracted`) provide raw training and evaluation text only.
   - Zero pretrained neural weights (`fastembed`, `nomic`, `BGE-M3`, `Qwen`, `Gemma`, `Llama`, `LoRA`, GGUFs) are imported anywhere in the scratch stack.
   - Every neural model across Stages 3b, 4b, and 5 is trained from scratch in PyTorch using **Stage 2's shared 4,096-vocab `uint16` byte-level BPE tokenizer**, exporting compact `~1.5–20 MB` artifacts for Rust `tract-onnx` or `candle-core`.
   - Earlier pretrained repositories (`local-hybrid-file-search` on GitHub; `constrained-doc-router` local baseline) stay preserved purely as empirical accuracy/latency benchmarks.

---

## 2. Where We Are Right Now (Stage Matrix)

| Stage | Repository | Responsibility | Status | GitHub / Commit | Verified Results |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `file-dedup-minhash-lab` | **Clean** (SHA-256 + MinHash LSH / Ensemble + SpotSigs fact-anchor template guard) | **Completed** | [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab) (`fafed3d`) | `100.00%` accuracy (`3,500/3,500` pairs, `0.00%` template FP, `1,500/1,500` overlap); `0 MB` weights |
| **2** | `doc-context-tax-debugger` | **Prep & Shared Tokenizer** (Rust-safe cleaners + `4,096`-vocab `uint16` byte-level BPE) | **Completed** | [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger) (`cf46de0`) | `21 passed`; `90.5%` Enron token reduction; exports `vocab.json` (`181 KB`) + `merges.txt` (`52 KB`) |
| **3a** | `local-hybrid-file-search` *(Baseline)* | Pretrained reference (`nomic-embed-text-v1.5-Q` INT8 ONNX + SQLite FTS5 + `sqlite-vec` + RRF) | **Completed** | [`local-hybrid-file-search`](https://github.com/codexversailles/local-hybrid-file-search) (`922c791`) | `12 passed`; `1.000` Hybrid R@5, `1.86 ms` gated `p50` (`123.6x` warm speedup), `564 KB` `256d int8` DB |
| **3b** | **`scratch-hybrid-file-search`** *(Completed)* | **Find (Zero Weights)** (`bm25s` + FTS5 + `128d` SVD/LSA + scratch `2`-layer `192d` InfoNCE Bi-Encoder) | **Completed & Benchmarked** | [`scratch-hybrid-file-search`](https://github.com/codexversailles/scratch-hybrid-file-search) | `7 passed`; `1.000` SVD Cascaded R@5 (`1.12 ms`, `440 KB` DB); `0.967` Bi-Enc Cascaded R@5 (`1.52 ms`, `3.72 MB` INT8 ONNX); `6.52e-8` ONNX parity |
| **4a** | `constrained-doc-router` *(Baseline)* | Pretrained VLM/LLM reference (`Qwen3.5-0.8B/2B` + Outlines + XGrammar + GBNF) | **Local Baseline Only** | Local reference | `19 passed`; `100%` GBNF schema, `75%` null-date, `5.34 s` `0.8B` / `81.2%` `2B` mixed |
| **4b** | `tiny-doc-router-scratch` | **Sort (Zero Weights)** (Word+Char TF-IDF + scratch `4`-layer layout Encoder + regex ISO dates + temp scaling + CSV dry-run) | **Next Stage** | Not started | Reuses `route_plan.schema.json`, OS safety guards, date anchors, `golden_routes.jsonl` |
| **5** | `mini-file-action-lm` | **Command Brain (Zero Weights)** (`~5M–6.5M` scratch RoPE/RMSNorm/SwiGLU Decoder + byte-walk JSON FSM logit mask) | **Upcoming** | Not started | Narrow NL-to-JSON tool router (`search_files`, `propose_move`, `flag_dups`, `ask_user`, `cannot_answer`) |
| **6** | `mcp-sandboxed-file-janitor` | **Capstone Safety Layer** (Composes Stages 1–5 + Read/Plan/Execute split + SQLite Undo Journal + red-team) | **Upcoming** | Not started | `chaos_drive_gen.py` + `mcp==2.4.1` `MCPServer` + Windows NTFS guards + prompt-injection suite |

---

## 3. Following Stages to Tackle (In Order)

### Stage 3b Completed — `scratch-hybrid-file-search` Summary
- Ran full 60-query CPU benchmark (`2,311` disjoint self-supervised Enron/DocLayNet pairs, `1,710` passages, `6` CPU epochs, `412 s` train):
  - **Zero-Neural Tier (`SVD/LSA 128d int8` + Cascaded BM25 Gate):** `1.000` Recall@5, `0.971` MRR@10, `0.978` NDCG@10, `1.12 ms` `p50`, `440 KB` SQLite `.db`, `1.36 s` fit (`0.967` pure dense R@5).
  - **Scratch Neural Tier (`Bi-Encoder 192d ONNX INT8`, `1.41M` params, `3.72 MB`):** `0.500` pure dense R@5 (`0.400` vague with BM25 hard negatives vs `0.300` without), recovering to `0.950` R@5 (`0.813` MRR, `+7.3` pts over symmetric `1.0:1.0` RRF) under Asymmetric RRF (`1.4:0.6`) and `0.967` R@5 / `0.908` MRR (`1.52 ms` `p50`) with the BM25 Cascade Gate.
  - **Export & Migration:** ONNX FP32 parity `6.52e-8` max abs diff (`1.000000` cosine, `5.38 MB`); ONNX INT8 `0.99990` mean cosine (`3.72 MB`); live SQLite swap `SVD 128d f32 -> Bi-Encoder 192d int8` shrunk DB `824 KB -> 504 KB` (`-38.8%`) in `422.6 ms`.

### Stage 4b (NEXT) — Build `tiny-doc-router-scratch` (Sort — Zero Pretrained Weights)
1. Stream text and `(x, y)` bounding-box columns only from `HAMMALE/rvl_cdip_OCR` (skipping the multi-GB PIL image column) + `DocLayNet-v1.2` + realistic desktop file CSV.
2. Ship the Word `(1,2)` + Char-wb `(3,5)` TF-IDF + calibrated linear classifier baseline first (`<0.5 ms/doc`, `~75–80%` expected accuracy on 16 RVL-CDIP classes).
3. Train a regularized `4`-layer `tract`-friendly Encoder (`LayerNorm`, `GELU`, `8x8` quantized `(x, y)` layout buckets) from scratch + temperature scaling for calibrated `needs_review` gating.
4. Extract `iso_date` and `{iso_date}_{category}_{title_slug}` deterministically via regex (2-digit year expansion + OCR digit typo repair) and gate `<40`-char un-OCRed scans to `REVIEW_QUEUE` (paired with native Windows `Windows.Media.Ocr` in the final Rust app — `0 MB` weights).
5. Reuse `route_plan.schema.json`, Windows path/filename guards, and CSV dry-run diff (`old_path -> proposed_path`).

### Stage 5 — Build `mini-file-action-lm` (Tiny Autoregressive Command Decoder)
1. Build `data_gen/build_command_corpus.py`: 100% programmatic intent corpus with typos, conversational phrasing, workspace `visible_files` context for grounded filename copying, plus explicit `ask_user` and `cannot_answer` abstention splits.
2. Train a `~5M–6.5M` param Decoder-only Transformer (`d_model=256, n_layers=4, n_heads=4`, RoPE + RMSNorm + SwiGLU + KV-cache) on Stage 2's BPE vocab and export `.safetensors` for Rust `candle-core = "0.11.1"`.
3. Implement a **byte-walk JSON FSM logit masker** (stepping every candidate token's full UTF-8 byte sequence so merged multi-byte BPE JSON tokens like `{"`, `":"`, `","`, `":{"`, `"}}\n` transition cleanly) plus confidence fallback (`max_tool_prob < 0.75 -> ask_user`).
4. Benchmark unconstrained vs. logit-masked decoding and compare directly against deterministic regex rules and Stage 4b's encoder.

### Stage 6 — Build `mcp-sandboxed-file-janitor` (Capstone Execution & Red-Team)
1. Compose Stages 1–5 behind a strict 3-tier privilege split: **Read** (`search_files`, `find_near_dups`, `inspect_doc`), **Plan** (`propose_move_plan` returning a content-hashed dry-run manifest), and **Execute** (`apply_manifest` requiring explicit confirmation).
2. Use MCP Python SDK `v2.4.1` (`from mcp.server.mcpserver import MCPServer`) with Windows NTFS safety checks (`os.path.normcase`, `Path.is_relative_to`, reparse-point/junction blocking, ADS `:` rejection, quarantine-only moves, handle closing before renames).
3. Maintain a SQLite Undo Journal (`tx_id, op, old_path, new_path, sha256_before, timestamp`) with TOCTOU hash verification for single-command rollback.
4. Run a prompt-injection red-team suite via `chaos_drive_gen.py` verifying that malicious instructions embedded inside scanned PDFs or notes cannot leak into Stage 5 or trigger unauthorized file moves.

### Final Stage — Native Rust Desktop Application
- Combine all exported contracts into a single binary using:
  - UI & Shell: `tauri = "2.13.1"` (or `iced = "0.14.0"` / `eframe = "0.38.1"`)
  - Storage & Search: `rusqlite = "0.44.0"` + `sqlite-vec = "0.1.9"` + SQLite FTS5
  - Native Local Inference: `tract-onnx = "0.23.12"` (Stages 3b & 4b Encoders) + `candle-core = "0.11.1"` (Stage 5 Decoder) + pure-Rust BPE lookup & SVD projector
  - OS Integration: `notify = "9.0.1"` (file watcher), `blake3 = "1.8.9"` (hashing), `windows` crate `Windows.Media.Ocr` (0 MB local OCR), optional `rmcp = "3.17.0"` MCP server surface.

---

## 4. Verified Ecosystem & Risk Mitigations

- **Live Registry Parity (`2026-12-28`):**
  - Python (`3.13` Win64): `torch==2.16.0+cpu`, `scikit-learn==1.10.0`, `bm25s==0.3.17`, `sqlite-vec==0.1.9`, `onnx==1.24.0`, `onnxscript==0.7.2`, `onnxruntime==1.32.0`, `safetensors==0.8.0`, `PyMuPDF==2.3`, `mcp==2.4.1`.
  - Rust (`crates.io`): `tract-core/onnx/nnef = "0.23.12"`, `candle-core/nn = "0.11.1"`, `rusqlite = "0.44.0"`, `sqlite-vec = "0.1.9"`, `rmcp = "3.17.0"`, `tauri = "2.13.1"`, `eframe = "0.38.1"`, `iced = "0.14.0"`, `notify = "9.0.1"`, `blake3 = "1.8.9"`.
- **Key Engineering Mitigations Locked In:**
  1. `sonos/tract` ships no Windows CLI binary and struggles with RoPE / dynamic KV-cache -> Encoders (Stages 3b & 4b) use static-bucket `LayerNorm + GELU` exported directly to `.onnx` (opset 17, `dynamo=False`) for `tract-onnx`; Decoder (Stage 5) exports `.safetensors` for `candle-core`.
  2. Stage 2 `pretokenize_pattern` uses possessive quantifiers (`?+`, `++`) and negative lookahead -> Rust tokenizer uses `fancy-regex` or a deterministic Unicode category scanner parity-tested against Python token IDs.
  3. Stage 5 multi-byte BPE JSON tokens (`{"`, `":"`, `","`) require byte-walk DFA/PDA validation rather than single-character transitions.
  4. Stage 6 enforces a strict architectural airgap so untrusted document text never enters Stage 5's command decoder.

---

## 5. Git Commit Ledger Across Published Repositories

- **`file-dedup-minhash-lab`** (`main`): `13d3801` → `d041fdf` (100% accuracy cascade) → `b8fdd33` → `fafed3d` (HEAD)
- **`doc-context-tax-debugger`** (`main`): `4f8b009` → `5f1d085` → `92f44d8` → `3ed67af` → `cf46de0` (HEAD: shared `4,096`-vocab `uint16` contracts)
- **`local-hybrid-file-search`** (`main`): `a9da873` → `dc981c8` → `54bf58a` (`>100x` speedup) → `012f8ed` → `922c791` (HEAD)
