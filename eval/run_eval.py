from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from eval.corpus_builder import (
    EvalQuery,
    build_self_supervised_training_corpus,
    load_eval_corpus,
    load_eval_queries,
)
from scratch_search.chunker import ChunkingConfig, DocumentChunk, compose_chunk_passage
from scratch_search.index_sqlite import (
    BM25SIndex,
    CascadeGateConfig,
    HybridSQLiteIndex,
)
from scratch_search.models_biencoder import (
    BiEncoderConfig,
    OnnxBiEncoder,
    ScratchBiEncoderEmbedder,
    TrainingPair,
    detect_physical_cores,
    export_biencoder_onnx,
    export_biencoder_safetensors,
    load_biencoder_safetensors,
    mine_bm25_hard_negatives,
    quantize_onnx_int8,
    train_scratch_biencoder,
    verify_onnx_parity,
)
from scratch_search.models_svd import Embedder, SvdLsaConfig, SvdLsaEmbedder
from scratch_search.rrf import RRFConfig
from scratch_search.tokenizer import SharedTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "contracts" / "rrf_config.json"
DEFAULT_QUERIES_PATH = REPO_ROOT / "contracts" / "eval_queries.jsonl"
DEFAULT_RESULTS_DIR = REPO_ROOT / "eval" / "results"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts"


@dataclass(frozen=True)
class EvalRow:
    mode: str
    stage: str
    dim: int
    vector_type: str
    recall_at_5: float
    hit_rate_at_5: float
    mrr_at_10: float
    ndcg_at_10: float
    vague_r5: float
    exact_r5: float
    p50_ms: float
    p95_ms: float
    mean_ms: float
    db_size_kb: float
    artifact_mb: float
    fast_path_pct: float


def _unique_doc_order(doc_ids: list[str], limit: int = 10) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for did in doc_ids:
        if did not in seen:
            seen.add(did)
            out.append(did)
            if len(out) >= limit:
                break
    return out


def score_ranking(
    ranked_docs: list[str], relevant_docs: tuple[str, ...]
) -> tuple[float, float, float, float]:
    rel = set(relevant_docs)
    if not rel:
        return 0.0, 0.0, 0.0, 0.0
    top5 = ranked_docs[:5]
    top10 = ranked_docs[:10]
    hits5 = len(set(top5) & rel)
    r5 = hits5 / min(len(rel), 5)
    h5 = 1.0 if hits5 > 0 else 0.0

    rr = 0.0
    for idx, did in enumerate(top10, start=1):
        if did in rel:
            rr = 1.0 / idx
            break

    dcg = 0.0
    for idx, did in enumerate(top10, start=1):
        if did in rel:
            dcg += 1.0 / math.log2(idx + 1.0)
    idcg = sum(1.0 / math.log2(i + 1.0) for i in range(1, min(len(rel), 10) + 1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    return r5, h5, rr, ndcg


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * pct
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    w = pos - lo
    return sorted_vals[lo] * (1.0 - w) + sorted_vals[hi] * w


def _summarize(
    mode: str,
    stage: str,
    dim: int,
    vector_type: str,
    records: list[tuple[str, float, float, float, float, float]],
    *,
    db_kb: float = 0.0,
    artifact_mb: float = 0.0,
    fast_path_pct: float = 0.0,
) -> EvalRow:
    lats = sorted(r[5] for r in records)
    vague = [r[1] for r in records if r[0] == "vague_semantic"]
    exact = [r[1] for r in records if r[0] == "exact_lexical"]
    return EvalRow(
        mode=mode,
        stage=stage,
        dim=dim,
        vector_type=vector_type,
        recall_at_5=statistics.mean(r[1] for r in records),
        hit_rate_at_5=statistics.mean(r[2] for r in records),
        mrr_at_10=statistics.mean(r[3] for r in records),
        ndcg_at_10=statistics.mean(r[4] for r in records),
        vague_r5=statistics.mean(vague) if vague else 0.0,
        exact_r5=statistics.mean(exact) if exact else 0.0,
        p50_ms=_percentile(lats, 0.50),
        p95_ms=_percentile(lats, 0.95),
        mean_ms=statistics.mean(lats),
        db_size_kb=db_kb,
        artifact_mb=artifact_mb,
        fast_path_pct=fast_path_pct,
    )


def evaluate_bm25s(
    chunks: list[DocumentChunk], queries: list[EvalQuery]
) -> EvalRow:
    bm = BM25SIndex(method="lucene")
    bm.index_chunks(chunks)
    recs: list[tuple[str, float, float, float, float, float]] = []
    for q in queries:
        t0 = time.perf_counter()
        hits = bm.search(q.query, top_k=30)
        ms = (time.perf_counter() - t0) * 1000.0
        docs = _unique_doc_order([h.doc_id for h in hits], limit=10)
        r5, h5, rr, ndcg = score_ranking(docs, q.relevant_doc_ids)
        recs.append((q.query_type, r5, h5, rr, ndcg, ms))
    return _summarize(
        "BM25S (In-Memory NumPy)",
        "lexical",
        0,
        "none",
        recs,
        db_kb=0.0,
        artifact_mb=0.0,
        fast_path_pct=100.0,
    )


def evaluate_sqlite_stack(
    *,
    label_prefix: str,
    db_path: Path,
    documents: list[Any],
    chunks: list[DocumentChunk],
    embedder: Embedder,
    queries: list[EvalQuery],
    rrf_cfg: RRFConfig,
    gate_cfg: CascadeGateConfig,
    artifact_mb: float,
    include_fts_only: bool = False,
) -> list[EvalRow]:
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        side = Path(f"{db_path}{suffix}")
        if side.exists():
            side.unlink()

    idx = HybridSQLiteIndex(
        db_path,
        dim=embedder.dim,
        vector_type=embedder.vector_type,
        model_id=embedder.model_id,
    )
    try:
        idx.add_documents_and_chunks(documents, chunks, embedder)
        db_kb = idx.disk_size_bytes(checkpoint=True) / 1024.0
        pool_k = max(rrf_cfg.candidate_pool_k, 20)

        embedder.encode_queries([queries[0].query])

        fts_recs: list[tuple[str, float, float, float, float, float]] = []
        dense_recs: list[tuple[str, float, float, float, float, float]] = []
        hybrid_recs: list[tuple[str, float, float, float, float, float]] = []
        casc_recs: list[tuple[str, float, float, float, float, float]] = []
        fast_hits = 0

        for q in queries:
            if include_fts_only:
                t0 = time.perf_counter()
                fh = idx.search_fts(q.query, top_k=pool_k)
                f_ms = (time.perf_counter() - t0) * 1000.0
                f_docs = _unique_doc_order([h.doc_id for h in fh], limit=10)
                r5, h5, rr, ndcg = score_ranking(f_docs, q.relevant_doc_ids)
                fts_recs.append((q.query_type, r5, h5, rr, ndcg, f_ms))

            t1 = time.perf_counter()
            qv = embedder.encode_queries([q.query])[0]
            dh = idx.search_dense(qv, top_k=pool_k)
            d_ms = (time.perf_counter() - t1) * 1000.0
            d_docs = _unique_doc_order([h.doc_id for h in dh], limit=10)
            r5, h5, rr, ndcg = score_ranking(d_docs, q.relevant_doc_ids)
            dense_recs.append((q.query_type, r5, h5, rr, ndcg, d_ms))

            t2 = time.perf_counter()
            qv2 = embedder.encode_queries([q.query])[0]
            hh = idx.search_hybrid(q.query, qv2, rrf_config=rrf_cfg, top_k=10)
            h_ms = (time.perf_counter() - t2) * 1000.0
            h_docs = _unique_doc_order([h.doc_id for h in hh], limit=10)
            r5, h5, rr, ndcg = score_ranking(h_docs, q.relevant_doc_ids)
            hybrid_recs.append((q.query_type, r5, h5, rr, ndcg, h_ms))

            casc = idx.search_hybrid_cascaded(
                q.query,
                embedder,
                rrf_config=rrf_cfg,
                gate_config=gate_cfg,
                top_k=10,
            )
            if casc.fast_path_used:
                fast_hits += 1
            c_docs = _unique_doc_order([h.doc_id for h in casc.hits], limit=10)
            r5, h5, rr, ndcg = score_ranking(c_docs, q.relevant_doc_ids)
            casc_recs.append((q.query_type, r5, h5, rr, ndcg, casc.total_ms))

        rows: list[EvalRow] = []
        if include_fts_only:
            rows.append(
                _summarize(
                    "SQLite FTS5 BM25 Only",
                    "lexical",
                    0,
                    "none",
                    fts_recs,
                    db_kb=db_kb,
                    artifact_mb=0.0,
                    fast_path_pct=100.0,
                )
            )
        rows.append(
            _summarize(
                f"{label_prefix} Dense Only",
                "dense",
                embedder.dim,
                embedder.vector_type,
                dense_recs,
                db_kb=db_kb,
                artifact_mb=artifact_mb,
            )
        )
        rows.append(
            _summarize(
                f"{label_prefix} + FTS5 RRF",
                "hybrid",
                embedder.dim,
                embedder.vector_type,
                hybrid_recs,
                db_kb=db_kb,
                artifact_mb=artifact_mb,
            )
        )
        rows.append(
            _summarize(
                f"{label_prefix} Cascaded Gate",
                "cascaded",
                embedder.dim,
                embedder.vector_type,
                casc_recs,
                db_kb=db_kb,
                artifact_mb=artifact_mb,
                fast_path_pct=100.0 * fast_hits / max(len(queries), 1),
            )
        )
        return rows
    finally:
        idx.close()


def evaluate_dense_only_fast(
    embedder: Embedder,
    chunks: list[DocumentChunk],
    queries: list[EvalQuery],
) -> dict[str, float]:
    passages = [
        compose_chunk_passage(c.text, title=c.title, heading_path=c.heading_path)
        for c in chunks
    ]
    d_vecs = embedder.encode_documents(passages).astype(np.float32)
    q_vecs = embedder.encode_queries([q.query for q in queries]).astype(np.float32)
    sims = q_vecs @ d_vecs.T

    r5_all: list[float] = []
    vague_r5: list[float] = []
    mrr_all: list[float] = []
    for idx, q in enumerate(queries):
        order = np.argsort(-sims[idx])
        ranked = _unique_doc_order([chunks[int(i)].doc_id for i in order], limit=10)
        r5, _, rr, _ = score_ranking(ranked, q.relevant_doc_ids)
        r5_all.append(r5)
        mrr_all.append(rr)
        if q.query_type == "vague_semantic":
            vague_r5.append(r5)
    return {
        "recall_at_5": statistics.mean(r5_all),
        "vague_r5": statistics.mean(vague_r5),
        "mrr_at_10": statistics.mean(mrr_all),
    }


def evaluate_rrf_weight_ablation(
    db_path: Path,
    documents: list[Any],
    chunks: list[DocumentChunk],
    embedder: Embedder,
    queries: list[EvalQuery],
) -> list[dict[str, Any]]:
    if db_path.exists():
        db_path.unlink()
    idx = HybridSQLiteIndex(
        db_path,
        dim=embedder.dim,
        vector_type=embedder.vector_type,
        model_id=embedder.model_id,
    )
    try:
        idx.add_documents_and_chunks(documents, chunks, embedder)
        q_vecs = embedder.encode_queries([q.query for q in queries])
        out: list[dict[str, Any]] = []
        for label, w_fts, w_vec in (
            ("Symmetric RRF (1.0 : 1.0)", 1.0, 1.0),
            ("Asymmetric RRF (1.4 : 0.6)", 1.4, 0.6),
            ("Lexical-Heavy RRF (1.6 : 0.4)", 1.6, 0.4),
        ):
            cfg = RRFConfig(k=60, fts_weight=w_fts, vec_weight=w_vec)
            r5s: list[float] = []
            mrrs: list[float] = []
            vagues: list[float] = []
            for qi, q in enumerate(queries):
                hits = idx.search_hybrid(q.query, q_vecs[qi], rrf_config=cfg, top_k=10)
                docs = _unique_doc_order([h.doc_id for h in hits], limit=10)
                r5, _, rr, _ = score_ranking(docs, q.relevant_doc_ids)
                r5s.append(r5)
                mrrs.append(rr)
                if q.query_type == "vague_semantic":
                    vagues.append(r5)
            out.append(
                {
                    "label": label,
                    "fts_weight": w_fts,
                    "vec_weight": w_vec,
                    "recall_at_5": statistics.mean(r5s),
                    "vague_r5": statistics.mean(vagues),
                    "mrr_at_10": statistics.mean(mrrs),
                }
            )
        return out
    finally:
        idx.close()


def run_benchmark(
    *,
    epochs: int = 10,
    max_pairs: int = 3600,
    skip_train: bool = False,
    run_hard_neg_ablation: bool = True,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    console = Console()
    results_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = SharedTokenizer()
    chunk_cfg = ChunkingConfig.from_json(DEFAULT_CONFIG_PATH)
    rrf_cfg = RRFConfig.from_json(DEFAULT_CONFIG_PATH)
    gate_cfg = CascadeGateConfig.from_json(DEFAULT_CONFIG_PATH)
    svd_cfg = SvdLsaConfig.from_json(DEFAULT_CONFIG_PATH)
    bi_cfg = BiEncoderConfig.from_json(DEFAULT_CONFIG_PATH)

    documents, chunks = load_eval_corpus(chunk_cfg, tokenizer=tokenizer)
    queries = load_eval_queries(DEFAULT_QUERIES_PATH)
    phys_cores = detect_physical_cores()

    console.print(
        f"Loaded [bold]{len(documents)}[/bold] eval docs -> [bold]{len(chunks)}[/bold] chunks | "
        f"[bold]{len(queries)}[/bold] queries | vocab=[bold]{tokenizer.vocab_size}[/bold] (uint16) | "
        f"threads=[bold]{phys_cores}[/bold]"
    )

    eval_passages = [
        compose_chunk_passage(c.text, title=c.title, heading_path=c.heading_path)
        for c in chunks
    ]

    raw_pairs: list[tuple[str, str]] = []
    train_passages: list[str] = []
    if not skip_train or not (artifacts_dir / "biencoder_int8.onnx").exists():
        console.print("Building deduplicated self-supervised training corpus (zero eval overlap)...")
        raw_pairs, train_passages = build_self_supervised_training_corpus(
            max_pairs=max_pairs
        )
        console.print(
            f"Self-supervised corpus ready: [bold]{len(raw_pairs)}[/bold] pairs across "
            f"[bold]{len(train_passages)}[/bold] unlabeled training passages."
        )

    svd_dir = artifacts_dir / "svd_128d"
    t_svd0 = time.perf_counter()
    if skip_train and (svd_dir / "svd_vocab.json").exists():
        svd_f32 = SvdLsaEmbedder.load_artifacts(svd_dir, vector_type="float32")
    else:
        svd_fit_corpus = train_passages + eval_passages
        svd_f32 = SvdLsaEmbedder(config=svd_cfg, vector_type="float32").fit(
            svd_fit_corpus
        )
        svd_f32.save_artifacts(svd_dir)
    svd_fit_s = time.perf_counter() - t_svd0
    svd_i8 = svd_f32.with_vector_type("int8")
    svd_artifact_mb = svd_f32.artifact_size_bytes(svd_dir) / (1024.0 * 1024.0)

    bi_dir = artifacts_dir / "biencoder_192d"
    fp32_onnx = bi_dir / "biencoder_fp32.onnx"
    int8_onnx = bi_dir / "biencoder_int8.onnx"
    train_metrics: dict[str, Any] = {}
    hard_neg_ablation: dict[str, Any] = {}

    if skip_train and fp32_onnx.exists() and int8_onnx.exists() and (bi_dir / "biencoder.safetensors").exists():
        bi_model = load_biencoder_safetensors(bi_dir)
    else:
        console.print("Mining BM25 semi-hard negatives for InfoNCE training...")
        t_mine0 = time.perf_counter()
        mined_pairs = mine_bm25_hard_negatives(
            raw_pairs,
            train_passages,
            num_hard=2,
            max_jaccard=0.55,
        )
        mine_s = time.perf_counter() - t_mine0
        console.print(
            f"Training {bi_cfg.n_layers}-layer Scratch Bi-Encoder ({bi_cfg.d_model}d, {epochs} epochs) on {phys_cores} CPU cores..."
        )
        bi_model, train_metrics = train_scratch_biencoder(
            mined_pairs,
            tokenizer,
            bi_cfg,
            epochs=epochs,
            batch_size=64,
            lr=1.8e-3,
            query_train_len=32,
            doc_train_len=96,
            use_ppmi_init=True,
            seed=42,
            threads=phys_cores,
            verbose=True,
        )
        train_metrics["hard_neg_mining_s"] = mine_s
        export_biencoder_safetensors(bi_model, bi_dir)
        export_biencoder_onnx(bi_model, fp32_onnx)
        quantize_onnx_int8(fp32_onnx, int8_onnx)

        if run_hard_neg_ablation:
            console.print("Running in-batch-only ablation (no BM25 hard negatives)...")
            inbatch_only = [
                TrainingPair(query=q, positive=p, hard_negatives=())
                for q, p in raw_pairs
            ]
            no_hn_model, no_hn_metrics = train_scratch_biencoder(
                inbatch_only,
                tokenizer,
                bi_cfg,
                epochs=epochs,
                batch_size=64,
                lr=1.8e-3,
                query_train_len=32,
                doc_train_len=96,
                use_ppmi_init=True,
                seed=42,
                threads=phys_cores,
                verbose=True,
            )
            hn_scores = evaluate_dense_only_fast(
                ScratchBiEncoderEmbedder(bi_model, tokenizer), chunks, queries
            )
            no_hn_scores = evaluate_dense_only_fast(
                ScratchBiEncoderEmbedder(no_hn_model, tokenizer), chunks, queries
            )
            hard_neg_ablation = {
                "inbatch_only": {
                    **no_hn_scores,
                    "final_loss": no_hn_metrics["final_loss"],
                },
                "with_bm25_hard_negatives": {
                    **hn_scores,
                    "final_loss": train_metrics["final_loss"],
                },
            }

    parity = verify_onnx_parity(
        bi_model,
        fp32_onnx,
        tokenizer,
        [q.query for q in queries[:12]],
        int8_onnx_path=int8_onnx,
    )

    onnx_fp32_emb = OnnxBiEncoder(
        fp32_onnx,
        tokenizer,
        bi_cfg,
        vector_type="float32",
        model_id="scratch-biencoder-192d-onnx-fp32",
        threads=phys_cores,
    )
    onnx_int8_emb = OnnxBiEncoder(
        int8_onnx,
        tokenizer,
        bi_cfg,
        vector_type="int8",
        model_id="scratch-biencoder-192d-onnx-int8",
        threads=phys_cores,
    )

    db_dir = results_dir / "dbs"
    db_dir.mkdir(parents=True, exist_ok=True)

    rows: list[EvalRow] = [evaluate_bm25s(chunks, queries)]
    rows.extend(
        evaluate_sqlite_stack(
            label_prefix="SVD/LSA 128d f32",
            db_path=db_dir / "svd_128d_f32.db",
            documents=documents,
            chunks=chunks,
            embedder=svd_f32,
            queries=queries,
            rrf_cfg=rrf_cfg,
            gate_cfg=gate_cfg,
            artifact_mb=svd_artifact_mb,
            include_fts_only=True,
        )
    )
    rows.extend(
        evaluate_sqlite_stack(
            label_prefix="SVD/LSA 128d int8",
            db_path=db_dir / "svd_128d_i8.db",
            documents=documents,
            chunks=chunks,
            embedder=svd_i8,
            queries=queries,
            rrf_cfg=rrf_cfg,
            gate_cfg=gate_cfg,
            artifact_mb=svd_artifact_mb,
            include_fts_only=False,
        )
    )
    rows.extend(
        evaluate_sqlite_stack(
            label_prefix="Bi-Enc 192d ONNX FP32",
            db_path=db_dir / "bienc_192d_f32.db",
            documents=documents,
            chunks=chunks,
            embedder=onnx_fp32_emb,
            queries=queries,
            rrf_cfg=rrf_cfg,
            gate_cfg=gate_cfg,
            artifact_mb=float(parity["fp32_size_mb"]),
            include_fts_only=False,
        )
    )
    rows.extend(
        evaluate_sqlite_stack(
            label_prefix="Bi-Enc 192d ONNX INT8",
            db_path=db_dir / "bienc_192d_i8.db",
            documents=documents,
            chunks=chunks,
            embedder=onnx_int8_emb,
            queries=queries,
            rrf_cfg=rrf_cfg,
            gate_cfg=gate_cfg,
            artifact_mb=float(parity["int8_size_mb"]),
            include_fts_only=False,
        )
    )

    rrf_ablation_svd = evaluate_rrf_weight_ablation(
        db_dir / "ablation_svd.db", documents, chunks, svd_f32, queries
    )
    rrf_ablation_bi = evaluate_rrf_weight_ablation(
        db_dir / "ablation_bi.db", documents, chunks, onnx_int8_emb, queries
    )

    mig_db = db_dir / "migration_swap.db"
    if mig_db.exists():
        mig_db.unlink()
    mig_idx = HybridSQLiteIndex(
        mig_db,
        dim=svd_f32.dim,
        vector_type="float32",
        model_id=svd_f32.model_id,
    )
    try:
        mig_idx.add_documents_and_chunks(documents, chunks, svd_f32)
        mig_report = mig_idx.migrate_embedder(onnx_int8_emb)
        post_r5: list[float] = []
        for q in queries:
            res = mig_idx.search_hybrid_cascaded(
                q.query, onnx_int8_emb, rrf_config=rrf_cfg, gate_config=gate_cfg
            )
            docs = _unique_doc_order([h.doc_id for h in res.hits], limit=10)
            r5, _, _, _ = score_ranking(docs, q.relevant_doc_ids)
            post_r5.append(r5)
        migration_summary = {
            **asdict(mig_report),
            "post_cascade_recall_at_5": statistics.mean(post_r5),
        }
    finally:
        mig_idx.close()

    wall_s = time.perf_counter() - t_wall0

    tbl = Table(title="Zero-Weights 60-Query Retrieval Benchmark (CPU)")
    tbl.add_column("Mode", style="bold")
    tbl.add_column("R@5", justify="right")
    tbl.add_column("MRR@10", justify="right")
    tbl.add_column("NDCG@10", justify="right")
    tbl.add_column("Vague R@5", justify="right")
    tbl.add_column("Exact R@5", justify="right")
    tbl.add_column("Fast%", justify="right")
    tbl.add_column("p50 ms", justify="right")
    tbl.add_column("DB KB", justify="right")
    tbl.add_column("Art MB", justify="right")
    for r in rows:
        tbl.add_row(
            r.mode,
            f"{r.recall_at_5:.3f}",
            f"{r.mrr_at_10:.3f}",
            f"{r.ndcg_at_10:.3f}",
            f"{r.vague_r5:.3f}",
            f"{r.exact_r5:.3f}",
            f"{r.fast_path_pct:.0f}%",
            f"{r.p50_ms:.2f}",
            f"{r.db_size_kb:.1f}",
            f"{r.artifact_mb:.2f}",
        )
    console.print(tbl)
    console.print(
        f"[bold]ONNX Parity:[/bold] FP32 max_abs={parity['fp32_max_abs_diff']:.2e}, "
        f"min_cos={parity['fp32_min_cosine']:.6f} ({parity['fp32_size_mb']:.2f} MB) | "
        f"INT8 mean_cos={parity.get('int8_mean_cosine', 0.0):.5f} ({parity.get('int8_size_mb', 0.0):.2f} MB)"
    )
    console.print(
        f"[bold]Model-Swap Migration (SVD 128d f32 -> Bi-Enc 192d int8):[/bold] "
        f"{migration_summary['bytes_before']/1024:.1f} KB -> {migration_summary['bytes_after']/1024:.1f} KB "
        f"in {migration_summary['elapsed_ms']:.1f} ms | Post-swap Cascade R@5 = {migration_summary['post_cascade_recall_at_5']:.3f}"
    )
    console.print(f"[bold]Total Wall Time:[/bold] {wall_s:.2f} s")

    summary = {
        "zero_pretrained_weights": True,
        "corpus": {
            "documents": len(documents),
            "chunks": len(chunks),
            "queries": len(queries),
            "vocab_size": tokenizer.vocab_size,
        },
        "svd_fit_s": svd_fit_s,
        "svd_artifact_mb": svd_artifact_mb,
        "biencoder_training": train_metrics,
        "onnx_parity": parity,
        "hard_negative_ablation": hard_neg_ablation,
        "rrf_weight_ablation": {
            "svd_128d": rrf_ablation_svd,
            "biencoder_192d_int8": rrf_ablation_bi,
        },
        "migration": migration_summary,
        "modes": [asdict(r) for r in rows],
        "wall_time_s": wall_s,
    }
    (results_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-pretrained-weights local hybrid search benchmark"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-pairs", type=int, default=3600)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--no-hard-neg-ablation", action="store_true")
    args = parser.parse_args()
    run_benchmark(
        epochs=args.epochs,
        max_pairs=args.max_pairs,
        skip_train=args.skip_train,
        run_hard_neg_ablation=not args.no_hard_neg_ablation,
    )


if __name__ == "__main__":
    main()
