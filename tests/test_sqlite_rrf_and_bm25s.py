from __future__ import annotations

from pathlib import Path

from scratch_search.chunker import DocumentChunk, SanitizedDocument
from scratch_search.index_sqlite import (
    BM25SIndex,
    CascadeGateConfig,
    HybridSQLiteIndex,
    build_fts5_query,
)
from scratch_search.models_svd import SvdLsaConfig, SvdLsaEmbedder
from scratch_search.rrf import RRFConfig, RankedHit, reciprocal_rank_fusion


def _sample_docs_and_chunks() -> tuple[list[SanitizedDocument], list[DocumentChunk]]:
    items = [
        (
            "doc_invoice",
            "Q4 Vendor Invoice Audit",
            "Payment reconciliation delayed during annual external vendor audit.",
        ),
        (
            "doc_gas",
            "Houston Pipeline Desk",
            "Natural gas capacity scheduling and peak electricity load forecast.",
        ),
        (
            "doc_pension",
            "Employee Retirement Plan",
            "Transferring corporate employee pension obligations back to government.",
        ),
        (
            "doc_software",
            "Software Engineering Policy",
            "Capitalizing internal software engineering costs after feasibility.",
        ),
    ]
    docs: list[SanitizedDocument] = []
    chunks: list[DocumentChunk] = []
    for did, title, text in items:
        docs.append(
            SanitizedDocument(
                doc_id=did,
                source_path=f"office/{did}.txt",
                source_type="memo",
                title=title,
                raw_bytes=len(text),
                clean_bytes=len(text),
                cleaned_text=text,
            )
        )
        chunks.append(
            DocumentChunk(
                doc_id=did,
                chunk_index=0,
                title=title,
                heading_path="Overview",
                text=text,
                char_count=len(text),
                token_count=max(1, len(text) // 4),
            )
        )
    return docs, chunks


def test_asymmetric_rrf_prioritizes_lexical_anchor_when_dense_is_noisy() -> None:
    fts = [
        RankedHit(chunk_id=1, doc_id="doc_exact", score=18.0, rank=1),
        RankedHit(chunk_id=2, doc_id="doc_other", score=6.0, rank=2),
    ]
    vec = [
        RankedHit(chunk_id=3, doc_id="doc_noisy", score=0.72, rank=1),
        RankedHit(chunk_id=1, doc_id="doc_exact", score=0.55, rank=4),
    ]
    fused = reciprocal_rank_fusion(
        fts, vec, config=RRFConfig(k=60, fts_weight=1.4, vec_weight=0.6)
    )
    assert fused[0].doc_id == "doc_exact"


def test_bm25s_sqlite_hybrid_cascade_and_dim_migration(tmp_path: Path) -> None:
    assert '"invoice"' in build_fts5_query("vendor invoice: Q4-2025?!")
    docs, chunks = _sample_docs_and_chunks()

    bm = BM25SIndex()
    assert bm.index_chunks(chunks) == 4
    bm_hits = bm.search("vendor invoice audit", top_k=3)
    assert bm_hits[0].doc_id == "doc_invoice"

    texts = [f"{c.title} {c.text}" for c in chunks]
    svd_32 = SvdLsaEmbedder(
        config=SvdLsaConfig(dim=32, max_features=300), vector_type="float32"
    ).fit(texts)
    svd_16_i8 = SvdLsaEmbedder(
        config=SvdLsaConfig(dim=16, max_features=300), vector_type="int8"
    ).fit(texts)

    db_path = tmp_path / "hybrid.db"
    idx = HybridSQLiteIndex(
        db_path, dim=32, vector_type="float32", model_id=svd_32.model_id
    )
    try:
        assert idx.add_documents_and_chunks(docs, chunks, svd_32) == 4
        assert idx.count_documents() == 4
        assert idx.count_chunks() == 4
        assert idx.get_meta()["zero_pretrained_weights"] == "true"

        qv = svd_32.encode_queries(["vendor invoice audit"])[0]
        hybrid = idx.search_hybrid(
            "vendor invoice audit",
            qv,
            rrf_config=RRFConfig(k=60, fts_weight=1.4, vec_weight=0.6),
        )
        assert hybrid[0].doc_id == "doc_invoice"

        casc = idx.search_hybrid_cascaded(
            "vendor invoice audit",
            svd_32,
            rrf_config=RRFConfig(k=60, fts_weight=1.4, vec_weight=0.6),
            gate_config=CascadeGateConfig(min_bm25_score=1.0),
        )
        assert casc.hits[0].doc_id == "doc_invoice"

        report = idx.migrate_embedder(svd_16_i8)
        assert report.schema_recreated is True
        assert report.old_dim == 32 and report.new_dim == 16
        assert report.new_vector_type == "int8"

        qv2 = svd_16_i8.encode_queries(["corporate employee pension"])[0]
        dense_hits = idx.search_dense(qv2, top_k=3)
        assert dense_hits[0].doc_id == "doc_pension"
    finally:
        idx.close()
