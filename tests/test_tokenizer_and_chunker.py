from __future__ import annotations

import numpy as np

from scratch_search.chunker import (
    ChunkingConfig,
    chunk_document,
    sanitize_office_text,
)
from scratch_search.tokenizer import SharedTokenizer


def test_shared_tokenizer_uint16_roundtrip_and_specials() -> None:
    tok = SharedTokenizer()
    assert tok.vocab_size == 4096
    assert tok.pad_id == 4088
    assert tok.doc_id == 4092
    assert tok.query_id == 4093

    sample = "Quarterly vendor invoice audit for $12,450.00 — Q4 2025!"
    ids = tok.encode_uint16(sample)
    assert ids.dtype == np.uint16
    assert len(ids) > 0
    assert int(ids.max()) < 4088
    assert tok.decode(ids) == sample


def test_shared_tokenizer_head_tail_window_preserves_end_of_document() -> None:
    tok = SharedTokenizer()
    long_doc = (
        "HEADER SECTION: Corporate financial summary. "
        + ("Standard accounting narrative filler sentence. " * 60)
        + "FINAL TOTAL DUE: 987654 USD approved by CFO."
    )
    ids, mask = tok.encode_window(
        long_doc,
        max_seq_len=128,
        prefix_id=tok.doc_id,
        head_tokens=96,
        tail_tokens=31,
    )
    assert ids.shape == (128,)
    assert mask.shape == (128,)
    assert int(ids[0]) == tok.doc_id
    assert float(mask.sum()) == 128.0
    decoded = tok.decode(ids)
    assert "HEADER SECTION" in decoded
    assert "987654" in decoded


def test_sanitizer_and_heading_chunker_with_shared_token_counts() -> None:
    tok = SharedTokenizer()
    raw = (
        "Message-ID: <123@corp>\n"
        "X-From: Alice\n"
        "Subject: Audit\n\n"
        "# FINANCIAL OVERVIEW\n"
        "The vendor pay-\nment schedule was reconciled.\n\n"
        "1.1 Cash Reserves\n"
        "Total liquid assets rose across all regional accounts.\n"
    )
    cleaned = sanitize_office_text(raw)
    assert "Message-ID" not in cleaned
    assert "payment schedule" in cleaned

    chunks = chunk_document(
        doc_id="doc_01",
        title="Audit Memo",
        cleaned_text=cleaned,
        config=ChunkingConfig(max_chars=120, overlap_chars=20, min_chunk_chars=10),
        token_counter=tok.count_tokens,
    )
    assert len(chunks) >= 2
    assert any("FINANCIAL OVERVIEW" in c.heading_path for c in chunks)
    assert all(c.char_count == len(c.text) for c in chunks)
    assert all(c.token_count == tok.count_tokens(c.text) for c in chunks)
