from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scratch_search.models_biencoder import (
    BiEncoderConfig,
    OnnxBiEncoder,
    ScratchBiEncoder,
    ScratchBiEncoderEmbedder,
    export_biencoder_onnx,
    export_biencoder_safetensors,
    load_biencoder_safetensors,
    mine_bm25_hard_negatives,
    quantize_onnx_int8,
    train_scratch_biencoder,
    verify_onnx_parity,
)
from scratch_search.models_svd import SvdLsaConfig, SvdLsaEmbedder
from scratch_search.tokenizer import SharedTokenizer


def test_svd_lsa_fit_save_load_numpy_parity_and_int8_bounds(tmp_path: Path) -> None:
    corpus = [
        "quarterly invoice payment delayed during financial audit",
        "natural gas pipeline capacity trading report for houston",
        "employee pension retirement plan benefit obligations",
        "software engineering development cost capitalization rules",
        "luxury hotel condominium joint venture deferred gain",
        "community bank revolving credit line for vendor accounts",
    ]
    svd = SvdLsaEmbedder(
        config=SvdLsaConfig(dim=32, max_features=500, ngram_range=(1, 2)),
        vector_type="float32",
    ).fit(corpus)

    vecs = svd.encode_documents(corpus)
    assert vecs.shape == (len(corpus), 32)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    svd.save_artifacts(tmp_path / "svd")
    reloaded = SvdLsaEmbedder.load_artifacts(tmp_path / "svd", vector_type="float32")
    q_orig = svd.encode_queries(["vendor invoice financial audit"])
    q_load = reloaded.encode_queries(["vendor invoice financial audit"])
    assert np.allclose(q_orig, q_load, atol=1e-5)

    sims = (vecs @ q_load[0])
    assert int(np.argmax(sims)) == 0

    svd_i8 = reloaded.with_vector_type("int8")
    i8_vecs = svd_i8.encode_documents(corpus)
    assert i8_vecs.dtype == np.int8
    assert int(i8_vecs.min()) >= -127 and int(i8_vecs.max()) <= 127


def test_biencoder_train_length_invariance_and_onnx_safetensors_parity(
    tmp_path: Path,
) -> None:
    tok = SharedTokenizer()
    cfg = BiEncoderConfig(
        vocab_size=4096,
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_hidden=128,
        max_seq_len=64,
        head_tokens=48,
        tail_tokens=15,
        dropout=0.0,
    )
    raw_pairs = [
        ("vendor invoice audit", "Quarterly vendor invoice payment audit report."),
        ("gas pipeline trading", "Houston natural gas pipeline capacity trading."),
        ("pension benefit plan", "Corporate employee pension retirement obligations."),
        ("software development", "Software engineering technical feasibility costs."),
        ("bank credit facility", "Short term revolving bank credit line for vendors."),
        ("hotel joint venture", "Deferred profit from luxury hotel joint venture."),
    ]
    passages = [p for _, p in raw_pairs]
    mined = mine_bm25_hard_negatives(raw_pairs, passages, num_hard=1)
    assert len(mined) == len(raw_pairs)

    model, metrics = train_scratch_biencoder(
        mined,
        tok,
        cfg,
        epochs=6,
        batch_size=3,
        lr=2e-3,
        query_train_len=24,
        use_ppmi_init=True,
        seed=7,
        threads=2,
    )
    assert metrics["final_loss"] <= metrics["initial_loss"]

    q_short_ids, q_short_mask = tok.encode_window(
        "vendor invoice audit", max_seq_len=24, prefix_id=cfg.query_token_id
    )
    q_full_ids, q_full_mask = tok.encode_window(
        "vendor invoice audit", max_seq_len=64, prefix_id=cfg.query_token_id
    )
    with torch.no_grad():
        v_short = model(
            torch.from_numpy(q_short_ids).unsqueeze(0),
            torch.from_numpy(q_short_mask).unsqueeze(0),
        ).numpy()
        v_full = model(
            torch.from_numpy(q_full_ids).unsqueeze(0),
            torch.from_numpy(q_full_mask).unsqueeze(0),
        ).numpy()
    assert np.allclose(v_short, v_full, atol=1e-5)

    st_dir = tmp_path / "bi"
    export_biencoder_safetensors(model, st_dir)
    loaded = load_biencoder_safetensors(st_dir)
    pt_orig = ScratchBiEncoderEmbedder(model, tok).encode_queries(["vendor invoice"])
    pt_load = ScratchBiEncoderEmbedder(loaded, tok).encode_queries(["vendor invoice"])
    assert np.allclose(pt_orig, pt_load, atol=1e-6)

    fp32_onnx = st_dir / "biencoder_fp32.onnx"
    int8_onnx = st_dir / "biencoder_int8.onnx"
    export_biencoder_onnx(model, fp32_onnx)
    quantize_onnx_int8(fp32_onnx, int8_onnx)

    parity = verify_onnx_parity(
        model,
        fp32_onnx,
        tok,
        ["vendor invoice audit", "gas pipeline trading"],
        int8_onnx_path=int8_onnx,
    )
    assert parity["fp32_max_abs_diff"] < 1e-4
    assert parity["fp32_min_cosine"] > 0.9999

    ort_i8 = OnnxBiEncoder(int8_onnx, tok, cfg, vector_type="int8", threads=2)
    i8_out = ort_i8.encode_documents(passages)
    assert i8_out.shape == (len(passages), 64)
    assert i8_out.dtype == np.int8
