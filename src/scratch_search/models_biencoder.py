from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import bm25s
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import psutil
from safetensors.torch import load_file as load_safetensors_torch
from safetensors.torch import save_file as save_safetensors_torch
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD
import torch
from torch import nn
import torch.nn.functional as F

from scratch_search.models_svd import VectorType, postprocess_vectors
from scratch_search.tokenizer import SharedTokenizer

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "rrf_config.json"
)
SIMPLE_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def detect_physical_cores() -> int:
    phys = psutil.cpu_count(logical=False)
    if phys is not None and phys > 0:
        return int(phys)
    logical = psutil.cpu_count(logical=True) or 4
    return max(1, int(logical) // 2)


@dataclass(frozen=True)
class BiEncoderConfig:
    vocab_size: int = 4096
    d_model: int = 192
    n_layers: int = 2
    n_heads: int = 4
    ffn_hidden: int = 384
    max_seq_len: int = 128
    head_tokens: int = 96
    tail_tokens: int = 32
    dropout: float = 0.1
    temperature: float = 0.07
    pad_id: int = 4088
    doc_token_id: int = 4092
    query_token_id: int = 4093

    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> BiEncoderConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = payload.get("scratch_biencoder", payload)
        return cls(
            vocab_size=int(cfg.get("vocab_size", 4096)),
            d_model=int(cfg.get("d_model", 192)),
            n_layers=int(cfg.get("n_layers", 2)),
            n_heads=int(cfg.get("n_heads", 4)),
            ffn_hidden=int(cfg.get("ffn_hidden", 384)),
            max_seq_len=int(cfg.get("max_seq_len", 128)),
            head_tokens=int(cfg.get("head_tokens", 96)),
            tail_tokens=int(cfg.get("tail_tokens", 32)),
            dropout=float(cfg.get("dropout", 0.1)),
            temperature=float(cfg.get("temperature", 0.07)),
            pad_id=int(cfg.get("pad_id", 4088)),
            doc_token_id=int(cfg.get("doc_token_id", 4092)),
            query_token_id=int(cfg.get("query_token_id", 4093)),
        )


@dataclass(frozen=True)
class TrainingPair:
    query: str
    positive: str
    hard_negatives: tuple[str, ...] = ()


class TractMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        q = (
            self.q_proj(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask_bias = (1.0 - attention_mask).unsqueeze(1).unsqueeze(2) * -10000.0
        scores = scores + mask_bias
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)

        ctx = torch.matmul(weights, v)
        ctx = ctx.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.o_proj(ctx)


class TractTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = TractMultiHeadSelfAttention(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_hidden)
        self.act = nn.GELU(approximate="tanh")
        self.drop_mid = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_hidden, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), attention_mask))
        ffn = self.fc2(self.drop_mid(self.act(self.fc1(self.norm2(x)))))
        x = x + self.drop2(ffn)
        return x


class ScratchBiEncoder(nn.Module):
    def __init__(self, config: BiEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_id
        )
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                TractTransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    ffn_hidden=config.ffn_hidden,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.register_buffer(
            "pos_ids",
            torch.arange(config.max_seq_len, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.04)
        with torch.no_grad():
            self.token_emb.weight[self.config.pad_id].zero_()
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        pos = self.pos_ids[:, :seq_len]
        h = self.token_emb(input_ids) + self.pos_emb(pos)
        h = self.emb_drop(h)
        for block in self.blocks:
            h = block(h, attention_mask)
        h = self.final_norm(h)

        mask_exp = attention_mask.unsqueeze(-1)
        summed = torch.sum(h * mask_exp, dim=1)
        counts = torch.sum(mask_exp, dim=1).clamp(min=1e-6)
        pooled = summed / counts
        norm = torch.sqrt(
            torch.sum(pooled * pooled, dim=-1, keepdim=True).clamp(min=1e-12)
        )
        return pooled / norm


def build_ppmi_svd_token_init(
    token_sequences: list[list[int]],
    *,
    vocab_size: int,
    d_model: int,
    pad_id: int,
    window: int = 5,
    seed: int = 42,
) -> np.ndarray:
    pair_counts: dict[tuple[int, int], float] = {}
    token_counts = np.zeros(vocab_size, dtype=np.float64)
    total_pairs = 0.0

    for seq in token_sequences:
        n = len(seq)
        for i in range(n):
            ti = seq[i]
            if ti < 0 or ti >= vocab_size or ti == pad_id:
                continue
            token_counts[ti] += 1.0
            end = min(n, i + window + 1)
            for j in range(i + 1, end):
                tj = seq[j]
                if tj < 0 or tj >= vocab_size or tj == pad_id or ti == tj:
                    continue
                w = 1.0 / (j - i)
                pair_counts[(ti, tj)] = pair_counts.get((ti, tj), 0.0) + w
                pair_counts[(tj, ti)] = pair_counts.get((tj, ti), 0.0) + w
                total_pairs += 2.0 * w

    rng = np.random.default_rng(seed)
    init = rng.normal(0.0, 0.04, size=(vocab_size, d_model)).astype(np.float32)
    init[pad_id] = 0.0

    if len(pair_counts) < d_model * 2 or total_pairs <= 0.0:
        return init

    total_toks = float(token_counts.sum())
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for (i, j), cij in pair_counts.items():
        pi = token_counts[i] / total_toks
        pj = token_counts[j] / total_toks
        pij = cij / total_pairs
        denom = pi * pj
        if denom > 0.0 and pij > 0.0:
            pmi = math.log(pij / denom)
            if pmi > 0.0:
                rows.append(i)
                cols.append(j)
                vals.append(pmi)

    if len(vals) < d_model * 2:
        return init

    mat = coo_matrix((vals, (rows, cols)), shape=(vocab_size, vocab_size)).tocsr()
    eff_dim = min(d_model, vocab_size - 2, max(1, mat.nnz // 2))
    svd = TruncatedSVD(n_components=eff_dim, n_iter=5, random_state=seed)
    emb = svd.fit_transform(mat).astype(np.float32)
    row_norms = np.linalg.norm(emb, axis=1, keepdims=True)
    active = row_norms[:, 0] > 1e-8
    emb[active] = (emb[active] / row_norms[active]) * 0.35

    init[active, :eff_dim] = emb[active]
    init[pad_id] = 0.0
    return init


def _word_set(text: str) -> set[str]:
    return set(SIMPLE_WORD_RE.findall(text.lower()))


def mine_bm25_hard_negatives(
    pairs: list[tuple[str, str]],
    corpus_passages: list[str],
    *,
    num_hard: int = 2,
    max_jaccard: float = 0.55,
    top_k: int = 24,
) -> list[TrainingPair]:
    if not pairs:
        return []
    if num_hard <= 0 or len(corpus_passages) < 4:
        return [TrainingPair(query=q, positive=p, hard_negatives=()) for q, p in pairs]

    corpus_tokens = bm25s.tokenize(corpus_passages, stopwords="en", show_progress=False)
    retriever = bm25s.BM25(method="lucene")
    retriever.index(corpus_tokens, show_progress=False)

    query_tokens = bm25s.tokenize(
        [q for q, _ in pairs], stopwords="en", show_progress=False
    )
    k = min(top_k, len(corpus_passages))
    results, _ = retriever.retrieve(query_tokens, k=k, show_progress=False)

    passage_word_sets = [_word_set(p) for p in corpus_passages]
    enriched: list[TrainingPair] = []
    for idx, (query, pos) in enumerate(pairs):
        pos_words = _word_set(pos)
        pos_key = " ".join(pos.split())[:160].casefold()
        negs: list[str] = []
        seen_keys: set[str] = {pos_key}
        for cand_idx in results[idx]:
            ci = int(cand_idx)
            cand_text = corpus_passages[ci]
            cand_key = " ".join(cand_text.split())[:160].casefold()
            if cand_key in seen_keys:
                continue
            cand_words = passage_word_sets[ci]
            union_sz = len(pos_words | cand_words)
            jacc = (len(pos_words & cand_words) / union_sz) if union_sz > 0 else 0.0
            if jacc > max_jaccard:
                continue
            seen_keys.add(cand_key)
            negs.append(cand_text)
            if len(negs) >= num_hard:
                break
        enriched.append(
            TrainingPair(query=query, positive=pos, hard_negatives=tuple(negs))
        )
    return enriched


def train_scratch_biencoder(
    pairs: list[TrainingPair],
    tokenizer: SharedTokenizer,
    config: BiEncoderConfig,
    *,
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 1.8e-3,
    weight_decay: float = 0.01,
    query_train_len: int = 32,
    doc_train_len: int = 96,
    use_ppmi_init: bool = True,
    seed: int = 42,
    threads: int | None = None,
    verbose: bool = False,
) -> tuple[ScratchBiEncoder, dict[str, Any]]:
    t0 = time.perf_counter()
    active_threads = threads or detect_physical_cores()
    torch.set_num_threads(active_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = ScratchBiEncoder(config)
    q_len = min(query_train_len, config.max_seq_len)
    d_len = min(doc_train_len, config.max_seq_len)
    head_train = min(config.head_tokens, max(1, d_len - 1 - config.tail_tokens))
    tail_train = max(0, d_len - 1 - head_train)

    n_pairs = len(pairs)
    max_hard = max((len(p.hard_negatives) for p in pairs), default=0)

    q_ids = np.full((n_pairs, q_len), config.pad_id, dtype=np.uint16)
    q_mask = np.zeros((n_pairs, q_len), dtype=np.uint8)
    d_ids = np.full((n_pairs, d_len), config.pad_id, dtype=np.uint16)
    d_mask = np.zeros((n_pairs, d_len), dtype=np.uint8)
    h_ids = (
        np.full((n_pairs, max_hard, d_len), config.pad_id, dtype=np.uint16)
        if max_hard > 0
        else None
    )
    h_mask = (
        np.zeros((n_pairs, max_hard, d_len), dtype=np.uint8)
        if max_hard > 0
        else None
    )
    h_valid = (
        np.zeros((n_pairs, max_hard), dtype=np.bool_)
        if max_hard > 0
        else None
    )

    ppmi_seqs: list[list[int]] = []
    for i, pair in enumerate(pairs):
        qi, qm = tokenizer.encode_window(
            pair.query,
            max_seq_len=q_len,
            prefix_id=config.query_token_id,
            head_tokens=q_len - 1,
            tail_tokens=0,
        )
        di, dm = tokenizer.encode_window(
            pair.positive,
            max_seq_len=d_len,
            prefix_id=config.doc_token_id,
            head_tokens=head_train,
            tail_tokens=tail_train,
        )
        q_ids[i] = qi.astype(np.uint16)
        q_mask[i] = qm.astype(np.uint8)
        d_ids[i] = di.astype(np.uint16)
        d_mask[i] = dm.astype(np.uint8)
        if use_ppmi_init:
            ppmi_seqs.append(di[dm > 0.5].tolist())
            ppmi_seqs.append(qi[qm > 0.5].tolist())

        if max_hard > 0 and h_ids is not None and h_mask is not None and h_valid is not None:
            for j, neg_txt in enumerate(pair.hard_negatives[:max_hard]):
                ni, nm = tokenizer.encode_window(
                    neg_txt,
                    max_seq_len=d_len,
                    prefix_id=config.doc_token_id,
                    head_tokens=head_train,
                    tail_tokens=tail_train,
                )
                h_ids[i, j] = ni.astype(np.uint16)
                h_mask[i, j] = nm.astype(np.uint8)
                h_valid[i, j] = True

    if use_ppmi_init and ppmi_seqs:
        init_mat = build_ppmi_svd_token_init(
            ppmi_seqs,
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            pad_id=config.pad_id,
            seed=seed,
        )
        with torch.no_grad():
            model.token_emb.weight.copy_(torch.from_numpy(init_mat))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    steps_per_epoch = max(1, math.ceil(n_pairs / batch_size))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * 0.1))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    epoch_losses: list[float] = []
    rng = np.random.default_rng(seed)
    model.train()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_pairs)
        running_loss = 0.0
        n_batches = 0
        for start in range(0, n_pairs, batch_size):
            batch_idx = perm[start : start + batch_size]
            if len(batch_idx) < 2:
                continue
            bq_ids_np = q_ids[batch_idx]
            bq_mask_np = q_mask[batch_idx]
            bd_ids_np = d_ids[batch_idx]
            bd_mask_np = d_mask[batch_idx]

            q_eff = max(8, int(bq_mask_np.sum(axis=1).max()))
            d_eff = max(16, int(bd_mask_np.sum(axis=1).max()))

            bq_ids = torch.from_numpy(bq_ids_np[:, :q_eff].astype(np.int64))
            bq_mask = torch.from_numpy(bq_mask_np[:, :q_eff].astype(np.float32))
            bd_ids = torch.from_numpy(bd_ids_np[:, :d_eff].astype(np.int64))
            bd_mask = torch.from_numpy(bd_mask_np[:, :d_eff].astype(np.float32))

            q_emb = model(bq_ids, bq_mask)
            d_emb = model(bd_ids, bd_mask)

            bsz = q_emb.shape[0]
            labels = torch.arange(bsz, dtype=torch.long)

            if (
                max_hard > 0
                and h_ids is not None
                and h_mask is not None
                and h_valid is not None
            ):
                hard_slot = int(rng.integers(0, max_hard))
                valid_flags = h_valid[batch_idx, hard_slot]
                if bool(valid_flags.any()):
                    bh_ids_np = h_ids[batch_idx, hard_slot]
                    bh_mask_np = h_mask[batch_idx, hard_slot]
                    h_eff = max(16, int(bh_mask_np.sum(axis=1).max()))
                    bh_ids = torch.from_numpy(bh_ids_np[:, :h_eff].astype(np.int64))
                    bh_mask = torch.from_numpy(bh_mask_np[:, :h_eff].astype(np.float32))
                    h_emb = model(bh_ids, bh_mask)
                    pos_logits = torch.matmul(q_emb, d_emb.T) / config.temperature
                    hard_logits = (
                        torch.sum(q_emb * h_emb, dim=-1, keepdim=True)
                        / config.temperature
                    )
                    invalid_mask = torch.from_numpy(~valid_flags).unsqueeze(-1)
                    hard_logits = hard_logits.masked_fill(invalid_mask, -1e4)
                    logits_qd = torch.cat([pos_logits, hard_logits], dim=1)
                    loss_qd = F.cross_entropy(logits_qd, labels)
                else:
                    logits_qd = torch.matmul(q_emb, d_emb.T) / config.temperature
                    loss_qd = F.cross_entropy(logits_qd, labels)
            else:
                logits_qd = torch.matmul(q_emb, d_emb.T) / config.temperature
                loss_qd = F.cross_entropy(logits_qd, labels)

            logits_dq = torch.matmul(d_emb, q_emb.T) / config.temperature
            loss_dq = F.cross_entropy(logits_dq, labels)
            loss = 0.8 * loss_qd + 0.2 * loss_dq

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1

        avg_loss = running_loss / max(1, n_batches)
        epoch_losses.append(avg_loss)
        if verbose:
            print(
                f"  epoch {ep}/{epochs} | loss={avg_loss:.4f} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    model.eval()
    elapsed_s = time.perf_counter() - t0
    metrics = {
        "n_pairs": n_pairs,
        "epochs": epochs,
        "batch_size": batch_size,
        "param_count": model.count_parameters(),
        "threads": active_threads,
        "use_ppmi_init": use_ppmi_init,
        "max_hard_negatives": max_hard,
        "initial_loss": epoch_losses[0] if epoch_losses else 0.0,
        "final_loss": epoch_losses[-1] if epoch_losses else 0.0,
        "epoch_losses": epoch_losses,
        "train_elapsed_s": elapsed_s,
    }
    return model, metrics


class ScratchBiEncoderEmbedder:
    def __init__(
        self,
        model: ScratchBiEncoder,
        tokenizer: SharedTokenizer,
        *,
        vector_type: VectorType = "float32",
        model_id: str | None = None,
        batch_size: int = 32,
        threads: int | None = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.config = model.config
        self._vector_type: VectorType = vector_type
        self._model_id = model_id or f"scratch-biencoder-{self.config.d_model}d-pt"
        self.batch_size = batch_size
        torch.set_num_threads(threads or detect_physical_cores())

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self.config.d_model

    @property
    def vector_type(self) -> VectorType:
        return self._vector_type

    @property
    def is_normalized(self) -> bool:
        return True

    def _encode(self, texts: list[str], prefix_id: int) -> np.ndarray:
        if not texts:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self.dim), dtype=dtype)
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = texts[start : start + self.batch_size]
                ids, mask = self.tokenizer.encode_batch_windows(
                    batch_texts,
                    max_seq_len=self.config.max_seq_len,
                    prefix_id=prefix_id,
                    head_tokens=self.config.head_tokens,
                    tail_tokens=self.config.tail_tokens,
                )
                emb = self.model(torch.from_numpy(ids), torch.from_numpy(mask))
                outputs.append(emb.cpu().numpy())
        stacked = np.vstack(outputs).astype(np.float32, copy=False)
        return postprocess_vectors(stacked, vector_type=self._vector_type)

    def encode_documents(
        self, texts: list[str], titles: list[str] | None = None
    ) -> np.ndarray:
        return self._encode(texts, self.config.doc_token_id)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.config.query_token_id)


def export_biencoder_safetensors(
    model: ScratchBiEncoder, out_dir: Path | str
) -> dict[str, Path]:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    st_path = target / "biencoder.safetensors"
    cfg_path = target / "biencoder_config.json"
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_safetensors_torch(state, str(st_path))
    cfg_path.write_text(json.dumps(asdict(model.config), indent=2), encoding="utf-8")
    return {"safetensors": st_path, "config": cfg_path}


def load_biencoder_safetensors(artifact_dir: Path | str) -> ScratchBiEncoder:
    base = Path(artifact_dir)
    cfg = BiEncoderConfig.from_json(base / "biencoder_config.json")
    model = ScratchBiEncoder(cfg)
    state = load_safetensors_torch(str(base / "biencoder.safetensors"))
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def export_biencoder_onnx(
    model: ScratchBiEncoder, out_path: Path | str
) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    seq_len = model.config.max_seq_len
    dummy_ids = torch.full((2, seq_len), model.config.pad_id, dtype=torch.long)
    dummy_ids[:, 0] = model.config.doc_token_id
    dummy_ids[:, 1] = 265
    dummy_mask = torch.zeros((2, seq_len), dtype=torch.float32)
    dummy_mask[:, :2] = 1.0

    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        str(target),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_ids": {0: "batch"},
            "attention_mask": {0: "batch"},
            "embeddings": {0: "batch"},
        },
    )
    loaded = onnx.load(str(target))
    onnx.checker.check_model(loaded)
    return target


def quantize_onnx_int8(
    fp32_onnx_path: Path | str, int8_onnx_path: Path | str
) -> Path:
    src = Path(fp32_onnx_path)
    dst = Path(int8_onnx_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )
    return dst


class OnnxBiEncoder:
    def __init__(
        self,
        onnx_path: Path | str,
        tokenizer: SharedTokenizer,
        config: BiEncoderConfig,
        *,
        vector_type: VectorType = "float32",
        model_id: str | None = None,
        batch_size: int = 32,
        threads: int | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.tokenizer = tokenizer
        self.config = config
        self._vector_type: VectorType = vector_type
        self._model_id = model_id or f"scratch-biencoder-{config.d_model}d-onnx"
        self.batch_size = batch_size

        opts = ort.SessionOptions()
        phys = threads or detect_physical_cores()
        opts.intra_op_num_threads = phys
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self.config.d_model

    @property
    def vector_type(self) -> VectorType:
        return self._vector_type

    @property
    def is_normalized(self) -> bool:
        return True

    def _encode(self, texts: list[str], prefix_id: int) -> np.ndarray:
        if not texts:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self.dim), dtype=dtype)
        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start : start + self.batch_size]
            ids, mask = self.tokenizer.encode_batch_windows(
                batch_texts,
                max_seq_len=self.config.max_seq_len,
                prefix_id=prefix_id,
                head_tokens=self.config.head_tokens,
                tail_tokens=self.config.tail_tokens,
            )
            res = self.session.run(
                ["embeddings"],
                {"input_ids": ids, "attention_mask": mask},
            )[0]
            outputs.append(np.asarray(res, dtype=np.float32))
        stacked = np.vstack(outputs).astype(np.float32, copy=False)
        return postprocess_vectors(stacked, vector_type=self._vector_type)

    def encode_documents(
        self, texts: list[str], titles: list[str] | None = None
    ) -> np.ndarray:
        return self._encode(texts, self.config.doc_token_id)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.config.query_token_id)


def verify_onnx_parity(
    model: ScratchBiEncoder,
    fp32_onnx_path: Path | str,
    tokenizer: SharedTokenizer,
    sample_texts: list[str],
    *,
    int8_onnx_path: Path | str | None = None,
) -> dict[str, Any]:
    pt_emb = ScratchBiEncoderEmbedder(model, tokenizer, vector_type="float32")
    fp32_ort = OnnxBiEncoder(
        fp32_onnx_path, tokenizer, model.config, vector_type="float32"
    )
    pt_vecs = pt_emb.encode_queries(sample_texts)
    fp32_vecs = fp32_ort.encode_queries(sample_texts)

    fp32_max_abs = float(np.max(np.abs(pt_vecs - fp32_vecs)))
    fp32_cos = np.sum(pt_vecs * fp32_vecs, axis=1)
    report: dict[str, Any] = {
        "fp32_max_abs_diff": fp32_max_abs,
        "fp32_min_cosine": float(np.min(fp32_cos)),
        "fp32_size_mb": Path(fp32_onnx_path).stat().st_size / (1024.0 * 1024.0),
    }
    if int8_onnx_path is not None and Path(int8_onnx_path).exists():
        int8_ort = OnnxBiEncoder(
            int8_onnx_path, tokenizer, model.config, vector_type="float32"
        )
        int8_vecs = int8_ort.encode_queries(sample_texts)
        int8_cos = np.sum(pt_vecs * int8_vecs, axis=1)
        report["int8_min_cosine"] = float(np.min(int8_cos))
        report["int8_mean_cosine"] = float(np.mean(int8_cos))
        report["int8_size_mb"] = (
            Path(int8_onnx_path).stat().st_size / (1024.0 * 1024.0)
        )
    return report
