from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Literal, Protocol

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

VectorType = Literal["float32", "int8"]

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "rrf_config.json"
)
WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    @property
    def vector_type(self) -> VectorType: ...

    @property
    def is_normalized(self) -> bool: ...

    def encode_documents(
        self, texts: list[str], titles: list[str] | None = None
    ) -> np.ndarray: ...

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


def quantize_unit_int8(vectors: np.ndarray) -> np.ndarray:
    normed = l2_normalize_rows(vectors)
    scaled = np.rint(np.clip(normed, -1.0, 1.0) * 127.0)
    return np.clip(scaled, -127, 127).astype(np.int8)


def postprocess_vectors(
    vectors: np.ndarray, *, vector_type: VectorType = "float32"
) -> np.ndarray:
    normed = l2_normalize_rows(vectors)
    if vector_type == "int8":
        return quantize_unit_int8(normed)
    return normed


@dataclass(frozen=True)
class SvdLsaConfig:
    dim: int = 128
    max_features: int = 12000
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = True
    min_df: int = 1
    max_df: float = 0.95
    random_state: int = 42

    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> SvdLsaConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = payload.get("svd_lsa", {})
        ng = cfg.get("ngram_range", [1, 2])
        return cls(
            dim=int(cfg.get("dim", 128)),
            max_features=int(cfg.get("max_features", 12000)),
            ngram_range=(int(ng[0]), int(ng[1])),
            sublinear_tf=bool(cfg.get("sublinear_tf", True)),
            min_df=int(cfg.get("min_df", 1)),
            max_df=float(cfg.get("max_df", 0.95)),
            random_state=int(cfg.get("random_state", 42)),
        )


def _tokenize_ngrams(text: str, ngram_range: tuple[int, int]) -> list[str]:
    words = [tok.lower() for tok in WORD_TOKEN_RE.findall(text)]
    if not words:
        return []
    min_n, max_n = ngram_range
    out: list[str] = []
    n_words = len(words)
    for n in range(min_n, max_n + 1):
        if n == 1:
            out.extend(words)
        elif n_words >= n:
            for i in range(n_words - n + 1):
                out.append(" ".join(words[i : i + n]))
    return out


class SvdLsaEmbedder:
    def __init__(
        self,
        config: SvdLsaConfig | None = None,
        *,
        vector_type: VectorType = "float32",
        model_id: str | None = None,
    ) -> None:
        self.config = config or SvdLsaConfig()
        self._vector_type: VectorType = vector_type
        self._model_id = model_id or f"scratch-tfidf-svd-{self.config.dim}d"
        self.vocabulary: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.components: np.ndarray | None = None
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self.config.dim

    @property
    def vector_type(self) -> VectorType:
        return self._vector_type

    @property
    def is_normalized(self) -> bool:
        return True

    def with_vector_type(self, vector_type: VectorType) -> SvdLsaEmbedder:
        clone = SvdLsaEmbedder(
            config=self.config,
            vector_type=vector_type,
            model_id=f"{self._model_id}-{vector_type}",
        )
        clone.vocabulary = self.vocabulary
        clone.idf = self.idf
        clone.components = self.components
        clone._vectorizer = self._vectorizer
        clone._svd = self._svd
        return clone

    def fit(self, texts: list[str]) -> SvdLsaEmbedder:
        cleaned = [t.strip() for t in texts if t and t.strip()]
        if len(cleaned) < 2:
            raise ValueError("SvdLsaEmbedder requires at least 2 non-empty texts to fit")

        vec = TfidfVectorizer(
            max_features=self.config.max_features,
            ngram_range=self.config.ngram_range,
            sublinear_tf=self.config.sublinear_tf,
            min_df=self.config.min_df,
            max_df=self.config.max_df if len(cleaned) > 5 else 1.0,
            token_pattern=r"(?u)\b[A-Za-z0-9]{2,}\b",
            lowercase=True,
            norm="l2",
            dtype=np.float32,
        )
        tfidf = vec.fit_transform(cleaned)
        n_samples, n_features = tfidf.shape
        eff_dim = min(self.config.dim, max(1, min(n_samples - 1, n_features - 1)))

        svd = TruncatedSVD(
            n_components=eff_dim,
            n_iter=7,
            random_state=self.config.random_state,
        )
        svd.fit(tfidf)

        comp = np.zeros((self.config.dim, n_features), dtype=np.float32)
        comp[:eff_dim, :] = svd.components_.astype(np.float32, copy=False)

        self.vocabulary = {str(k): int(v) for k, v in vec.vocabulary_.items()}
        self.idf = vec.idf_.astype(np.float32, copy=False)
        self.components = np.ascontiguousarray(comp, dtype=np.float32)
        self._vectorizer = vec
        self._svd = svd
        return self

    def _encode_numpy(self, texts: list[str]) -> np.ndarray:
        if self.idf is None or self.components is None:
            raise RuntimeError("SvdLsaEmbedder must be fitted or loaded before encoding")
        n = len(texts)
        out = np.zeros((n, self.config.dim), dtype=np.float32)
        vocab = self.vocabulary
        idf = self.idf
        comp = self.components
        ngram_range = self.config.ngram_range
        sublinear = self.config.sublinear_tf

        for row_idx, text in enumerate(texts):
            terms = _tokenize_ngrams(text, ngram_range)
            if not terms:
                continue
            counts: dict[int, int] = {}
            for term in terms:
                col = vocab.get(term)
                if col is not None:
                    counts[col] = counts.get(col, 0) + 1
            if not counts:
                continue
            cols = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
            tfs = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
            if sublinear:
                tfs = 1.0 + np.log(tfs)
            weights = tfs * idf[cols]
            w_norm = float(np.linalg.norm(weights))
            if w_norm > 1e-12:
                weights = weights / w_norm
            out[row_idx] = comp[:, cols] @ weights

        return postprocess_vectors(out, vector_type=self._vector_type)

    def encode_documents(
        self, texts: list[str], titles: list[str] | None = None
    ) -> np.ndarray:
        if not texts:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self.config.dim), dtype=dtype)
        if self._vectorizer is not None and self.components is not None and len(texts) >= 16:
            tfidf = self._vectorizer.transform(texts)
            proj = tfidf @ self.components.T
            return postprocess_vectors(proj, vector_type=self._vector_type)
        return self._encode_numpy(texts)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        if not texts:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self.config.dim), dtype=dtype)
        return self._encode_numpy(texts)

    def save_artifacts(self, out_dir: Path | str) -> dict[str, Path]:
        if self.idf is None or self.components is None:
            raise RuntimeError("Cannot save unfitted SvdLsaEmbedder")
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        npz_path = target / "svd_projector.npz"
        st_path = target / "svd_projector.safetensors"
        vocab_path = target / "svd_vocab.json"

        np.savez_compressed(npz_path, idf=self.idf, components=self.components)
        save_safetensors_np(
            {"idf": self.idf, "components": self.components},
            str(st_path),
        )
        meta = {
            "model_id": self._model_id,
            "dim": self.config.dim,
            "max_features": self.config.max_features,
            "ngram_range": list(self.config.ngram_range),
            "sublinear_tf": self.config.sublinear_tf,
            "vocab_size": len(self.vocabulary),
            "vocabulary": self.vocabulary,
        }
        vocab_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
        return {
            "npz": npz_path,
            "safetensors": st_path,
            "vocab": vocab_path,
        }

    @classmethod
    def load_artifacts(
        cls,
        artifact_dir: Path | str,
        *,
        vector_type: VectorType = "float32",
    ) -> SvdLsaEmbedder:
        base = Path(artifact_dir)
        meta = json.loads((base / "svd_vocab.json").read_text(encoding="utf-8"))
        cfg = SvdLsaConfig(
            dim=int(meta["dim"]),
            max_features=int(meta.get("max_features", 12000)),
            ngram_range=(int(meta["ngram_range"][0]), int(meta["ngram_range"][1])),
            sublinear_tf=bool(meta.get("sublinear_tf", True)),
        )
        inst = cls(
            config=cfg,
            vector_type=vector_type,
            model_id=str(meta.get("model_id", f"scratch-tfidf-svd-{cfg.dim}d")),
        )
        inst.vocabulary = {str(k): int(v) for k, v in meta["vocabulary"].items()}
        st_path = base / "svd_projector.safetensors"
        if st_path.exists():
            tensors = load_safetensors_np(str(st_path))
            inst.idf = np.ascontiguousarray(tensors["idf"], dtype=np.float32)
            inst.components = np.ascontiguousarray(tensors["components"], dtype=np.float32)
        else:
            data = np.load(base / "svd_projector.npz")
            inst.idf = np.ascontiguousarray(data["idf"], dtype=np.float32)
            inst.components = np.ascontiguousarray(data["components"], dtype=np.float32)
        return inst

    def artifact_size_bytes(self, artifact_dir: Path | str) -> int:
        base = Path(artifact_dir)
        total = 0
        for name in ("svd_projector.safetensors", "svd_vocab.json"):
            p = base / name
            if p.exists():
                total += p.stat().st_size
        return total
