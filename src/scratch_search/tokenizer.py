from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import regex as re

DEFAULT_VOCAB_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "vocab.json"
)
DEFAULT_MERGES_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "merges.txt"
)


def _merge_sequence(
    ids: tuple[int, ...], pair: tuple[int, int], new_id: int
) -> tuple[int, ...]:
    merged: list[int] = []
    i = 0
    n = len(ids)
    left, right = pair
    while i < n:
        if i + 1 < n and ids[i] == left and ids[i + 1] == right:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return tuple(merged)


class SharedTokenizer:
    def __init__(
        self,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        merges_path: Path | str = DEFAULT_MERGES_PATH,
    ) -> None:
        self.vocab_path = Path(vocab_path)
        self.merges_path = Path(merges_path)
        payload = json.loads(self.vocab_path.read_text(encoding="utf-8"))

        self.version = str(payload.get("version", "2.0.0"))
        self.vocab_size = int(payload["vocab_size"])
        self.pattern_str = str(payload["pretokenize_pattern"])
        self._regex = re.compile(self.pattern_str)

        self.special_tokens: dict[str, int] = {
            str(k): int(v) for k, v in payload.get("special_tokens", {}).items()
        }
        self.special_ids: frozenset[int] = frozenset(self.special_tokens.values())
        self.pad_id = self.special_tokens.get("<|pad|>", 4088)
        self.bos_id = self.special_tokens.get("<|bos|>", 4089)
        self.eos_id = self.special_tokens.get("<|eos|>", 4090)
        self.sep_id = self.special_tokens.get("<|sep|>", 4091)
        self.doc_id = self.special_tokens.get("<|doc|>", 4092)
        self.query_id = self.special_tokens.get("<|query|>", 4093)
        self.unk_id = self.special_tokens.get("<|unk|>", 4095)

        self.id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for entry in payload.get("tokens", []):
            tid = int(entry["id"])
            hex_val = entry.get("hex")
            if isinstance(hex_val, str) and hex_val:
                self.id_to_bytes[tid] = bytes.fromhex(hex_val)
            else:
                self.id_to_bytes[tid] = str(entry.get("text", "")).encode("utf-8")

        for name, tid in self.special_tokens.items():
            if tid not in self.id_to_bytes:
                self.id_to_bytes[tid] = name.encode("utf-8")

        self.merges: list[tuple[int, int, int]] = []
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        rank = 0
        for raw_line in self.merges_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            left, right, new_id = int(parts[0]), int(parts[1]), int(parts[2])
            pair = (left, right)
            self.merges.append((left, right, new_id))
            self.merge_ranks[pair] = (rank, new_id)
            if new_id not in self.id_to_bytes:
                self.id_to_bytes[new_id] = (
                    self.id_to_bytes[left] + self.id_to_bytes[right]
                )
            rank += 1

        self._chunk_cache: dict[str, tuple[int, ...]] = {}
        self._cache_limit = 65536

    def pretokenize(self, text: str) -> list[str]:
        return self._regex.findall(text) if text else []

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached

        ids = tuple(chunk.encode("utf-8"))
        merge_ranks = self.merge_ranks
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            best_new_id = None
            for idx in range(len(ids) - 1):
                candidate = (ids[idx], ids[idx + 1])
                info = merge_ranks.get(candidate)
                if info is not None:
                    r, nid = info
                    if best_rank is None or r < best_rank:
                        best_rank = r
                        best_pair = candidate
                        best_new_id = nid
            if best_pair is None or best_new_id is None:
                break
            ids = _merge_sequence(ids, best_pair, best_new_id)

        if len(self._chunk_cache) < self._cache_limit:
            self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        for chunk in self.pretokenize(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode_uint16(self, text: str) -> np.ndarray:
        return np.asarray(self.encode(text), dtype=np.uint16)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def decode(
        self, token_ids: Iterable[int], *, skip_special: bool = True
    ) -> str:
        pieces: list[bytes] = []
        for raw_id in token_ids:
            tid = int(raw_id)
            if skip_special and tid in self.special_ids:
                continue
            chunk = self.id_to_bytes.get(tid)
            if chunk is not None:
                pieces.append(chunk)
        return b"".join(pieces).decode("utf-8", errors="replace")

    def encode_window(
        self,
        text: str,
        *,
        max_seq_len: int = 128,
        prefix_id: int | None = None,
        head_tokens: int = 96,
        tail_tokens: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        raw_ids = self.encode(text)
        budget = max_seq_len - (1 if prefix_id is not None else 0)
        if budget <= 0:
            raise ValueError(f"max_seq_len must exceed prefix length, got {max_seq_len}")

        if len(raw_ids) > budget:
            head_n = min(head_tokens, budget)
            tail_n = max(0, budget - head_n)
            if tail_n > 0:
                selected = raw_ids[:head_n] + raw_ids[-tail_n:]
            else:
                selected = raw_ids[:head_n]
        else:
            selected = raw_ids

        seq = ([prefix_id] + selected) if prefix_id is not None else list(selected)
        if not seq:
            seq = [self.pad_id]

        valid_len = min(len(seq), max_seq_len)
        input_ids = np.full(max_seq_len, self.pad_id, dtype=np.int64)
        attention_mask = np.zeros(max_seq_len, dtype=np.float32)
        input_ids[:valid_len] = seq[:valid_len]
        attention_mask[:valid_len] = 1.0
        return input_ids, attention_mask

    def encode_batch_windows(
        self,
        texts: list[str],
        *,
        max_seq_len: int = 128,
        prefix_id: int | None = None,
        head_tokens: int = 96,
        tail_tokens: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        batch_size = len(texts)
        all_ids = np.full((batch_size, max_seq_len), self.pad_id, dtype=np.int64)
        all_mask = np.zeros((batch_size, max_seq_len), dtype=np.float32)
        for idx, txt in enumerate(texts):
            ids, mask = self.encode_window(
                txt,
                max_seq_len=max_seq_len,
                prefix_id=prefix_id,
                head_tokens=head_tokens,
                tail_tokens=tail_tokens,
            )
            all_ids[idx] = ids
            all_mask[idx] = mask
        return all_ids, all_mask
