from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any
import urllib.request

import pymupdf

from scratch_search.chunker import (
    ChunkingConfig,
    DocumentChunk,
    SanitizedDocument,
    chunk_document,
    compose_chunk_passage,
    sanitize_office_text,
)
from scratch_search.index_sqlite import FTS_STOPWORDS
from scratch_search.tokenizer import SharedTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CACHE_DIR = REPO_ROOT / ".cache" / "hf_slices"
SIBLING_REPO2_CACHE = (
    REPO_ROOT.parent / "doc-context-tax-debugger" / ".cache" / "hf_slices"
)
SIBLING_REPO3A_CACHE = (
    REPO_ROOT.parent / "local-hybrid-file-search" / ".cache" / "hf_slices"
)
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"

WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-']{2,}")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
BOILERPLATE_SUBJECT_RE = re.compile(
    r"^(?:re|fw|fwd)\s*:\s*", re.IGNORECASE
)


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    query_type: str
    query: str
    relevant_doc_ids: tuple[str, ...]


def _fetch_json(url: str, timeout: int = 60, retries: int = 3) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "scratch-hybrid-file-search/0.1"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _find_sibling_cache(filename: str) -> Path | None:
    for parent in (SIBLING_REPO3A_CACHE, SIBLING_REPO2_CACHE):
        cand = parent / filename
        if cand.exists():
            return cand
    return None


def ensure_enron_eval_slice(
    cache_dir: Path = LOCAL_CACHE_DIR, count: int = 40
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"enron_slice_{count}.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))

    sibling = _find_sibling_cache(f"enron_slice_{count}.json")
    if sibling is not None:
        shutil.copy2(sibling, target)
        return json.loads(target.read_text(encoding="utf-8"))

    url = (
        f"{HF_ROWS_API}?dataset=corbt%2Fenron-emails"
        f"&config=default&split=train&offset=0&length={count}"
    )
    payload = _fetch_json(url)
    emails: list[dict[str, Any]] = []
    for item in payload.get("rows", []):
        row = item["row"]
        to_list = row.get("to") or []
        to_str = ", ".join(to_list) if isinstance(to_list, list) else str(to_list)
        raw_message = (
            f"Message-ID: {row.get('message_id', '')}\n"
            f"Mime-Version: 1.0\n"
            f"Content-Type: text/plain; charset=us-ascii\n"
            f"X-From: {row.get('from', '')}\n"
            f"X-To: {to_str}\n"
            f"X-FileName: {row.get('file_name', '')}\n"
            f"Subject: {row.get('subject', '')}\n\n"
            f"{row.get('body', '')}"
        )
        emails.append(
            {
                "id": row.get("message_id", f"enron_{item['row_idx']}"),
                "subject": row.get("subject", ""),
                "raw_message": raw_message,
                "raw_body": row.get("body", ""),
            }
        )
    target.write_text(json.dumps(emails, indent=2), encoding="utf-8")
    return emails


def ensure_doclaynet_eval_slice(
    cache_dir: Path = LOCAL_CACHE_DIR,
    offsets: tuple[int, ...] = (0, 20, 40, 60, 80, 100),
    per_offset: int = 2,
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = cache_dir / "doclaynet_pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    total = len(offsets) * per_offset
    target = cache_dir / f"doclaynet_slice_{total}.json"
    if target.exists():
        records = json.loads(target.read_text(encoding="utf-8"))
        if all(Path(r["pdf_path"]).exists() for r in records):
            return records

    sibling = _find_sibling_cache(f"doclaynet_slice_{total}.json")
    if sibling is not None:
        sibling_records = json.loads(sibling.read_text(encoding="utf-8"))
        copied: list[dict[str, Any]] = []
        for rec in sibling_records:
            src_pdf = Path(rec["pdf_path"])
            dst_pdf = pdf_dir / src_pdf.name
            if src_pdf.exists() and not dst_pdf.exists():
                shutil.copy2(src_pdf, dst_pdf)
            updated = dict(rec)
            updated["pdf_path"] = str(dst_pdf if dst_pdf.exists() else src_pdf)
            copied.append(updated)
        target.write_text(json.dumps(copied, indent=2), encoding="utf-8")
        return copied

    records: list[dict[str, Any]] = []
    idx = 0
    for offset in offsets:
        url = (
            f"{HF_ROWS_API}?dataset=docling-project%2FDocLayNet-v1.2"
            f"&config=default&split=test&offset={offset}&length={per_offset}"
        )
        payload = _fetch_json(url)
        for item in payload.get("rows", []):
            row = item["row"]
            meta = row.get("metadata", {})
            orig_name = str(meta.get("original_filename", f"doc_{idx}.pdf"))
            safe_name = "".join(
                ch if ch.isalnum() or ch in "._-" else "_" for ch in orig_name
            )
            pdf_path = pdf_dir / f"{idx:02d}_{safe_name}"
            if pdf_path.suffix.lower() != ".pdf":
                pdf_path = pdf_path.with_suffix(".pdf")
            pdf_field = row.get("pdf")
            if isinstance(pdf_field, str) and pdf_field:
                pdf_path.write_bytes(base64.b64decode(pdf_field))
            cell_lines: list[str] = []
            for group in row.get("pdf_cells", []) or []:
                texts = [
                    str(c.get("text", "")).strip()
                    for c in group
                    if isinstance(c, dict) and str(c.get("text", "")).strip()
                ]
                if texts:
                    cell_lines.append(" ".join(texts))
            records.append(
                {
                    "index": idx,
                    "original_filename": orig_name,
                    "doc_category": str(meta.get("doc_category", "unknown")),
                    "page_no": int(meta.get("page_no", 1)),
                    "pdf_cells_text": "\n".join(cell_lines),
                    "pdf_path": str(pdf_path),
                }
            )
            idx += 1
    target.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def _extract_pdf_pages(pdf_path: Path, fallback_text: str) -> list[str]:
    if not pdf_path.exists():
        return [fallback_text]
    pages: list[str] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for page in doc:
            pages.append(page.get_text("text"))
    joined = "\n".join(p.strip() for p in pages if p.strip())
    if len(joined) < 30 and fallback_text.strip():
        return [fallback_text]
    return pages


def load_eval_corpus(
    chunk_cfg: ChunkingConfig,
    tokenizer: SharedTokenizer | None = None,
    cache_dir: Path = LOCAL_CACHE_DIR,
) -> tuple[list[SanitizedDocument], list[DocumentChunk]]:
    emails = ensure_enron_eval_slice(cache_dir=cache_dir)
    pdfs = ensure_doclaynet_eval_slice(cache_dir=cache_dir)
    count_fn = tokenizer.count_tokens if tokenizer is not None else None

    documents: list[SanitizedDocument] = []
    chunks: list[DocumentChunk] = []

    for idx, item in enumerate(emails):
        doc_id = f"enron_{idx:02d}"
        raw_msg = str(item.get("raw_message", ""))
        subject = str(item.get("subject", "")).strip()
        title = subject if subject else f"Enron Memo {idx:02d}"
        cleaned = sanitize_office_text(raw_msg, truncate_replies=False)
        documents.append(
            SanitizedDocument(
                doc_id=doc_id,
                source_path=f"enron/{doc_id}.eml",
                source_type="email",
                title=title,
                raw_bytes=len(raw_msg.encode("utf-8")),
                clean_bytes=len(cleaned.encode("utf-8")),
                cleaned_text=cleaned,
            )
        )
        chunks.extend(
            chunk_document(
                doc_id=doc_id,
                title=title,
                cleaned_text=cleaned,
                config=chunk_cfg,
                token_counter=count_fn,
            )
        )

    for rec in pdfs:
        idx = int(rec["index"])
        doc_id = f"doclaynet_{idx:02d}"
        orig_name = str(rec["original_filename"])
        page_no = int(rec.get("page_no", 1))
        title = f"{orig_name} (p.{page_no})"
        fallback = str(rec.get("pdf_cells_text", ""))
        pages = _extract_pdf_pages(Path(rec["pdf_path"]), fallback)
        raw_joined = "\n\n".join(pages)
        cleaned = sanitize_office_text(pages=pages)
        if len(cleaned) < len(fallback) * 0.5 and fallback.strip():
            cleaned = sanitize_office_text(fallback)
        documents.append(
            SanitizedDocument(
                doc_id=doc_id,
                source_path=f"doclaynet/{orig_name}#p{page_no}",
                source_type=str(rec.get("doc_category", "financial_reports")),
                title=title,
                raw_bytes=len(raw_joined.encode("utf-8")),
                clean_bytes=len(cleaned.encode("utf-8")),
                cleaned_text=cleaned,
            )
        )
        chunks.extend(
            chunk_document(
                doc_id=doc_id,
                title=title,
                cleaned_text=cleaned,
                config=chunk_cfg,
                token_counter=count_fn,
            )
        )

    return documents, chunks


def load_eval_queries(path: Path) -> list[EvalQuery]:
    queries: list[EvalQuery] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        queries.append(
            EvalQuery(
                query_id=str(obj["query_id"]),
                query_type=str(obj["query_type"]),
                query=str(obj["query"]),
                relevant_doc_ids=tuple(str(x) for x in obj["relevant_doc_ids"]),
            )
        )
    return queries


def _canonical_fingerprint(text: str) -> str:
    norm = " ".join(text.lower().split())[:240]
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=12).hexdigest()


def _clean_subject(subject: str) -> str:
    s = subject.strip()
    while True:
        nxt = BOILERPLATE_SUBJECT_RE.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    return s


def _make_salient_span_query(text: str, rng: random.Random) -> str:
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if len(s.strip()) >= 30]
    if sentences:
        pick = rng.choice(sentences[:6])
        words = [
            w for w in WORD_RE.findall(pick)
            if w.lower() not in FTS_STOPWORDS and len(w) >= 3
        ]
        if len(words) >= 4:
            k = min(len(words), rng.randint(4, 9))
            chosen = words[:k]
            if len(chosen) >= 5:
                drop_idx = rng.randrange(len(chosen))
                chosen = [w for i, w in enumerate(chosen) if i != drop_idx]
            return " ".join(chosen)
    words = [
        w for w in WORD_RE.findall(text)
        if w.lower() not in FTS_STOPWORDS and len(w) >= 3
    ]
    if len(words) < 3:
        return ""
    start = rng.randrange(0, max(1, len(words) - 6))
    return " ".join(words[start : start + min(7, len(words) - start)])


def _fetch_enron_batch(offset: int, length: int = 100) -> list[dict[str, str]]:
    url = (
        f"{HF_ROWS_API}?dataset=corbt%2Fenron-emails"
        f"&config=default&split=train&offset={offset}&length={length}"
    )
    payload = _fetch_json(url, timeout=60)
    rows: list[dict[str, str]] = []
    for item in payload.get("rows", []):
        row = item["row"]
        rows.append(
            {
                "subject": str(row.get("subject", "") or ""),
                "body": str(row.get("body", "") or ""),
                "file_name": str(row.get("file_name", "") or ""),
            }
        )
    return rows


def _fetch_doclaynet_train_batch(
    offset: int, length: int = 8
) -> list[dict[str, Any]]:
    url = (
        f"{HF_ROWS_API}?dataset=docling-project%2FDocLayNet-v1.2"
        f"&config=default&split=train&offset={offset}&length={length}"
    )
    payload = _fetch_json(url, timeout=90)
    pages: list[dict[str, Any]] = []
    for item in payload.get("rows", []):
        row = item["row"]
        meta = row.get("metadata", {}) or {}
        cell_lines: list[str] = []
        for group in row.get("pdf_cells", []) or []:
            texts = [
                str(c.get("text", "")).strip()
                for c in group
                if isinstance(c, dict) and str(c.get("text", "")).strip()
            ]
            if texts:
                cell_lines.append(" ".join(texts))
        pages.append(
            {
                "filename": str(meta.get("original_filename", "")),
                "category": str(meta.get("doc_category", "")),
                "text": "\n".join(cell_lines),
            }
        )
    return pages


def build_self_supervised_training_corpus(
    *,
    cache_dir: Path = LOCAL_CACHE_DIR,
    enron_rows: int = 2400,
    enron_start_offset: int = 100,
    doclaynet_pages: int = 80,
    max_pairs: int = 4200,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"self_sup_pairs_e{enron_rows}_d{doclaynet_pages}.json"
    if cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        pairs = [(str(p[0]), str(p[1])) for p in payload["pairs"][:max_pairs]]
        passages = [str(x) for x in payload["passages"]]
        return pairs, passages

    rng = random.Random(seed)
    chunk_cfg = ChunkingConfig(max_chars=750, overlap_chars=120, min_chunk_chars=60)

    enron_offsets = list(range(enron_start_offset, enron_start_offset + enron_rows, 100))
    raw_emails: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(_fetch_enron_batch, enron_offsets):
            raw_emails.extend(batch)

    doc_offsets = [i * 25 for i in range(max(1, doclaynet_pages // 8))]
    raw_pages: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(_fetch_doclaynet_train_batch, doc_offsets):
            raw_pages.extend(batch)

    seen_fps: set[str] = set()
    pairs: list[tuple[str, str]] = []
    passages: list[str] = []

    for idx, email in enumerate(raw_emails):
        cleaned = sanitize_office_text(email["body"], truncate_replies=True)
        if len(cleaned) < 80:
            continue
        fp = _canonical_fingerprint(cleaned)
        if fp in seen_fps:
            continue
        seen_fps.add(fp)

        subj = _clean_subject(email["subject"])
        doc_chunks = chunk_document(
            doc_id=f"tr_enron_{idx}",
            title=subj or "Memo",
            cleaned_text=cleaned,
            config=chunk_cfg,
        )
        for ch in doc_chunks[:2]:
            passage = compose_chunk_passage(
                ch.text, title=subj, heading_path=ch.heading_path
            )
            passages.append(passage)
            if len(subj) >= 8 and len(subj.split()) >= 2:
                pairs.append((subj, passage))
            span_q = _make_salient_span_query(ch.text, rng)
            if span_q and len(span_q) >= 15:
                pairs.append((span_q, passage))

    for idx, page in enumerate(raw_pages):
        cleaned = sanitize_office_text(page["text"])
        if len(cleaned) < 100:
            continue
        fp = _canonical_fingerprint(cleaned)
        if fp in seen_fps:
            continue
        seen_fps.add(fp)

        fname_tokens = " ".join(
            WORD_RE.findall(
                f"{page.get('category', '')} {page.get('filename', '').replace('_', ' ').replace('-', ' ')}"
            )
        )
        doc_chunks = chunk_document(
            doc_id=f"tr_doc_{idx}",
            title=fname_tokens or "Report",
            cleaned_text=cleaned,
            config=chunk_cfg,
        )
        for ch in doc_chunks[:4]:
            passage = compose_chunk_passage(
                ch.text, title=ch.title, heading_path=ch.heading_path
            )
            passages.append(passage)
            if ch.heading_path and len(ch.heading_path) >= 6:
                pairs.append((ch.heading_path, passage))
            elif fname_tokens and len(fname_tokens) >= 8:
                pairs.append((fname_tokens, passage))
            span_q = _make_salient_span_query(ch.text, rng)
            if span_q and len(span_q) >= 15:
                pairs.append((span_q, passage))

    rng.shuffle(pairs)
    dedup_pairs: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    for q, p in pairs:
        q_key = " ".join(q.lower().split())[:120]
        if q_key in seen_q:
            continue
        seen_q.add(q_key)
        dedup_pairs.append((q, p))

    cache_file.write_text(
        json.dumps(
            {"pairs": dedup_pairs, "passages": passages},
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    return dedup_pairs[:max_pairs], passages
