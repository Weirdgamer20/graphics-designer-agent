"""Vector embedding RAG pipeline for The Fundamentals of Graphic Design."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding

ROOT_DIR = Path(__file__).resolve().parent.parent
PAGES_PATH = ROOT_DIR / "data" / "book_pages.json"
STORE_DIR = ROOT_DIR / "data" / "vector_store"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

_WORD_RE = re.compile(r"[a-z0-9]{2,}")


@dataclass(frozen=True)
class DesignChunk:
    """A single semantically coherent chunk from the graphic design textbook."""

    chunk_id: str
    chapter: str
    section: str
    page_start: int
    page_end: int
    text: str


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved chunk with combined similarity score."""

    chunk: DesignChunk
    score: float
    dense_score: float
    lexical_score: float


def _split_paragraphs(text: str) -> list[str]:
    """Split cleaned page text into non-empty paragraphs."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def chunk_book_pages(
    pages: list[dict[str, Any]],
    max_chars: int = 950,
    overlap_chars: int = 160,
    min_chars: int = 80,
) -> list[DesignChunk]:
    """Chunk book pages while respecting chapter/section boundaries."""
    excluded_chapters = {
        "Title Page",
        "Copyright",
        "Contents",
        "Index",
        "Acknowledgements",
        "Back Cover",
    }
    # Group consecutive pages that share the same (chapter, section)
    section_groups: list[dict[str, Any]] = []
    for page in pages:
        if page.get("chapter") in excluded_chapters:
            continue
        text = page.get("text", "").strip()
        if len(text) < 40:
            continue
        key = (page["chapter"], page["section"])
        if section_groups and section_groups[-1]["key"] == key:
            section_groups[-1]["pages"].append(page)
        else:
            section_groups.append({"key": key, "pages": [page]})

    chunks: list[DesignChunk] = []
    chunk_counter = 0

    for group in section_groups:
        chapter, section = group["key"]
        # Build paragraph stream tagged with page numbers
        para_items: list[tuple[int, str]] = []
        for p in group["pages"]:
            for para in _split_paragraphs(p["text"]):
                para_items.append((p["page"], para))

        if not para_items:
            continue

        buffer_paras: list[tuple[int, str]] = []
        buffer_len = 0

        def flush_buffer() -> None:
            nonlocal chunk_counter
            if not buffer_paras:
                return
            combined = "\n\n".join(text for _, text in buffer_paras).strip()
            if len(combined) < min_chars:
                return
            chunk_counter += 1
            chunks.append(
                DesignChunk(
                    chunk_id=f"fogd_{chunk_counter:04d}",
                    chapter=chapter,
                    section=section,
                    page_start=buffer_paras[0][0],
                    page_end=buffer_paras[-1][0],
                    text=combined,
                )
            )

        for page_num, para in para_items:
            # If a single paragraph is larger than max_chars, split by sentences
            if len(para) > max_chars:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                for sent in sentences:
                    if buffer_len + len(sent) + 1 > max_chars and buffer_paras:
                        flush_buffer()
                        # Keep tail overlap
                        tail: list[tuple[int, str]] = []
                        tail_len = 0
                        for item in reversed(buffer_paras):
                            if tail_len + len(item[1]) > overlap_chars and tail:
                                break
                            tail.insert(0, item)
                            tail_len += len(item[1]) + 2
                        buffer_paras = tail
                        buffer_len = sum(len(t) + 2 for _, t in buffer_paras)
                    buffer_paras.append((page_num, sent))
                    buffer_len += len(sent) + 1
                continue

            if buffer_len + len(para) + 2 > max_chars and buffer_paras:
                flush_buffer()
                tail = []
                tail_len = 0
                for item in reversed(buffer_paras):
                    if tail_len + len(item[1]) > overlap_chars and tail:
                        break
                    tail.insert(0, item)
                    tail_len += len(item[1]) + 2
                buffer_paras = tail
                buffer_len = sum(len(t) + 2 for _, t in buffer_paras)

            buffer_paras.append((page_num, para))
            buffer_len += len(para) + 2

        flush_buffer()

    return chunks


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows of a 2D float32 array to unit L2 norm."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def build_vector_store(
    pages_path: Path = PAGES_PATH,
    store_dir: Path = STORE_DIR,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Chunk the extracted PDF pages, embed them, and persist the vector store."""
    if not pages_path.exists():
        raise FileNotFoundError(f"Extracted pages file not found: {pages_path}")

    pages = json.loads(pages_path.read_text(encoding="utf-8"))
    chunks = chunk_book_pages(pages)
    if not chunks:
        raise ValueError("No chunks were produced from the PDF pages.")

    embedder = TextEmbedding(model_name=model_name)
    # Prefix with section context so embeddings capture topical hierarchy
    texts_to_embed = [
        f"Chapter: {c.chapter} | Section: {c.section}\n{c.text}" for c in chunks
    ]
    raw_vecs = np.array(list(embedder.embed(texts_to_embed)), dtype=np.float32)
    norm_vecs = _l2_normalize(raw_vecs)

    store_dir.mkdir(parents=True, exist_ok=True)
    np.save(store_dir / "embeddings.npy", norm_vecs)
    (store_dir / "chunks.json").write_text(
        json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest = {
        "source_pdf": "epdf-pub_the-fundamentals-of-graphic-design.pdf",
        "embedding_model": model_name,
        "num_chunks": len(chunks),
        "embedding_dim": int(norm_vecs.shape[1]),
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (store_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


class GraphicDesignRAG:
    """Hybrid dense + lexical retriever over The Fundamentals of Graphic Design."""

    def __init__(self, store_dir: Path = STORE_DIR) -> None:
        self.store_dir = store_dir
        manifest_path = store_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Vector store not built yet at {store_dir}. Run build_vector_store() first."
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.embeddings = np.load(store_dir / "embeddings.npy")
        raw_chunks = json.loads((store_dir / "chunks.json").read_text(encoding="utf-8"))
        self.chunks = [DesignChunk(**item) for item in raw_chunks]
        self._embedder = TextEmbedding(model_name=self.manifest["embedding_model"])
        self._doc_tokens = [
            Counter(_WORD_RE.findall(f"{c.chapter} {c.section} {c.text}".lower()))
            for c in self.chunks
        ]
        self._idf = self._compute_idf()

    def _compute_idf(self) -> dict[str, float]:
        n_docs = len(self._doc_tokens)
        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            for term in tokens:
                df[term] += 1
        return {
            term: math.log((n_docs + 1) / (freq + 1)) + 1.0
            for term, freq in df.items()
        }

    def _lexical_scores(self, query: str) -> np.ndarray:
        q_terms = _WORD_RE.findall(query.lower())
        if not q_terms:
            return np.zeros(len(self.chunks), dtype=np.float32)

        scores = np.zeros(len(self.chunks), dtype=np.float32)
        for idx, doc_tf in enumerate(self._doc_tokens):
            score = 0.0
            for term in q_terms:
                if term in doc_tf:
                    tf = 1.0 + math.log(doc_tf[term])
                    score += tf * self._idf.get(term, 1.0)
            scores[idx] = score

        max_score = float(scores.max())
        if max_score > 0:
            scores /= max_score
        return scores

    def search(
        self,
        query: str,
        top_k: int = 5,
        dense_weight: float = 0.78,
        chapter_filter: str | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve top_k graphic design chunks using hybrid dense + lexical scoring."""
        q_vec = np.array(list(self._embedder.embed([query])), dtype=np.float32)
        q_vec = _l2_normalize(q_vec)[0]

        dense_scores = self.embeddings @ q_vec
        lexical_scores = self._lexical_scores(query)
        combined = dense_weight * dense_scores + (1.0 - dense_weight) * lexical_scores

        ranked_indices = np.argsort(combined)[::-1]
        results: list[RetrievalResult] = []
        for idx in ranked_indices:
            chunk = self.chunks[int(idx)]
            if chapter_filter and chapter_filter.lower() not in chunk.chapter.lower():
                continue
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=float(combined[idx]),
                    dense_score=float(dense_scores[idx]),
                    lexical_score=float(lexical_scores[idx]),
                )
            )
            if len(results) >= top_k:
                break
        return results


if __name__ == "__main__":
    info = build_vector_store()
    print("Built vector store:", json.dumps(info, indent=2))
    rag = GraphicDesignRAG()
    for test_q in [
        "typography hierarchy contrast legibility on screen",
        "colour theory complementary contrast attention",
        "semiotics visual metaphor wit humour layers of meaning",
    ]:
        print(f"\n=== Query: {test_q} ===")
        hits = rag.search(test_q, top_k=3)
        for h in hits:
            print(
                f"  [{h.score:.3f}] {h.chunk.chapter} > {h.chunk.section} (pp. {h.chunk.page_start}-{h.chunk.page_end})"
            )
            print(f"    {h.chunk.text[:180].replace(chr(10), ' ')}...")
