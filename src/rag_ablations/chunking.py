"""Chunking strategies, and the wrapper that makes them measurable.

Chunking is the RAG design choice most often decided by copying a tutorial's
`chunk_size=512, overlap=50`. It is a benchmark variable here.

Measuring it needs care. Chunking changes the *unit of retrieval*, but the
relevance judgments are written against whole documents, so scoring chunks
directly would compare against the wrong ground truth. `Chunked` therefore
retrieves chunks and pools them back to document level with a max, on the rule
that a document is as relevant as its best passage. That is both the standard
approach and the one that keeps every row scored against the same qrels.
"""

from __future__ import annotations

import re
from collections.abc import Callable

Chunker = Callable[[str], list[str]]

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _starts(length: int, size: int, step: int) -> range:
    """Where each window begins, ending with the first one that reaches the end.

    Stepping on past that point only adds windows that sit inside the previous
    one. They add no text, and they count the closing words of every document
    twice in the document frequencies and the average length BM25 scores with.
    """
    return range(0, max(length - size, 0) + step, step)


def whole_document(text: str) -> list[str]:
    """No chunking: the control condition."""
    return [text]


def fixed_window(size: int = 128, overlap: int = 32) -> Chunker:
    """Fixed-length word windows with a sliding overlap.

    Overlap exists to stop a passage that straddles a boundary from being split
    across two chunks and diluted in both. It costs index size proportionally.
    """
    if size < 1:
        raise ValueError("size must be at least 1 word")
    if overlap < 0:
        raise ValueError("overlap must not be negative, or words between windows are skipped")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size, or the window never advances")

    def chunk(text: str) -> list[str]:
        words = text.split()
        if len(words) <= size:
            return [text]
        return [" ".join(words[i : i + size]) for i in _starts(len(words), size, size - overlap)]

    return chunk


def sentences(per_chunk: int = 3, stride: int = 2) -> Chunker:
    """Sentence-aligned windows.

    Respecting sentence boundaries avoids cutting mid-clause, which matters
    more for a bi-encoder than for BM25: a truncated clause changes the
    embedding, while bag-of-words scoring barely notices.
    """
    if per_chunk < 1:
        raise ValueError("per_chunk must be at least 1 sentence")
    if stride < 1:
        raise ValueError("stride must be at least 1 sentence, or the window never advances")
    if stride > per_chunk:
        raise ValueError("stride must not exceed per_chunk, or sentences between windows are skipped")

    def chunk(text: str) -> list[str]:
        parts = [s for s in _SENTENCE.split(text) if s.strip()]
        if len(parts) <= per_chunk:
            return [text]
        return [" ".join(parts[i : i + per_chunk]) for i in _starts(len(parts), per_chunk, stride)]

    return chunk


class Chunked:
    """Retrieve over chunks, report results at document level."""

    def __init__(self, retriever, chunker: Chunker, *, name: str | None = None) -> None:
        self.retriever = retriever
        self.chunker = chunker
        self.name = name or f"{getattr(retriever, 'name', 'retriever')} + chunking"
        self._parent: list[str] = []
        self.chunks_per_doc = 0.0

    def index(self, doc_ids: list[str], texts: list[str]) -> "Chunked":
        chunk_ids, chunk_texts, parents = [], [], []
        for doc_id, text in zip(doc_ids, texts):
            for i, piece in enumerate(self.chunker(text)):
                chunk_ids.append(f"{doc_id}#{i}")
                chunk_texts.append(piece)
                parents.append(doc_id)

        self._parent = parents
        self.chunks_per_doc = len(chunk_ids) / max(len(doc_ids), 1)
        self._index = {cid: parent for cid, parent in zip(chunk_ids, parents)}
        self.retriever.index(chunk_ids, chunk_texts)
        return self

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        # Over-retrieve: several chunks of the same document collapse into one
        # result, so asking for exactly k chunks would return fewer than k
        # documents and silently depress recall.
        best: dict[str, float] = {}
        for chunk_id, score in self.retriever.search(query, k=k * 4):
            parent = self._index.get(chunk_id, chunk_id)
            if score > best.get(parent, float("-inf")):
                best[parent] = score

        return sorted(best.items(), key=lambda kv: -kv[1])[:k]
