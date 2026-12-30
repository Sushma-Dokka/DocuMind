"""Hybrid retrieval: Chroma cosine search + BM25, merged by weighted Reciprocal Rank Fusion."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.ingest import DocumentStore

RRF_K = 60  # standard damping constant for Reciprocal Rank Fusion
SEMANTIC_WEIGHT = 1.0
KEYWORD_WEIGHT = 1.0
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from how in is it its of on or that the "
    "this to was were what when where which who why with".split()
)


@dataclass
class RetrievedChunk:
    """A chunk selected for the prompt, with the evidence for why it was chosen."""

    text: str
    metadata: dict[str, Any]
    score: float  # fused RRF score
    semantic_rank: Optional[int] = None
    similarity: Optional[float] = None  # cosine similarity
    keyword_rank: Optional[int] = None
    bm25_score: Optional[float] = None

    @property
    def method(self) -> str:
        if self.semantic_rank and self.keyword_rank:
            return "Hybrid (semantic + keyword)"
        if self.semantic_rank:
            return "Semantic"
        return "Keyword (BM25)" if self.keyword_rank else "Document overview"

    @property
    def tag(self) -> str:
        if "page" in self.metadata:
            return f"p. {self.metadata['page']}"
        return str(self.metadata.get("media_type", "text"))

    @property
    def citation(self) -> str:
        return f"[{self.metadata['source']}, {self.tag}]"

    def to_dict(self) -> dict[str, Any]:
        """Plain data for st.session_state and the sources drawer."""
        return {
            "text": self.text,
            "metadata": dict(self.metadata),
            "source": self.metadata["source"],
            "tag": self.tag,
            "citation": self.citation,
            "method": self.method,
            "score": self.score,
            "semantic_rank": self.semantic_rank,
            "similarity": self.similarity,
            "keyword_rank": self.keyword_rank,
            "bm25_score": self.bm25_score,
        }


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; codes such as 'ERR-4042' are kept whole AND split into parts."""
    tokens: list[str] = []
    for match in _TOKEN.findall(text.lower()):
        parts = re.split(r"[-_./]", match)
        tokens.append(match)
        if len(parts) > 1:
            tokens.extend(parts)
    return [t for t in tokens if t not in _STOPWORDS]


class HybridRetriever:
    """Combines semantic and keyword rankings over the same stored chunks."""

    def __init__(self, store: DocumentStore) -> None:
        self.store = store
        self._cache: tuple[int, list[Document], list[set[str]], Optional[BM25Okapi]] | None = None

    def _keyword_index(self) -> tuple[list[Document], list[set[str]], Optional[BM25Okapi]]:
        """Build the BM25 index from Chroma, rebuilding only after the store changes."""
        if self._cache is None or self._cache[0] != self.store.revision:
            documents = self.store.all_chunks()
            # The filename is searchable too, so "what is in budget.pdf" works.
            corpus = [tokenize(f"{d.metadata['source']} {d.page_content}") for d in documents]
            index = BM25Okapi(corpus) if any(corpus) else None
            self._cache = (self.store.revision, documents, [set(c) for c in corpus], index)
        return self._cache[1], self._cache[2], self._cache[3]

    def overview(self, limit: int, sources: Optional[Sequence[str]] = None) -> list[RetrievedChunk]:
        """Chunks spread evenly over every document, for summary-style questions."""
        by_source: dict[str, list[Document]] = {}
        for doc in sorted(self._keyword_index()[0], key=lambda d: d.metadata["chunk_index"]):
            if not sources or doc.metadata["source"] in sources:
                by_source.setdefault(doc.metadata["source"], []).append(doc)
        if not by_source:
            return []
        share = max(1, limit // len(by_source))
        picked: list[Document] = []
        for docs in by_source.values():
            count = min(share, len(docs))
            picked += [docs[i * len(docs) // count] for i in range(count)]
        return [RetrievedChunk(d.page_content, d.metadata, 0.0) for d in picked[:limit]]

    def retrieve(
        self, query: str, top_k: int = 5, sources: Optional[Sequence[str]] = None
    ) -> list[RetrievedChunk]:
        documents, token_sets, index = self._keyword_index()
        if not documents or not query.strip():
            return []
        pool = min(len(documents), max(top_k * 4, 20))  # candidates per retriever
        found: dict[str, RetrievedChunk] = {}

        def candidate(doc: Document) -> RetrievedChunk:
            key = doc.metadata["chunk_id"]
            if key not in found:
                found[key] = RetrievedChunk(doc.page_content, doc.metadata, 0.0)
            return found[key]

        semantic = self.store.vectorstore.similarity_search_with_score(
            query, k=pool, filter={"source": {"$in": list(sources)}} if sources else None
        )
        for rank, (doc, distance) in enumerate(semantic, start=1):
            chunk = candidate(doc)
            chunk.semantic_rank, chunk.similarity = rank, 1.0 - float(distance)
            chunk.score += SEMANTIC_WEIGHT / (RRF_K + rank)

        query_tokens = tokenize(query)
        if index is not None and query_tokens:
            scores = index.get_scores(query_tokens)
            # Require real term overlap: BM25 IDF can be <= 0 on very small corpora.
            matches = [i for i, tokens in enumerate(token_sets) if tokens & set(query_tokens)
                       and (not sources or documents[i].metadata["source"] in sources)]
            matches.sort(key=lambda i: scores[i], reverse=True)
            for rank, i in enumerate(matches[:pool], start=1):
                chunk = candidate(documents[i])
                chunk.keyword_rank, chunk.bm25_score = rank, float(scores[i])
                chunk.score += KEYWORD_WEIGHT / (RRF_K + rank)

        return sorted(found.values(), key=lambda c: c.score, reverse=True)[:top_k]
