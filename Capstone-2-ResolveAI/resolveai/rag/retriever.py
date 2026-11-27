"""Policy knowledge base: hybrid retrieval (ChromaDB dense + BM25) fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import chromadb
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "my", "i", "can", "what", "how", "do", "it"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class NomicEmbedder:
    """Ollama nomic-embed-text with its task prefixes (they measurably improve retrieval)."""

    def __init__(self, model: str, base_url: str):
        from langchain_ollama import OllamaEmbeddings

        self._emb = OllamaEmbeddings(model=model, base_url=base_url)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._emb.embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._emb.embed_query(f"search_query: {text}")


class FastEmbedder:
    """ONNX embeddings on CPU (no PyTorch, no server) - for free hosting where Ollama is not available."""

    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


@dataclass
class PolicyHit:
    chunk_id: str
    policy: str
    section: str
    text: str
    score: float


def chunk_policy(path: Path) -> list[dict]:
    """One chunk per '##' section (sections are short and self-contained; tables stay whole)."""
    text = path.read_text(encoding="utf-8")
    title = re.search(r"^#\s+(.+)$", text, re.M).group(1).replace("Zyrovo Retail - ", "").strip()
    chunks = []
    for i, part in enumerate(re.split(r"^##\s+", text, flags=re.M)[1:]):
        heading, _, body = part.partition("\n")
        body = body.strip()
        if body:
            chunks.append(
                {
                    "id": f"{path.stem}-{i}",
                    "policy": title,
                    "section": heading.strip(),
                    "text": f"[{title} > {heading.strip()}]\n{body}",
                }
            )
    return chunks


class PolicyRetriever:
    def __init__(self, chroma_dir: Path, policies_dir: Path, embedder: Embedder, collection: str = "zyrovo_policies"):
        chroma_dir.mkdir(parents=True, exist_ok=True)
        self.policies_dir = policies_dir
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection_name = collection
        self._col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
        self._lock = threading.Lock()
        self._rebuild_bm25()

    @classmethod
    def from_settings(cls, s) -> PolicyRetriever:
        if s.embed_provider == "fastembed":
            return cls(s.chroma_dir, s.policies_dir, FastEmbedder(s.fastembed_model), "zyrovo_policies_fastembed")
        return cls(s.chroma_dir, s.policies_dir, NomicEmbedder(s.embed_model, s.ollama_url))

    def _rebuild_bm25(self) -> None:
        data = self._col.get(include=["documents", "metadatas"])
        self._ids, self._docs, self._meta = data["ids"], data["documents"] or [], data["metadatas"] or []
        self._bm25 = BM25Okapi([tokenize(d) for d in self._docs]) if self._docs else None

    def index_policies(self) -> int:
        chunks = [c for p in sorted(self.policies_dir.glob("*.md")) for c in chunk_policy(p)]
        with self._lock:
            self._col.upsert(
                ids=[c["id"] for c in chunks],
                embeddings=self.embedder.embed_documents([c["text"] for c in chunks]),
                documents=[c["text"] for c in chunks],
                metadatas=[{"policy": c["policy"], "section": c["section"]} for c in chunks],
            )
            self._rebuild_bm25()
        return len(chunks)

    def count(self) -> int:
        return self._col.count()

    def search(self, query: str, k: int = 4, rrf_k: int = 60) -> list[PolicyHit]:
        if not self._docs:
            return []
        dense = self._col.query(query_embeddings=[self.embedder.embed_query(query)], n_results=min(8, len(self._docs)))
        dense_ids = dense["ids"][0]
        scores = self._bm25.get_scores(tokenize(query))
        sparse_ids = [
            self._ids[i] for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:8] if scores[i] > 0
        ]
        fused: dict[str, float] = {}
        for ranked in (dense_ids, sparse_ids):
            for rank, cid in enumerate(ranked, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        by_id = {cid: (doc, meta) for cid, doc, meta in zip(self._ids, self._docs, self._meta, strict=True)}
        hits = []
        for cid, score in sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]:
            doc, meta = by_id[cid]
            hits.append(PolicyHit(cid, meta["policy"], meta["section"], doc, round(score, 5)))
        return hits
