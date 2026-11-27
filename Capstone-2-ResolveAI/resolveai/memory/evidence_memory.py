"""Evidence memory for the knowledge agent (agentic-RAG shortcut).

The expensive part of answering a policy question is the agentic loop: rewrite the query, retrieve,
let an LLM grade the excerpt, maybe retry. Once a question has GRADED, RELEVANT policy evidence, a
semantically similar question can reuse that evidence and skip the loop.

What is remembered is the evidence (policy excerpts), never the reply: the reply is always composed
fresh for the current customer, so nothing personal can leak between customers.

Every memory is stamped with the policy-corpus fingerprint. Edit a policy document and re-index,
and all older memories stop matching - no stale answers after a policy change.

Stored in a ChromaDB collection next to the policy index (same embedder, cosine space).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path


def policy_fingerprint(policies_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(policies_dir.glob("*.md")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


class EvidenceMemory:
    def __init__(
        self,
        client,
        embedder,
        policy_version: str,
        min_similarity: float = 0.95,
        ttl_s: int = 7 * 86400,
        collection: str = "evidence_memory",
    ):
        self.embedder = embedder
        self.policy_version = policy_version
        self.min_similarity = min_similarity
        self.ttl_s = ttl_s
        self._col = client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
        self._lock = threading.Lock()

    @classmethod
    def for_retriever(cls, retriever, settings) -> EvidenceMemory:
        return cls(
            retriever.client,
            retriever.embedder,
            policy_fingerprint(settings.policies_dir),
            settings.memory_min_similarity,
            settings.memory_ttl_s,
            collection=f"{retriever.collection_name}_evidence",
        )

    def recall(self, question: str) -> list[dict] | None:
        """Policy evidence remembered for a near-identical question under the CURRENT policy version."""
        if self._col.count() == 0:
            return None
        res = self._col.query(
            query_embeddings=[self.embedder.embed_query(question)],
            n_results=1,
            where={"$and": [{"policy_version": self.policy_version}, {"stored_at": {"$gte": time.time() - self.ttl_s}}]},
            include=["metadatas", "distances"],
        )
        if not res["ids"] or not res["ids"][0]:
            return None
        similarity = 1.0 - res["distances"][0][0]  # cosine distance -> similarity
        if similarity < self.min_similarity:
            return None
        return json.loads(res["metadatas"][0][0]["evidence"])

    def remember(self, question: str, evidence: list[dict]) -> None:
        key = hashlib.sha1(f"{self.policy_version}:{question.strip().lower()}".encode()).hexdigest()
        with self._lock:
            self._col.upsert(
                ids=[key],
                embeddings=[self.embedder.embed_query(question)],
                documents=[question],
                metadatas=[{"policy_version": self.policy_version, "stored_at": time.time(), "evidence": json.dumps(evidence)}],
            )

    def forget_all(self) -> int:
        with self._lock:
            ids = self._col.get()["ids"]
            if ids:
                self._col.delete(ids=ids)
        return len(ids)

    def size(self) -> int:
        return self._col.count()
