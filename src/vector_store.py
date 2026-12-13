"""Base vectorielle FAISS (index exact par produit scalaire).

Avec des vecteurs normalisés, le produit scalaire est égal à la similarité
cosinus. Un index exact (IndexFlatIP) est largement suffisant pour quelques
milliers de passages (un cours de plusieurs centaines de pages).
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .chunker import Chunk


class VectorStore:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        assert len(chunks) == vectors.shape[0], "un vecteur par chunk"
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))
        self.chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, k: int = 5, sources: list[str] | None = None
               ) -> list[tuple[Chunk, float]]:
        """Renvoie les k passages les plus proches (chunk, score cosinus).

        `sources` permet de restreindre la recherche à certains documents.
        """
        if self.index.ntotal == 0:
            return []
        # on récupère plus de candidats si un filtre par document est appliqué
        n = self.index.ntotal if sources else min(k, self.index.ntotal)
        scores, ids = self.index.search(query_vec.reshape(1, -1).astype("float32"), n)
        results = []
        for i, s in zip(ids[0], scores[0]):
            if i < 0:
                continue
            c = self.chunks[i]
            if sources and c.source not in sources:
                continue
            results.append((c, float(s)))
            if len(results) == k:
                break
        return results

    def chunks_of(self, source: str) -> list[Chunk]:
        return [c for c in self.chunks if c.source == source]

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(c.source for c in self.chunks))

    # --- persistance ---
    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        (folder / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> "VectorStore":
        folder = Path(folder)
        index = faiss.read_index(str(folder / "index.faiss"))
        store = cls(index.d)
        store.index = index
        store.chunks = [Chunk(**d) for d in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
        return store
