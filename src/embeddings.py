"""Calcul des embeddings avec Sentence-Transformers.

Modèle par défaut : intfloat/multilingual-e5-small (multilingue, 384 dimensions,
~470 Mo, tourne sur CPU). Les modèles E5 attendent les préfixes
"query: " pour les questions et "passage: " pour les documents.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


class Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # import paresseux (lourd)

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.is_e5 = "e5" in model_name.lower()

    def _encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,   # vecteurs unitaires -> produit scalaire = cosinus
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vecs.astype("float32")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        prefix = "passage: " if self.is_e5 else ""
        return self._encode([prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        prefix = "query: " if self.is_e5 else ""
        return self._encode([prefix + text])[0]


@lru_cache(maxsize=2)
def get_embedder(model_name: str) -> Embedder:
    """Charge le modèle une seule fois par processus."""
    return Embedder(model_name)
