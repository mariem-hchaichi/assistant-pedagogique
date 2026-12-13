"""Façade qui relie tous les modules : c'est le seul point d'entrée utilisé
par l'interface Streamlit et les scripts.

    Document -> Pages -> Chunks -> Embeddings -> FAISS
                  |                                |
              Résumés                       Retrieval -> Chat RAG / Quiz
"""
from __future__ import annotations

import time
from pathlib import Path

from .chunker import Chunk, chunk_pages
from .config import Settings, settings as default_settings
from .document_loader import Page, load_document
from .llm import LLM
from .quiz import Question, QuizGenerator, spread_sample
from .rag import Answer, RAGChat
from .summarizer import Summarizer
from .vector_store import VectorStore


class Assistant:
    def __init__(self, cfg: Settings | None = None, embedder=None, llm: LLM | None = None):
        self.cfg = cfg or default_settings
        if embedder is None:
            from .embeddings import get_embedder
            embedder = get_embedder(self.cfg.embedding_model)
        self.embedder = embedder
        self.llm = llm or LLM()
        self.store: VectorStore | None = None
        self.pages: dict[str, list[Page]] = {}
        self.summarizer = Summarizer(self.llm, self.cfg.summary_group_chars)
        self.quizzer = QuizGenerator(self.llm)
        self.chat = RAGChat(self.llm, self.retrieve, self.cfg.top_k, self.cfg.min_relevance)
        self.active_sources: list[str] | None = None  # None = tous les documents

    def set_llm(self, llm: LLM) -> None:
        """Change de modèle à chaud (ex. depuis la barre latérale de l'interface)."""
        self.llm = self.summarizer.llm = self.quizzer.llm = self.chat.llm = llm

    # ---------------------------------------------------------- indexation
    def add_document(self, path: str | Path, name: str | None = None) -> dict:
        """Charge, découpe et indexe un document. Renvoie des statistiques."""
        t0 = time.perf_counter()
        name = name or Path(path).name
        if name in self.pages:
            return {"source": name, "skipped": True}
        pages = load_document(path, name)
        if not pages:
            raise ValueError(f"Aucun texte extractible dans {name} (PDF scanné ? essaie un PDF texte).")
        chunks = chunk_pages(pages, self.cfg.chunk_size, self.cfg.chunk_overlap)
        offset = len(self.store.chunks) if self.store else 0
        for c in chunks:
            c.id += offset
        vectors = self.embedder.embed_passages([c.text for c in chunks])
        if self.store is None:
            self.store = VectorStore(vectors.shape[1])
        self.store.add(chunks, vectors)
        self.pages[name] = pages
        return {"source": name, "pages": len(pages), "chunks": len(chunks),
                "chars": sum(len(p.text) for p in pages), "seconds": round(time.perf_counter() - t0, 1)}

    @property
    def sources(self) -> list[str]:
        return list(self.pages)

    # ---------------------------------------------------------- retrieval
    def retrieve(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if self.store is None:
            return []
        qv = self.embedder.embed_query(query)
        return self.store.search(qv, k, self.active_sources)

    # ---------------------------------------------------------- fonctions
    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        return self.chat.ask(question, history)

    def summarize(self, source: str, level: str = "moyen", progress=None) -> str:
        return self.summarizer.summarize(source, self.pages[source], level, progress)

    def quiz(self, source: str, n: int = 5, difficulty: str = "moyen",
             topic: str | None = None, max_context_chars: int = 9000, seed: int | None = None
             ) -> list[Question]:
        if topic:
            k = max(4, max_context_chars // self.cfg.chunk_size)
            old = self.active_sources
            self.active_sources = [source]
            try:
                chunks = [c for c, _ in self.retrieve(topic, k)]
            finally:
                self.active_sources = old
            chunks.sort(key=lambda c: c.id)
        else:
            chunks = spread_sample(self.store.chunks_of(source), max_context_chars, seed)
        return self.quizzer.generate(chunks, n, difficulty, topic, seed)
