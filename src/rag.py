"""Chatbot de questions-réponses RAG avec citations.

Étapes pour chaque question :
  1. Reformulation (si historique) : la question devient autonome
     ("et sa complexité ?" -> "Quelle est la complexité du tri fusion ?").
  2. Retrieval : top-k passages par similarité cosinus dans FAISS.
  3. Garde-fou hors-périmètre : si le meilleur score < seuil, on répond
     qu'on ne trouve pas l'information, sans appeler le LLM (pas d'hallucination).
  4. Génération : le LLM répond uniquement à partir des passages numérotés
     et cite [n] ; les numéros sont reliés à (fichier, page) dans l'interface.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .chunker import Chunk
from .llm import LLM
from . import prompts as P


@dataclass
class Answer:
    text: str
    sources: list[tuple[Chunk, float]] = field(default_factory=list)
    query: str = ""                 # question réellement utilisée pour la recherche
    out_of_scope: bool = False

    def cited_sources(self) -> list[tuple[int, Chunk, float]]:
        """Passages effectivement cités dans la réponse ([n])."""
        nums = {int(n) for n in re.findall(r"\[(\d+)\]", self.text)}
        return [(i, c, s) for i, (c, s) in enumerate(self.sources, 1) if i in nums]


def format_context(results: list[tuple[Chunk, float]]) -> str:
    blocks = []
    for i, (c, _s) in enumerate(results, 1):
        where = f"{c.source}, page {c.page}" + (f", section « {c.section} »" if c.section else "")
        blocks.append(f"[{i}] ({where})\n{c.text}")
    return "\n\n".join(blocks)


class RAGChat:
    def __init__(self, llm: LLM, retriever, top_k: int = 5, min_relevance: float = 0.78,
                 history_turns: int = 3):
        """`retriever(query, k)` renvoie une liste [(Chunk, score)]."""
        self.llm = llm
        self.retriever = retriever
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.history_turns = history_turns

    def condense(self, question: str, history: list[dict]) -> str:
        if not history:
            return question
        recent = history[-2 * self.history_turns:]
        hist = "\n".join(f"{'Étudiant' if m['role'] == 'user' else 'Assistant'} : {m['content'][:500]}"
                         for m in recent)
        out = self.llm.complete(P.CONDENSE_SYSTEM,
                                P.CONDENSE_USER.format(history=hist, question=question),
                                temperature=0.0, max_tokens=150)
        return out.strip().strip('"') or question

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        history = history or []
        query = self.condense(question, history)
        results = self.retriever(query, self.top_k)
        if not results or results[0][1] < self.min_relevance:
            return Answer(P.OUT_OF_SCOPE, results, query, out_of_scope=True)

        messages = [{"role": "system", "content": P.RAG_SYSTEM}]
        # On garde les derniers échanges pour la cohérence du dialogue
        for m in history[-2 * self.history_turns:]:
            messages.append({"role": m["role"], "content": m["content"]})
        messages.append({"role": "user",
                         "content": P.RAG_USER.format(context=format_context(results), question=question)})
        text = self.llm.chat(messages)
        not_found = text.lower().startswith("je ne trouve pas")
        return Answer(text, results, query, out_of_scope=not_found)
