"""Génération de QCM à partir du cours, avec niveau de difficulté réglable.

Sélection des passages :
  - si un thème est donné : les passages les plus proches du thème (retrieval) ;
  - sinon : des passages répartis uniformément dans le document, pour couvrir
    tout le cours et pas seulement le début.
Le JSON renvoyé par le LLM est validé ; les questions mal formées sont écartées
et une seconde tentative est faite si le JSON est illisible.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .chunker import Chunk
from .llm import LLM, extract_json
from . import prompts as P

DIFFICULTIES = list(P.QUIZ_DIFFICULTY)


@dataclass
class Question:
    question: str
    options: list[str]
    answer_index: int
    explanation: str
    page: int | None = None

    @property
    def answer(self) -> str:
        return self.options[self.answer_index]


def spread_sample(chunks: list[Chunk], max_chars: int, seed: int | None = None) -> list[Chunk]:
    """Choisit des passages répartis sur tout le document (un par tranche)."""
    if not chunks:
        return []
    avg = max(1, sum(len(c.text) for c in chunks) // len(chunks))
    n = max(1, min(len(chunks), max_chars // avg))
    rng = random.Random(seed)
    step = len(chunks) / n
    picked = [chunks[min(len(chunks) - 1, int(i * step + rng.random() * step))] for i in range(n)]
    return list({c.id: c for c in picked}.values())  # sans doublons, ordre conservé


def _validate(raw: dict) -> Question | None:
    try:
        opts = [str(o).strip() for o in raw["options"]]
        idx = int(raw["answer_index"])
        q = str(raw["question"]).strip()
        if len(opts) != 4 or not 0 <= idx < 4 or not q or len(set(opts)) != 4:
            return None
        page = raw.get("page")
        return Question(q, opts, idx, str(raw.get("explanation", "")).strip(),
                        int(page) if isinstance(page, (int, float, str)) and str(page).isdigit() else None)
    except (KeyError, TypeError, ValueError):
        return None


def shuffle_options(q: Question, rng: random.Random) -> Question:
    """Mélange les options : évite que la bonne réponse soit toujours en position A."""
    order = list(range(4))
    rng.shuffle(order)
    return Question(q.question, [q.options[i] for i in order], order.index(q.answer_index),
                    q.explanation, q.page)


class QuizGenerator:
    def __init__(self, llm: LLM):
        self.llm = llm

    def generate(self, chunks: list[Chunk], n: int = 5, difficulty: str = "moyen",
                 topic: str | None = None, seed: int | None = None) -> list[Question]:
        if difficulty not in P.QUIZ_DIFFICULTY:
            raise ValueError(f"Difficulté inconnue : {difficulty}. Choix : {DIFFICULTIES}")
        context = "\n\n".join(f"[page {c.page}] {c.text}" for c in chunks)
        user = P.QUIZ_USER.format(
            context=context, n=n, difficulty=difficulty,
            difficulty_desc=P.QUIZ_DIFFICULTY[difficulty],
            topic_line=f"Les questions doivent porter sur le thème : {topic}." if topic else "",
        )
        rng = random.Random(seed)
        last_error = None
        for _attempt in range(2):
            raw = self.llm.complete(P.QUIZ_SYSTEM, user, temperature=0.5, max_tokens=2500)
            try:
                data = extract_json(raw)
            except ValueError as e:
                last_error = e
                continue
            items = data.get("questions", data) if isinstance(data, dict) else data
            questions = [q for q in (_validate(x) for x in items if isinstance(x, dict)) if q]
            if questions:
                return [shuffle_options(q, rng) for q in questions[:n]]
            last_error = ValueError("aucune question valide")
        raise RuntimeError(f"Le modèle n'a pas produit de quiz exploitable ({last_error}). Réessaie.")


def quiz_to_markdown(questions: list[Question], title: str = "Quiz") -> str:
    """Export texte du quiz avec son corrigé (pour téléchargement)."""
    letters = "ABCD"
    lines = [f"# {title}", ""]
    for i, q in enumerate(questions, 1):
        lines.append(f"**{i}. {q.question}**")
        lines += [f"- {letters[j]}) {o}" for j, o in enumerate(q.options)]
        lines.append("")
    lines += ["---", "## Corrigé", ""]
    for i, q in enumerate(questions, 1):
        page = f" (p. {q.page})" if q.page else ""
        lines.append(f"{i}. **{letters[q.answer_index]}** — {q.explanation}{page}")
    return "\n".join(lines)
