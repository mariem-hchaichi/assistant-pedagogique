"""Résumés à trois niveaux (court, moyen, détaillé) par approche map-reduce.

1. MAP    : le document est divisé en groupes de pages (~6000 caractères) ;
            chaque groupe est condensé en notes de révision.
2. REDUCE : les notes de tout le document sont combinées en un résumé final
            dont la longueur dépend du niveau demandé.

Les notes intermédiaires (MAP) sont mises en cache : générer les trois niveaux
pour un même document ne coûte qu'un seul passage MAP.
"""
from __future__ import annotations

from .document_loader import Page
from .llm import LLM
from . import prompts as P

LEVELS = list(P.SUMMARY_LEVELS)


def group_pages(pages: list[Page], max_chars: int) -> list[list[Page]]:
    """Regroupe des pages consécutives sans dépasser max_chars par groupe."""
    groups, cur, size = [], [], 0
    for p in pages:
        if cur and size + len(p.text) > max_chars:
            groups.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += len(p.text)
    if cur:
        groups.append(cur)
    return groups


def _pages_label(group: list[Page]) -> str:
    a, b = group[0].page, group[-1].page
    return str(a) if a == b else f"{a}-{b}"


class Summarizer:
    def __init__(self, llm: LLM, group_chars: int = 6000):
        self.llm = llm
        self.group_chars = group_chars
        self._notes_cache: dict[str, str] = {}

    def notes(self, title: str, pages: list[Page], progress=None) -> str:
        if title in self._notes_cache:
            return self._notes_cache[title]
        groups = group_pages(pages, self.group_chars)
        parts = []
        for i, g in enumerate(groups):
            if progress:
                progress(i / len(groups), f"Lecture des pages {_pages_label(g)}…")
            text = "\n\n".join(p.text[: self.group_chars] for p in g)
            out = self.llm.complete(P.SUMMARY_MAP_SYSTEM,
                                    P.SUMMARY_MAP_USER.format(pages=_pages_label(g), text=text),
                                    temperature=0.1)
            parts.append(f"(pages {_pages_label(g)})\n{out}")
        notes = "\n\n".join(parts)
        self._notes_cache[title] = notes
        return notes

    def summarize(self, title: str, pages: list[Page], level: str = "moyen", progress=None) -> str:
        if level not in P.SUMMARY_LEVELS:
            raise ValueError(f"Niveau inconnu : {level}. Choix : {LEVELS}")
        notes = self.notes(title, pages, progress)
        if progress:
            progress(0.95, "Rédaction du résumé…")
        return self.llm.complete(
            P.SUMMARY_REDUCE_SYSTEM,
            P.SUMMARY_REDUCE_USER.format(title=title, notes=notes,
                                         level_instruction=P.SUMMARY_LEVELS[level]),
            temperature=0.3,
            max_tokens=2000 if level == "détaillé" else 900,
        )
