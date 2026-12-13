"""Découpage des pages en passages (chunks) avec chevauchement.

Stratégie récursive : on découpe d'abord par paragraphes, puis par phrases,
puis (en dernier recours) par mots, afin de ne jamais couper au milieu
d'une idée quand c'est évitable. Chaque chunk garde sa page et sa section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .document_loader import Page

_HEADING = re.compile(r"^(#{1,6}\s+.+|(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s+[A-ZÀ-Ý].{2,80})$")


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    page: int
    section: str = ""

    def citation(self) -> str:
        """Référence courte utilisée dans les réponses : [fichier, p. X]."""
        return f"[{self.source}, p. {self.page}]"


def _split_units(text: str, max_len: int) -> list[str]:
    """Découpe un texte en unités <= max_len (paragraphes > phrases > mots)."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_len:
            units.append(para)
            continue
        for sent in re.split(r"(?<=[.!?;:])\s+", para):
            if len(sent) <= max_len:
                units.append(sent)
            else:  # phrase très longue : découpe par mots
                words, cur = sent.split(), ""
                for w in words:
                    if len(cur) + len(w) + 1 > max_len and cur:
                        units.append(cur)
                        cur = w
                    else:
                        cur = f"{cur} {w}".strip()
                if cur:
                    units.append(cur)
    return units


def _tail(text: str, n: int) -> str:
    """Les n derniers caractères, recalés sur un début de mot."""
    if n <= 0 or len(text) <= n:
        return text if n > 0 else ""
    tail = text[-n:]
    space = tail.find(" ")
    return tail[space + 1:] if space != -1 else tail


def _detect_heading(text: str) -> str:
    for line in text.splitlines()[:3]:
        line = line.strip()
        if _HEADING.match(line):
            return line.lstrip("#").strip()
    return ""


def chunk_pages(pages: list[Page], chunk_size: int = 900, overlap: int = 150) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être strictement inférieur à chunk_size")
    chunks: list[Chunk] = []
    last_section: dict[str, str] = {}
    for page in pages:
        section = page.section or _detect_heading(page.text) or last_section.get(page.source, "")
        last_section[page.source] = section
        current = ""
        for unit in _split_units(page.text, chunk_size - overlap):
            heading = _detect_heading(unit)
            if current and len(current) + len(unit) + 1 > chunk_size:
                chunks.append(Chunk(len(chunks), current, page.source, page.page, section))
                current = _tail(current, overlap)
            if heading and not page.section:
                section = heading
                last_section[page.source] = section
            current = f"{current}\n{unit}".strip() if current else unit
        if current.strip():
            chunks.append(Chunk(len(chunks), current, page.source, page.page, section))
    return chunks
