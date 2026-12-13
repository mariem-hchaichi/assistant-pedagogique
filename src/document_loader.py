"""Extraction du texte des documents de cours (PDF, TXT, MD).

Chaque document est transformé en une liste de `Page` qui conservent le numéro
de page et la section courante : ces métadonnées servent ensuite aux citations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF


@dataclass
class Page:
    text: str
    page: int          # numéro de page (1-indexé) ; 1 pour un fichier texte
    source: str        # nom du fichier
    section: str = ""  # titre de section (table des matières du PDF ou titre détecté)


def clean_text(text: str) -> str:
    """Nettoyage léger : césures de fin de ligne, espaces multiples, lignes vides."""
    text = text.replace("­", "")                 # trait d'union conditionnel
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # mot coupé en fin de ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_repeated_lines(pages: list[str]) -> list[str]:
    """Supprime en-têtes / pieds de page répétés sur plus de la moitié des pages."""
    if len(pages) < 4:
        return pages
    counts: dict[str, int] = {}
    for p in pages:
        for line in {l.strip() for l in p.splitlines() if l.strip()}:
            counts[line] = counts.get(line, 0) + 1
    repeated = {l for l, c in counts.items() if c > len(pages) / 2 and len(l) < 80}
    return ["\n".join(l for l in p.splitlines() if l.strip() not in repeated) for p in pages]


def _strip_page_numbers(text: str) -> str:
    """Retire les lignes qui ne contiennent qu'un numéro de page."""
    return "\n".join(l for l in text.splitlines() if not re.fullmatch(r"\s*(page\s*)?\d{1,4}\s*", l, re.I))


def load_pdf(path: str | Path, name: str | None = None) -> list[Page]:
    path = Path(path)
    name = name or path.name
    doc = fitz.open(path)
    raw = [doc[i].get_text("text") for i in range(doc.page_count)]
    raw = _strip_repeated_lines(raw)

    # Table des matières du PDF -> section active pour chaque page
    toc = doc.get_toc(simple=True)  # [[niveau, titre, page], ...]
    section_at: dict[int, str] = {}
    current = ""
    toc_by_page: dict[int, str] = {}
    for _level, title, page in toc:
        toc_by_page.setdefault(page, title.strip())
    for i in range(1, doc.page_count + 1):
        current = toc_by_page.get(i, current)
        section_at[i] = current

    pages = []
    for i, txt in enumerate(raw, start=1):
        txt = clean_text(_strip_page_numbers(txt))
        if txt:
            pages.append(Page(text=txt, page=i, source=name, section=section_at.get(i, "")))
    doc.close()
    return pages


def load_text(path: str | Path, name: str | None = None) -> list[Page]:
    path = Path(path)
    txt = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    return [Page(text=txt, page=1, source=name or path.name)] if txt else []


def load_document(path: str | Path, name: str | None = None) -> list[Page]:
    """Charge un document selon son extension."""
    suffix = Path(name or path).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path, name)
    if suffix in {".txt", ".md"}:
        return load_text(path, name)
    raise ValueError(f"Format non supporté : {suffix} (formats acceptés : .pdf, .txt, .md)")
