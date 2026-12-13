"""Tests du pipeline sans réseau : embeddings et LLM sont remplacés par des
doublures déterministes, ce qui permet de vérifier toute la logique
(extraction, découpage, index, retrieval, garde-fou, quiz, résumés).

Lancement : pytest -q
"""
import json
import math
import re
import sys
import unicodedata
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assistant import Assistant  # noqa: E402
from src.chunker import chunk_pages, _tail  # noqa: E402
from src.config import Settings  # noqa: E402
from src.document_loader import Page, load_document  # noqa: E402
from src.llm import extract_json  # noqa: E402
from src.quiz import quiz_to_markdown, spread_sample  # noqa: E402
from src.rag import Answer  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

SAMPLE = ROOT / "data" / "sample" / "cours_intro_nlp.pdf"
STOP = set("le la les de des du un une et en est a l d qu que qui quel quelle quels quelles ce "
           "pour par sur dans au aux on se sa son ses il elle comment pourquoi entre avec".split())


# ------------------------------------------------------------------ doublures
class HashEmbedder:
    """Sac de mots haché + normalisé : assez bon pour retrouver la bonne page."""
    dim = 512

    @staticmethod
    def _tok(t):
        t = unicodedata.normalize("NFKD", t.lower())
        t = "".join(ch for ch in t if not unicodedata.combining(ch))
        return [w[:6] for w in re.findall(r"[a-z0-9_]+", t) if w not in STOP and len(w) > 1]

    def _vec(self, t):
        v = np.zeros(self.dim, dtype="float32")
        for w in self._tok(t):
            v[zlib.crc32(w.encode()) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    """Renvoie des réponses plausibles selon le type de prompt et garde un journal."""
    def __init__(self, quiz_payload=None):
        self.calls = []
        self.quiz_payload = quiz_payload

    def chat(self, messages, **kw):
        self.calls.append(messages)
        system, user = messages[0]["content"], messages[-1]["content"]
        if "QCM" in system:
            return self.quiz_payload or "```json\n" + json.dumps({"questions": [
                {"question": f"Question {i} ?", "options": [f"bonne {i}", f"faux a{i}", f"faux b{i}", f"faux c{i}"],
                 "answer_index": 0, "explanation": "Voir le cours.", "page": i} for i in range(1, 6)]}) + "\n```"
        if "Reformule" in system:
            return "Quelle est la différence entre CBOW et Skip-gram ?"
        if "notes de révision" in system:
            return "- note"
        if "résumés de cours" in system:
            return "Résumé : " + user[-40:]
        return "D'après le cours, voici la réponse [1]."

    def complete(self, system, user, **kw):
        return self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)


@pytest.fixture(scope="module")
def assistant():
    if not SAMPLE.exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_pdf.py")], cwd=ROOT, check=True)
    cfg = Settings()
    cfg.min_relevance = 0.15  # échelle propre au HashEmbedder
    a = Assistant(cfg, embedder=HashEmbedder(), llm=FakeLLM())
    a.add_document(SAMPLE)
    return a


# ------------------------------------------------------------------ extraction & chunks
def test_loader_reads_pages_and_toc():
    pages = load_document(SAMPLE)
    assert len(pages) == 6
    assert pages[2].section.startswith("3. Représentations")
    assert "Cours d'exemple" not in pages[0].text      # en-tête répété supprimé
    assert not pages[0].text.strip().endswith("\n1")    # numéro de page supprimé


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Phrase numéro {i} du cours." for i in range(200))
    chunks = chunk_pages([Page(text, 1, "x.txt")], chunk_size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 for c in chunks)
    # chevauchement : la fin d'un chunk réapparaît au début du suivant
    for a, b in zip(chunks, chunks[1:]):
        assert b.text.startswith(_tail(a.text, 60)[:20])


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_pages([Page("abc", 1, "x")], chunk_size=100, overlap=100)


# ------------------------------------------------------------------ retrieval
@pytest.mark.parametrize("question,page", [
    ("Comment calcule-t-on l'IDF ?", 3),
    ("Quelle est la différence entre CBOW et Skip-gram ?", 4),
    ("Pourquoi divise-t-on par la racine de d_k dans l'attention ?", 5),
    ("Quelles sont les étapes d'indexation du RAG avec FAISS ?", 6),
    ("Différence entre racinisation et lemmatisation", 2),
])
def test_retrieval_finds_right_page(assistant, question, page):
    pages = [c.page for c, _ in assistant.retrieve(question, 3)]
    assert page in pages


def test_vector_store_roundtrip(assistant, tmp_path):
    assistant.store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.index.ntotal == assistant.store.index.ntotal
    q = assistant.embedder.embed_query("Word2Vec Skip-gram")
    assert [c.id for c, _ in loaded.search(q, 3)] == [c.id for c, _ in assistant.store.search(q, 3)]


def test_source_filter(assistant):
    assistant.active_sources = ["autre.pdf"]
    try:
        assert assistant.retrieve("IDF", 3) == []
    finally:
        assistant.active_sources = None


# ------------------------------------------------------------------ chat
def test_chat_answers_with_citations(assistant):
    ans = assistant.ask("Comment calcule-t-on l'IDF ?")
    assert not ans.out_of_scope
    assert ans.cited_sources()[0][0] == 1
    prompt = assistant.llm.calls[-1][-1]["content"]
    assert "[1] (cours_intro_nlp.pdf, page" in prompt


def test_chat_refuses_out_of_scope_without_calling_llm(assistant):
    n = len(assistant.llm.calls)
    ans = assistant.ask("Recette de la pâte à crêpes au beurre salé")
    assert ans.out_of_scope
    assert ans.text.startswith("Je ne trouve pas")
    assert len(assistant.llm.calls) == n  # aucun appel LLM : pas d'hallucination possible


def test_follow_up_question_is_condensed(assistant):
    history = [{"role": "user", "content": "Parle-moi de Word2Vec"},
               {"role": "assistant", "content": "Word2Vec a deux architectures [1]."}]
    ans = assistant.ask("Et quelle est la différence entre les deux ?", history)
    assert "CBOW" in ans.query
    assert any(c.page == 4 for c, _ in ans.sources)


def test_cited_sources_parsing():
    a = Answer("Texte [2] et [3][2].", sources=[("c1", .9), ("c2", .8), ("c3", .7)])
    assert [i for i, *_ in a.cited_sources()] == [2, 3]


# ------------------------------------------------------------------ quiz
def test_quiz_generation_validates_and_shuffles(assistant):
    qs = assistant.quiz("cours_intro_nlp.pdf", n=5, difficulty="facile", seed=1)
    assert len(qs) == 5
    assert all(q.answer.startswith("bonne") for q in qs)          # bonne réponse suivie après mélange
    assert len({q.answer_index for q in qs}) > 1                   # pas toujours à la même position
    md = quiz_to_markdown(qs)
    assert "## Corrigé" in md


def test_quiz_rejects_malformed_questions():
    payload = json.dumps({"questions": [
        {"question": "ok ?", "options": ["a", "b", "c", "d"], "answer_index": 2, "explanation": "x"},
        {"question": "3 options", "options": ["a", "b", "c"], "answer_index": 0},
        {"question": "index hors borne", "options": ["a", "b", "c", "d"], "answer_index": 7},
    ]})
    cfg = Settings(); cfg.min_relevance = 0.15
    a = Assistant(cfg, embedder=HashEmbedder(), llm=FakeLLM(quiz_payload=payload))
    a.add_document(SAMPLE)
    qs = a.quiz("cours_intro_nlp.pdf", n=3, seed=0)
    assert len(qs) == 1 and qs[0].answer == "c"


def test_quiz_on_topic_uses_relevant_passages(assistant):
    assistant.quiz("cours_intro_nlp.pdf", n=3, topic="mécanisme d'attention Transformer", seed=0)
    prompt = assistant.llm.calls[-1][-1]["content"]
    assert "[page 5]" in prompt
    assert "thème : mécanisme d'attention" in prompt


def test_spread_sample_covers_document(assistant):
    chunks = assistant.store.chunks_of("cours_intro_nlp.pdf")
    picked = spread_sample(chunks, 3000, seed=0)
    assert picked[0].page <= 2 and picked[-1].page >= 5


def test_invalid_difficulty(assistant):
    with pytest.raises(ValueError):
        assistant.quiz("cours_intro_nlp.pdf", difficulty="extrême")


# ------------------------------------------------------------------ résumés
def test_summary_map_reduce_and_cache(assistant):
    assistant.summarizer.group_chars = 2500     # force plusieurs groupes
    assistant.summarizer._notes_cache.clear()
    n0 = len(assistant.llm.calls)
    s = assistant.summarize("cours_intro_nlp.pdf", "court")
    n_map = len(assistant.llm.calls) - n0 - 1
    assert n_map >= 3 and s.startswith("Résumé")
    n1 = len(assistant.llm.calls)
    assistant.summarize("cours_intro_nlp.pdf", "détaillé")
    assert len(assistant.llm.calls) - n1 == 1   # notes en cache : seule l'étape REDUCE est rejouée
    with pytest.raises(ValueError):
        assistant.summarize("cours_intro_nlp.pdf", "énorme")


# ------------------------------------------------------------------ utilitaires
def test_extract_json_variants():
    assert extract_json('Voici :\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('[1, 2]') == [1, 2]
    with pytest.raises(ValueError):
        extract_json("pas de json")
