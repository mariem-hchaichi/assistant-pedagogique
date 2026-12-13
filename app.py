"""Interface Web Streamlit de l'assistant pédagogique.

Lancement :  streamlit run app.py
"""
import os
import tempfile

import streamlit as st

from src.assistant import Assistant
from src.config import settings
from src.llm import LLM
from src.quiz import DIFFICULTIES, quiz_to_markdown
from src.summarizer import LEVELS

st.set_page_config(page_title="Assistant pédagogique", page_icon="📚", layout="wide")

PRESETS = {
    "Groq (gratuit, en ligne)": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "Ollama (local)": ("http://localhost:11434/v1", "llama3.1:8b"),
    "OpenAI": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "Personnalisé (.env)": (settings.llm_base_url, settings.llm_model),
}


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings…")
def load_assistant() -> Assistant:
    return Assistant()


def get_assistant() -> Assistant:
    # Un assistant (et donc un index) par session utilisateur
    if "assistant" not in st.session_state:
        shared = load_assistant()  # embedder partagé, chargé une seule fois
        st.session_state.assistant = Assistant(embedder=shared.embedder, llm=shared.llm)
        st.session_state.messages = []
    return st.session_state.assistant


assistant = get_assistant()

# =================================================================== Sidebar
with st.sidebar:
    st.title("📚 Assistant pédagogique")

    with st.expander("⚙️ Modèle de langage", expanded=not settings.llm_api_key):
        # Si LLM_BASE_URL est défini dans .env, on part de cette configuration
        preset = st.selectbox("Fournisseur", list(PRESETS), index=3 if os.getenv("LLM_BASE_URL") else 0)
        base_default, model_default = PRESETS[preset]
        base_url = st.text_input("URL de l'API", base_default)
        model = st.text_input("Modèle", model_default)
        api_key = st.text_input("Clé API", settings.llm_api_key, type="password",
                                help="Inutile pour Ollama. Clé Groq gratuite : console.groq.com/keys")
        cfg = (base_url, model, api_key)
        if st.session_state.get("llm_cfg") != cfg:
            assistant.set_llm(LLM(base_url=base_url, api_key=api_key, model=model))
            st.session_state.llm_cfg = cfg

    st.subheader("1. Charger les cours")
    files = st.file_uploader("PDF, TXT ou MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    for f in files or []:
        if f.name in assistant.sources:
            continue
        with st.spinner(f"Indexation de {f.name}…"):
            suffix = os.path.splitext(f.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(f.getbuffer())
            try:
                stats = assistant.add_document(tmp.name, f.name)
                st.success(f"{f.name} : {stats['pages']} pages, {stats['chunks']} passages "
                           f"({stats['seconds']} s)")
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name} : {e}")
            finally:
                os.unlink(tmp.name)

    if assistant.sources:
        st.subheader("2. Documents actifs")
        active = st.multiselect("Le chat cherche dans :", assistant.sources, default=assistant.sources)
        assistant.active_sources = active or None
        if st.button("🗑️ Effacer la conversation"):
            st.session_state.messages = []
            st.rerun()

    st.caption("Projet NLP – Master DSSD · RAG : multilingual-e5 + FAISS + LLM")

# =================================================================== Main
if not assistant.sources:
    st.header("Bienvenue 👋")
    st.markdown(
        "Charge un ou plusieurs cours (PDF, TXT, MD) dans la barre latérale, puis :\n"
        "- **💬 Chat** : pose des questions sur le cours, avec les passages cités ;\n"
        "- **📝 Résumés** : obtiens un résumé court, moyen ou détaillé ;\n"
        "- **❓ Quiz** : génère un QCM corrigé, du niveau de ton choix."
    )
    st.stop()

tab_chat, tab_sum, tab_quiz = st.tabs(["💬 Chat", "📝 Résumés", "❓ Quiz"])

# ------------------------------------------------------------------- Chat
with tab_chat:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("📎 Sources"):
                    st.markdown(m["sources"])

    if question := st.chat_input("Pose ta question sur le cours…"):
        st.chat_message("user").markdown(question)
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        with st.chat_message("assistant"):
            with st.spinner("Recherche dans le cours…"):
                try:
                    ans = assistant.ask(question, history)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Erreur du modèle de langage : {e}")
                    st.stop()
            st.markdown(ans.text)
            cited = ans.cited_sources()
            lines = []
            for i, c, s in (cited or [(i, c, s) for i, (c, s) in enumerate(ans.sources, 1)]):
                sec = f" — *{c.section}*" if c.section else ""
                excerpt = c.text[:300].replace("\n", " ")
                lines.append(f"**[{i}] {c.source}, p. {c.page}**{sec} · score {s:.2f}\n\n> {excerpt}…")
            if ans.query != question:
                lines.insert(0, f"_Recherche effectuée avec : « {ans.query} »_")
            src_md = "\n\n".join(lines)
            if src_md:
                with st.expander("📎 Sources"):
                    st.markdown(src_md)
        st.session_state.messages += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": ans.text, "sources": src_md},
        ]

# ------------------------------------------------------------------- Résumés
with tab_sum:
    c1, c2 = st.columns([3, 1])
    doc = c1.selectbox("Document", assistant.sources, key="sum_doc")
    level = c2.radio("Niveau", LEVELS, index=1, horizontal=False)
    if st.button("Générer le résumé", type="primary"):
        bar = st.progress(0.0, "Préparation…")
        try:
            summary = assistant.summarize(doc, level, progress=lambda p, msg: bar.progress(min(p, 1.0), msg))
            st.session_state[f"summary::{doc}::{level}"] = summary
        except Exception as e:  # noqa: BLE001
            st.error(f"Erreur : {e}")
        bar.empty()
    summary = st.session_state.get(f"summary::{doc}::{level}")
    if summary:
        st.markdown(summary)
        st.download_button("⬇️ Télécharger (.md)", summary,
                           file_name=f"resume_{level}_{os.path.splitext(doc)[0]}.md")

# ------------------------------------------------------------------- Quiz
with tab_quiz:
    c1, c2, c3 = st.columns([3, 1, 1])
    qdoc = c1.selectbox("Document", assistant.sources, key="quiz_doc")
    n = c2.number_input("Questions", 3, 15, 5)
    diff = c3.selectbox("Difficulté", DIFFICULTIES, index=1)
    topic = st.text_input("Thème précis (optionnel)", placeholder="ex. : la régression logistique")
    if st.button("Générer le quiz", type="primary"):
        with st.spinner("Création des questions…"):
            try:
                st.session_state.quiz = assistant.quiz(qdoc, int(n), diff, topic or None)
                st.session_state.quiz_meta = (qdoc, diff)
                st.session_state.quiz_checked = False
            except Exception as e:  # noqa: BLE001
                st.error(f"Erreur : {e}")

    quiz = st.session_state.get("quiz")
    if quiz:
        letters = "ABCD"
        with st.form("quiz_form"):
            answers = []
            for i, q in enumerate(quiz, 1):
                st.markdown(f"**{i}. {q.question}**")
                answers.append(st.radio(f"q{i}", range(4), format_func=lambda j, q=q: f"{letters[j]}) {q.options[j]}",
                                        index=None, key=f"ans{i}", label_visibility="collapsed"))
            submitted = st.form_submit_button("✅ Corriger")
        if submitted:
            st.session_state.quiz_checked = True
        if st.session_state.get("quiz_checked"):
            score = sum(a == q.answer_index for a, q in zip(answers, quiz))
            st.subheader(f"Score : {score} / {len(quiz)}")
            for i, (a, q) in enumerate(zip(answers, quiz), 1):
                ok = a == q.answer_index
                icon = "✅" if ok else "❌"
                page = f" (p. {q.page})" if q.page else ""
                st.markdown(f"{icon} **{i}.** Bonne réponse : **{letters[q.answer_index]}) {q.answer}**  \n"
                            f"{q.explanation}{page}")
        doc_name, d = st.session_state.quiz_meta
        st.download_button("⬇️ Télécharger le quiz + corrigé (.md)",
                           quiz_to_markdown(quiz, f"Quiz – {doc_name} ({d})"),
                           file_name=f"quiz_{d}_{os.path.splitext(doc_name)[0]}.md")
