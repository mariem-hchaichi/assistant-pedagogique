# 📚 Assistant pédagogique : résumés, quiz et chatbot RAG

Projet NLP, Master DSSD (Projet 2).

Une application Web qui aide un étudiant à réviser ses cours. Elle propose trois fonctions :

- **📝 Résumés** d'un cours en trois niveaux : court, moyen, détaillé ;
- **❓ Quiz** : QCM générés à partir du cours, avec corrigé expliqué, trois niveaux de difficulté et un thème au choix ;
- **💬 Chatbot RAG** : des réponses aux questions sur le cours, avec la **citation des passages** (fichier, page) et un **refus explicite** quand la question sort du cours.

## Architecture

```mermaid
flowchart LR
    A[PDF / TXT / MD] --> B[Extraction PyMuPDF<br/>nettoyage, sections]
    B --> C[Découpage<br/>900 car., chevauchement 150]
    C --> D[Embeddings<br/>multilingual-e5-small]
    D --> E[(FAISS<br/>IndexFlatIP)]
    B --> S[Résumés map-reduce]
    Q[Question] --> R[Reformulation<br/>avec historique]
    R --> D2[Embedding requête] --> E
    E --> F{score max<br/>≥ seuil ?}
    F -- non --> G[« Je ne trouve pas<br/>dans le cours »]
    F -- oui --> H[LLM + passages numérotés] --> I["Réponse citée [n]"]
    E --> QZ[Passages ciblés / répartis] --> J[LLM → QCM JSON validé]
```

| Module | Rôle |
|---|---|
| `src/document_loader.py` | Extraction du texte avec PyMuPDF, suppression des en-têtes et pieds de page répétés, section de chaque page (table des matières du PDF) |
| `src/chunker.py` | Découpage récursif (paragraphe, puis phrase, puis mot) avec chevauchement ; chaque chunk garde sa page et sa section |
| `src/embeddings.py` | Sentence-Transformers `intfloat/multilingual-e5-small` (préfixes `query:` / `passage:`) |
| `src/vector_store.py` | Index FAISS cosinus, filtre par document, sauvegarde et chargement |
| `src/llm.py` | Client générique compatible OpenAI (Groq, Ollama, OpenAI…) et extraction robuste du JSON |
| `src/rag.py` | Chat : reformulation, retrieval, garde-fou hors périmètre, génération avec citations |
| `src/summarizer.py` | Résumés map-reduce à trois niveaux, notes intermédiaires en cache |
| `src/quiz.py` | QCM : sélection des passages, validation du JSON, mélange des options, export Markdown |
| `src/prompts.py` | Tous les prompts, au même endroit |
| `src/assistant.py` | Façade qui relie les modules |
| `app.py` | Interface Streamlit |
| `scripts/demo.py` | Génère en une commande les exemples du rapport (résumés, quiz, dialogue) |
| `scripts/evaluate.py` | Évaluation du retrieval (Hit@k, MRR) et du garde-fou (taux de refus) |
| `tests/` | 21 tests unitaires et d'intégration, sans réseau (embeddings et LLM simulés) |

## Prérequis

- Python **3.8 ou plus récent** (3.10+ recommandé)
- Environ 1,5 Go d'espace disque (PyTorch et le modèle d'embeddings, téléchargé automatiquement au premier lancement)
- Un LLM, au choix :
  - **Groq** (recommandé, gratuit) : une clé API sur <https://console.groq.com/keys>
  - **Ollama** (100 % local) : <https://ollama.com>, puis `ollama pull llama3.1:8b`

## Installation

```bash
git clone https://github.com/<votre-compte>/assistant-pedagogique.git
cd assistant-pedagogique
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # puis mettre votre clé dans .env
```

## Exécution

**Interface Web**
```bash
streamlit run app.py
```
Ouvrez <http://localhost:8501>, chargez un PDF de cours dans la barre latérale et utilisez les onglets Chat, Résumés et Quiz. Le fournisseur LLM et la clé peuvent aussi se saisir directement dans la barre latérale.

**Cours d'exemple** (6 pages sur l'introduction au TAL, avec table des matières)
```bash
python scripts/make_sample_pdf.py   # crée data/sample/cours_intro_nlp.pdf
```

**Démonstration en ligne de commande** (produit `outputs/demo_<cours>.md`)
```bash
python scripts/demo.py data/sample/cours_intro_nlp.pdf
python scripts/demo.py mon_cours.pdf --questions "Qu'est-ce que X ?" "Et ses limites ?" --quiz 5
```

**Évaluation du retrieval** (sans appel au LLM)
```bash
python scripts/evaluate.py data/sample/cours_intro_nlp.pdf eval/questions_cours_intro_nlp.json
```
Le script affiche Hit@1, Hit@3, Hit@5, le MRR, les taux de refus correct et de faux refus, puis suggère une valeur pour `MIN_RELEVANCE`.

**Tests**
```bash
pytest -q
```

## Paramètres

Tous les paramètres sont réglables dans `.env` (voir `.env.example`).

| Paramètre | Défaut | Rôle |
|---|---|---|
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Modèle d'embeddings (multilingue, 384 dimensions, fonctionne sur CPU) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 900 / 150 caractères | Taille des passages et chevauchement |
| `TOP_K` | 5 | Nombre de passages donnés au LLM |
| `MIN_RELEVANCE` | 0.78 | Seuil cosinus en dessous duquel le chatbot refuse de répondre (à recalibrer avec `evaluate.py`) |
| `LLM_TEMPERATURE` | 0.2 | Température du chat ; les quiz utilisent 0.5 pour plus de variété |

## Limites connues

- Les PDF scannés (images sans texte) ne sont pas lus : il faudrait ajouter un OCR.
- Les équations sont extraites en texte brut, et les figures sont ignorées.
- L'index est gardé en mémoire pendant la session (`VectorStore.save/load` permet de le rendre persistant).
- La qualité des résumés et des quiz dépend du LLM choisi ; les petits modèles locaux produisent parfois un JSON invalide. Le code fait alors une seconde tentative.
