"""Génère data/sample/cours_intro_nlp.pdf, un petit cours d'exemple (6 pages,
avec table des matières) pour tester l'application sans chercher de document.

Usage : python scripts/make_sample_pdf.py
"""
from pathlib import Path

import pymupdf as fitz

SECTIONS = [
    ("1. Introduction au traitement automatique des langues", """
Le traitement automatique des langues (TAL, ou NLP en anglais) est le domaine de l'intelligence artificielle qui permet aux machines de comprendre, analyser et produire du langage humain. Ses applications sont nombreuses : traduction automatique, résumé de textes, analyse de sentiments, chatbots, recherche d'information et correction orthographique.

Objectifs du cours : à la fin de ce cours, l'étudiant saura (1) prétraiter un corpus de textes, (2) représenter des textes sous forme de vecteurs, (3) expliquer le fonctionnement des plongements de mots et des Transformers, et (4) construire un pipeline de génération augmentée par la recherche (RAG).

La langue pose des difficultés particulières aux machines. L'ambiguïté lexicale en est un exemple : le mot « avocat » désigne un fruit ou un juriste selon le contexte. L'ambiguïté syntaxique est un autre exemple : dans « il regarde l'homme avec un télescope », on ne sait pas qui tient le télescope. Le langage est aussi très variable : fautes d'orthographe, abréviations, langage familier et mélange de langues.
"""),
    ("2. Prétraitement des textes", """
Le prétraitement transforme un texte brut en une forme exploitable par un algorithme. Les étapes classiques sont les suivantes.

La tokenisation consiste à découper un texte en unités appelées tokens (mots, sous-mots ou caractères). Les modèles récents utilisent une tokenisation en sous-mots, comme le Byte-Pair Encoding (BPE), qui découpe les mots rares en morceaux fréquents : « incompréhensible » peut devenir « in », « compréhens », « ible ». Cela limite la taille du vocabulaire et évite les mots inconnus.

La normalisation regroupe la mise en minuscules, la suppression de la ponctuation et des accents si nécessaire. La suppression des mots vides (stop words) retire les mots très fréquents et peu informatifs comme « le », « de », « et ».

La racinisation (stemming) coupe la fin des mots pour obtenir une racine, par exemple « mangeons » devient « mang ». La lemmatisation est plus précise : elle ramène chaque mot à sa forme de dictionnaire, appelée lemme, par exemple « mangeons » devient « manger » et « meilleures » devient « bon ». La lemmatisation nécessite une analyse morphologique et est donc plus coûteuse que la racinisation.
"""),
    ("3. Représentations vectorielles classiques", """
Pour être traités par un algorithme, les textes doivent être convertis en vecteurs de nombres.

Le sac de mots (bag of words) représente un document par le nombre d'occurrences de chaque mot du vocabulaire. Cette représentation ignore l'ordre des mots : « le chien mord l'homme » et « l'homme mord le chien » ont le même vecteur.

La pondération TF-IDF corrige le fait que certains mots apparaissent partout. TF (term frequency) est la fréquence du terme dans le document. IDF (inverse document frequency) vaut log(N / df), où N est le nombre total de documents et df le nombre de documents contenant le terme. Le poids TF-IDF est le produit TF × IDF : un mot fréquent dans un document mais rare dans le corpus reçoit un poids élevé.

La similarité cosinus mesure la proximité entre deux vecteurs : cos(u, v) = (u · v) / (||u|| × ||v||). Elle vaut 1 pour des vecteurs de même direction et 0 pour des vecteurs orthogonaux. Elle est utilisée pour la recherche de documents similaires.

Limite principale : ces représentations sont creuses (très grande dimension, surtout des zéros) et ne capturent pas le sens : « voiture » et « automobile » sont aussi éloignés que « voiture » et « banane ».
"""),
    ("4. Plongements de mots (word embeddings)", """
Les plongements de mots représentent chaque mot par un vecteur dense de petite dimension (souvent 100 à 300), appris à partir de grands corpus. Ils reposent sur l'hypothèse distributionnelle : des mots qui apparaissent dans des contextes similaires ont des sens proches.

Word2Vec (Mikolov et al., 2013) propose deux architectures. CBOW (Continuous Bag of Words) prédit un mot à partir des mots de son contexte. Skip-gram fait l'inverse : il prédit les mots du contexte à partir du mot central. Skip-gram donne de meilleurs résultats pour les mots rares, CBOW est plus rapide à entraîner.

Les plongements capturent des relations sémantiques par de simples opérations vectorielles. L'exemple célèbre est : vecteur(roi) − vecteur(homme) + vecteur(femme) ≈ vecteur(reine).

GloVe combine statistiques globales de cooccurrence et apprentissage local. FastText représente un mot comme la somme des vecteurs de ses n-grammes de caractères, ce qui lui permet de produire un vecteur pour des mots jamais vus.

Limite : ces plongements sont statiques. Le mot « avocat » a un seul vecteur, quel que soit le contexte. Les modèles contextuels comme BERT résolvent ce problème.
"""),
    ("5. Transformers et mécanisme d'attention", """
Le Transformer (Vaswani et al., 2017, « Attention is all you need ») a remplacé les réseaux récurrents (RNN, LSTM) en traitement des langues. Il traite tous les tokens d'une phrase en parallèle, ce qui accélère fortement l'entraînement.

Le cœur du Transformer est l'auto-attention (self-attention). Chaque token est projeté en trois vecteurs : une requête Q, une clé K et une valeur V. L'attention se calcule par : Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V, où d_k est la dimension des clés. La division par √d_k évite que les produits scalaires deviennent trop grands et que le softmax sature.

L'attention multi-têtes (multi-head attention) exécute plusieurs attentions en parallèle, chacune pouvant capter un type de relation différent (syntaxe, coréférence...). Comme l'attention ne tient pas compte de l'ordre, on ajoute aux tokens un encodage de position.

Deux grandes familles de modèles en découlent. BERT est un encodeur entraîné à prédire des mots masqués ; il est adapté à la classification et à l'extraction d'information. GPT est un décodeur entraîné à prédire le mot suivant ; il est adapté à la génération de texte. Les grands modèles de langage (LLM) comme GPT-4 ou Llama sont des décodeurs de plusieurs milliards de paramètres.
"""),
    ("6. Génération augmentée par la recherche (RAG)", """
Les LLM ont deux limites importantes : leurs connaissances s'arrêtent à la date d'entraînement, et ils peuvent inventer des faits plausibles mais faux, ce qu'on appelle des hallucinations.

Le RAG (Retrieval-Augmented Generation, Lewis et al., 2020) répond à ces limites en fournissant au modèle des documents pertinents au moment de la question. Le pipeline comporte deux phases.

Phase d'indexation : les documents sont découpés en passages (chunks), en général de quelques centaines de mots avec un chevauchement pour ne pas couper une idée. Chaque passage est transformé en vecteur par un modèle d'embeddings (par exemple Sentence-BERT ou E5), puis stocké dans une base vectorielle comme FAISS ou Chroma.

Phase de requête : la question est transformée en vecteur avec le même modèle. Les k passages les plus proches (similarité cosinus) sont récupérés, éventuellement réordonnés par un re-ranker (cross-encoder). Ils sont ensuite insérés dans le prompt du LLM, à qui l'on demande de répondre uniquement à partir de ces passages et de les citer.

Le choix de la taille des chunks est un compromis : des passages trop petits perdent le contexte, des passages trop grands diluent l'information pertinente et consomment la fenêtre de contexte du LLM. On évalue un système RAG sur deux plans : la qualité du retrieval (par exemple Hit@k, la proportion de questions pour lesquelles un bon passage est dans les k premiers) et la fidélité de la réponse aux passages fournis.
"""),
]


def main(out="data/sample/cours_intro_nlp.pdf"):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    toc = []
    for i, (title, body) in enumerate(SECTIONS, start=1):
        page = doc.new_page(width=595, height=842)  # A4
        page.insert_text((50, 40), "Introduction au TAL – Cours d'exemple", fontsize=8, color=(0.5, 0.5, 0.5))
        page.insert_textbox(fitz.Rect(50, 60, 545, 110), title, fontsize=15, fontname="hebo")
        rc = page.insert_textbox(fitz.Rect(50, 110, 545, 805), body.strip(), fontsize=10, lineheight=1.3)
        assert rc >= 0, f"texte trop long pour la page {i}"
        page.insert_text((290, 820), str(i), fontsize=8)
        toc.append([1, title, i])
    doc.set_toc(toc)
    doc.save(out)
    print(f"✔ {out} ({doc.page_count} pages)")


if __name__ == "__main__":
    main()
