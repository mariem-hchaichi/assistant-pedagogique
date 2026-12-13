"""Démonstration en ligne de commande : génère d'un coup les exemples du rapport.

Usage :
    python scripts/demo.py data/sample/mon_cours.pdf
    python scripts/demo.py cours.pdf --questions "Qu'est-ce que X ?" "Et Y ?" --quiz 5

Produit outputs/demo_<document>.md contenant : statistiques d'indexation,
les 3 résumés, un quiz par niveau de difficulté (avec corrigé) et un
dialogue de chat (question simple, question de suivi, question hors cours).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.assistant import Assistant  # noqa: E402
from src.quiz import DIFFICULTIES, quiz_to_markdown  # noqa: E402
from src.summarizer import LEVELS  # noqa: E402

DEFAULT_QUESTIONS = [
    "Quels sont les objectifs principaux de ce cours ?",
    "Peux-tu détailler le premier point ?",                 # question de suivi (test de la reformulation)
    "Quelle est la capitale de l'Australie ?",               # hors périmètre : doit refuser
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("document")
    ap.add_argument("--questions", nargs="*", default=DEFAULT_QUESTIONS)
    ap.add_argument("--quiz", type=int, default=5, help="nombre de questions par quiz")
    ap.add_argument("--skip-summary", action="store_true")
    args = ap.parse_args()

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    name = Path(args.document).name
    md = [f"# Démonstration – {name}", ""]

    a = Assistant()
    stats = a.add_document(args.document)
    print("Indexé :", stats)
    md += ["## Indexation", "", f"- Pages : {stats['pages']}", f"- Passages (chunks) : {stats['chunks']}",
           f"- Caractères : {stats['chars']}", f"- Temps d'indexation : {stats['seconds']} s", ""]

    if not args.skip_summary:
        md += ["## Résumés", ""]
        for level in LEVELS:
            t0 = time.perf_counter()
            s = a.summarize(name, level)
            dt = time.perf_counter() - t0
            print(f"\n=== Résumé {level} ({dt:.1f} s) ===\n{s}")
            md += [f"### Résumé {level} ({len(s.split())} mots, {dt:.1f} s)", "", s, ""]

    md += ["## Quiz", ""]
    for diff in DIFFICULTIES:
        qs = a.quiz(name, args.quiz, diff, seed=42)
        text = quiz_to_markdown(qs, f"Quiz {diff}")
        print(f"\n{text}")
        md += [text.replace("# ", "### ", 1).replace("## Corrigé", "#### Corrigé"), ""]

    md += ["## Dialogue avec le chatbot", ""]
    history = []
    for q in args.questions:
        ans = a.ask(q, history)
        print(f"\n> {q}\n{ans.text}")
        md += [f"**Étudiant :** {q}", ""]
        if ans.query != q:
            md += [f"*(question reformulée pour la recherche : « {ans.query} »)*", ""]
        md += [f"**Assistant :** {ans.text}", ""]
        if ans.sources:
            best = ", ".join(f"p.{c.page} ({s:.2f})" for c, s in ans.sources[:3])
            md += [f"*Meilleurs passages : {best}{' — hors périmètre' if ans.out_of_scope else ''}*", ""]
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": ans.text}]

    out = out_dir / f"demo_{Path(name).stem}.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"\n✔ Exemples enregistrés dans {out}")


if __name__ == "__main__":
    main()
