"""Évaluation quantitative du pipeline RAG.

1. Retrieval : pour chaque question du jeu de test, on vérifie si la page
   attendue figure dans les k passages retrouvés -> Hit@1, Hit@3, Hit@5, MRR.
2. Hors périmètre : pour des questions sans rapport avec le cours, on mesure
   le taux de refus correct (garde-fou par seuil de similarité), et pour les
   questions du cours le taux de faux refus.
3. Choix du seuil : affiche la distribution des meilleurs scores pour aider
   à régler MIN_RELEVANCE.

Aucun appel au LLM n'est nécessaire (évaluation gratuite et reproductible).

Usage :
    python scripts/evaluate.py cours.pdf eval/questions.json

Format de eval/questions.json :
{
  "in_scope":    [{"question": "...", "pages": [3, 4]}, ...],
  "out_of_scope": ["Quelle est la capitale de l'Australie ?", ...]
}
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.assistant import Assistant  # noqa: E402
from src.config import settings  # noqa: E402


class _NoLLM:  # l'évaluation du retrieval n'appelle jamais le LLM
    def __getattr__(self, _):
        raise RuntimeError("LLM non utilisé pendant l'évaluation")


def evaluate(assistant: Assistant, data: dict, k: int = 5, threshold: float | None = None) -> dict:
    threshold = settings.min_relevance if threshold is None else threshold
    hits = {1: 0, 3: 0, 5: 0}
    rr, best_in, rows = [], [], []
    for item in data.get("in_scope", []):
        res = assistant.retrieve(item["question"], k)
        pages = [c.page for c, _ in res]
        rank = next((i for i, p in enumerate(pages, 1) if p in set(item["pages"])), None)
        for kk in hits:
            hits[kk] += int(rank is not None and rank <= kk)
        rr.append(1 / rank if rank else 0.0)
        best_in.append(res[0][1] if res else 0.0)
        rows.append((item["question"], item["pages"], pages, rank, best_in[-1]))

    best_out = []
    for q in data.get("out_of_scope", []):
        res = assistant.retrieve(q, 1)
        best_out.append(res[0][1] if res else 0.0)

    n_in, n_out = len(best_in), len(best_out)
    report = {
        "n_in_scope": n_in,
        "n_out_of_scope": n_out,
        "hit@1": hits[1] / n_in if n_in else None,
        "hit@3": hits[3] / n_in if n_in else None,
        "hit@5": hits[5] / n_in if n_in else None,
        "MRR": statistics.mean(rr) if rr else None,
        "threshold": threshold,
        "false_refusal_rate": sum(s < threshold for s in best_in) / n_in if n_in else None,
        "correct_refusal_rate": sum(s < threshold for s in best_out) / n_out if n_out else None,
        "best_score_in_scope_mean": statistics.mean(best_in) if best_in else None,
        "best_score_out_of_scope_mean": statistics.mean(best_out) if best_out else None,
        "details": rows,
    }
    return report


def suggest_threshold(best_in: list[float], best_out: list[float]) -> float:
    """Seuil qui maximise (bons refus + bonnes acceptations)."""
    cands = sorted(set(best_in + best_out))
    def acc(t):
        return sum(s >= t for s in best_in) + sum(s < t for s in best_out)
    return max(cands, key=acc) if cands else settings.min_relevance


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("document")
    ap.add_argument("questions")
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()

    a = Assistant(llm=_NoLLM())
    a.add_document(args.document)
    data = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    r = evaluate(a, data, threshold=args.threshold)

    print(f"\nQuestions du cours : {r['n_in_scope']} | hors cours : {r['n_out_of_scope']}\n")
    print("Question | pages attendues | pages retrouvées (top 5) | rang | meilleur score")
    for q, exp, got, rank, s in r["details"]:
        print(f"- {q[:60]} | {exp} | {got} | {rank or '—'} | {s:.3f}")
    print()
    for key in ["hit@1", "hit@3", "hit@5", "MRR", "best_score_in_scope_mean",
                "best_score_out_of_scope_mean", "false_refusal_rate", "correct_refusal_rate"]:
        v = r[key]
        print(f"{key:32s} {v:.3f}" if isinstance(v, float) else f"{key:32s} {v}")
    best_in = [d[4] for d in r["details"]]
    best_out = [s for s in (a.retrieve(q, 1)[0][1] for q in data.get("out_of_scope", []))]
    if best_in and best_out:
        print(f"\nSeuil MIN_RELEVANCE suggéré : {suggest_threshold(best_in, best_out):.3f} "
              f"(actuel : {r['threshold']})")

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✔ Résultats enregistrés dans outputs/evaluation.json")


if __name__ == "__main__":
    main()
