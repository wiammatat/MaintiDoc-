"""Comparaison des rerankers sur le jeu de test (étape 2.4 de la feuille de route).

Pour chaque question du test, le reranker classe ses passages candidats (positifs + tous les négatifs difficiles) ;
on mesure si le bon passage arrive en tête. Les documents du test (SN-800, FL-96, PRC-B05, PRC-S05) n'ont jamais
été vus à l'entraînement.

    python -m finetuning.compare models/reranker_v1              # reranker d'origine contre reranker adapté
    python -m finetuning.compare models/reranker_v1 --split val

La comparaison sur les 164 scénarios de bout en bout reste : python -m eval.run_retrieval --reranker-adapte <chemin>
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from common.config import get_settings
from eval.metrics import mean, mrr_at_k, ndcg_at_k
from finetuning.dataset import OUT as DATA

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"
METRICS = ("top1", "ndcg@5", "mrr@10")


def load_split(name: str, data: Path = DATA) -> list[dict]:
    return [json.loads(line) for line in (data / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def score_rows(model, rows: list[dict], batch_size: int = 32) -> list[dict]:
    """Métriques par question : rang du premier positif parmi positifs + négatifs."""
    pairs, spans = [], []
    for r in rows:
        cands = r["positive_uids"] + r["negative_uids"]
        texts = r["positives"] + r["negatives"]
        spans.append((len(pairs), cands))
        pairs += [(r["query"], t) for t in texts]
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    out = []
    for r, (start, cands) in zip(rows, spans):
        s = scores[start:start + len(cands)]
        ranked = [c for _, c in sorted(zip(s, cands), key=lambda x: -x[0])]
        rel = set(r["positive_uids"])
        out.append({"id": r["id"], "type": r["type"], "top1": float(ranked[0] in rel),
                    "ndcg@5": ndcg_at_k(ranked, rel, 5), "mrr@10": mrr_at_k(ranked, rel, 10),
                    "premier": ranked[0]})
    return out


def aggregate(per_query: list[dict]) -> dict:
    by_type = defaultdict(list)
    for q in per_query:
        by_type[q["type"]].append(q)
    return {**{m: mean([q[m] for q in per_query]) for m in METRICS}, "questions": len(per_query),
            "par_type": {t: {m: mean([q[m] for q in qs]) for m in METRICS} | {"n": len(qs)}
                         for t, qs in sorted(by_type.items())}}


def compare(models: dict[str, str], split: str = "test", data: Path = DATA) -> dict:
    """models : {nom de configuration : nom ou chemin du modèle}."""
    import torch
    from sentence_transformers import CrossEncoder

    s = get_settings()
    device = s.reranker_device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_split(split, data)
    results = {}
    for name, path in models.items():
        model = CrossEncoder(path, device=device, max_length=512)
        per_query = score_rows(model, rows)
        results[name] = {"modele": str(path), "agregats": aggregate(per_query), "details": per_query}
        del model
    return results


def print_table(results: dict, split: str) -> None:
    print(f"\n| Configuration ({split}) | Top-1 | nDCG@5 | MRR@10 |")
    print("|---|---|---|---|")
    for name, r in results.items():
        a = r["agregats"]
        print(f"| {name} | {a['top1']} | {a['ndcg@5']} | {a['mrr@10']} |")
    for name, r in results.items():
        print(f"\n{name} par type de question :")
        for t, v in r["agregats"]["par_type"].items():
            print(f"  {t:<18} n={v['n']:<4} Top-1={v['top1']}  nDCG@5={v['ndcg@5']}  MRR@10={v['mrr@10']}")


def save(results: dict, split: str, meta: dict | None = None) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"reranker_finetuning_{split}_{datetime.now():%Y%m%d_%H%M}.json"
    path.write_text(json.dumps({"meta": {"date": datetime.now().isoformat(timespec="seconds"), "split": split,
                                         **(meta or {})}, "resultats": results}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Reranker d'origine contre reranker adapté")
    parser.add_argument("adapte", help="chemin du reranker fine-tuné (ex. models/reranker_v1)")
    parser.add_argument("--origine", default=get_settings().reranker_model)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    results = compare({"reranker_origine": args.origine, "reranker_adapte": args.adapte}, args.split)
    print_table(results, args.split)
    print(f"\nDétail : {save(results, args.split)}")


if __name__ == "__main__":
    main()
