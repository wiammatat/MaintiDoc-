"""Fine-tuning du reranker bge-reranker-v2-m3 (étape 2.3 de la feuille de route), sur le PC équipé du GPU.

    python -m finetuning.dataset                       # 1. données (si elles ont changé)
    python -m finetuning.train --mlflow                # 2. entraînement + comparaison sur le test
    python -m finetuning.train --essai                 # vérification rapide du pipeline (quelques pas, CPU possible)

Avant de lancer sur la carte de 8 Go : arrêter Ollama et l'API (le VLM et le reranker occupent la mémoire).

Choix (détaillés dans docs/choix_techniques.md, section 2.24) :
- perte BinaryCrossEntropyLoss sur des paires (question, passage, 1 ou 0), positifs pondérés par le nombre de
  négatifs : la perte usuelle pour un cross-encoder avec négatifs difficiles ;
- taux d'apprentissage bas (1e-5) et 2 époques : le modèle d'origine est déjà bon, on l'ajuste sans lui faire
  oublier ce qu'il sait (petit jeu de données synthétique, risque de surapprentissage) ;
- table des mots figée (250 000 mots, près de la moitié des 568 M de paramètres) et optimiseur Adafactor :
  l'entraînement tient sur une carte de 8 Go ; le vocabulaire n'a pas à changer pour 900 exemples.
Le modèle d'origine n'est jamais modifié : le modèle adapté est écrit dans models/reranker_v1 (non versionné).
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from common.config import get_settings
from finetuning.compare import compare, print_table, save
from finetuning.dataset import OUT as DATA
from finetuning.dataset import VERSION as DATA_VERSION

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = "maintidoc-finetuning-reranker"


def load(name: str, data: Path = DATA) -> list[dict]:
    return [json.loads(line) for line in (data / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def to_pairs(rows: list[dict]):
    """Une paire positive (premier positif) et une paire négative par négatif difficile."""
    from datasets import Dataset
    q, p, y = [], [], []
    for r in rows:
        q.append(r["query"]), p.append(r["positives"][0]), y.append(1.0)
        for n in r["negatives"]:
            q.append(r["query"]), p.append(n), y.append(0.0)
    return Dataset.from_dict({"query": q, "passage": p, "label": y})


def to_samples(rows: list[dict]) -> list[dict]:
    return [{"query": r["query"], "positive": r["positives"], "negative": r["negatives"]} for r in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tuning du reranker MaintiDoc")
    parser.add_argument("--base", default=get_settings().reranker_model)
    parser.add_argument("--sortie", default=str(ROOT / "models" / "reranker_v1"))
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--essai", action="store_true", help="4 pas sur 32 paires, sans comparaison : vérifie le pipeline")
    parser.add_argument("--mlflow", action="store_true", help="paramètres, courbes et résultats dans MLflow")
    parser.add_argument("--mlflow-modele", action="store_true", help="enregistrer aussi le modèle (≈ 2,2 Go) dans MLflow")
    args = parser.parse_args()

    import torch
    from sentence_transformers.cross_encoder import (CrossEncoder, CrossEncoderTrainer,
                                                     CrossEncoderTrainingArguments)
    from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    cuda = torch.cuda.is_available()
    if not cuda and not args.essai:
        print("Aucun GPU : l'entraînement complet se lance sur le PC équipé de la carte NVIDIA "
              "(ou --essai pour vérifier le pipeline ici).")
        return 2
    train_rows, val_rows = load("train"), load("val")
    train = to_pairs(train_rows)
    if args.essai:
        train, val_rows = train.select(range(min(32, len(train)))), val_rows[:4]
    n_pos = sum(1 for y in train["label"] if y == 1.0)
    pos_weight = (len(train) - n_pos) / max(n_pos, 1)

    model = CrossEncoder(args.base, num_labels=1, max_length=512, device="cuda" if cuda else "cpu")
    model.model.get_input_embeddings().requires_grad_(False)       # table des mots figée (voir l'en-tête)
    trainable = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

    out_dir = Path(args.sortie)
    work_dir = ROOT / "models" / f"_entrainement_{datetime.now():%Y%m%d_%H%M}"
    training_args = CrossEncoderTrainingArguments(
        output_dir=str(work_dir), num_train_epochs=args.epochs, max_steps=4 if args.essai else -1,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=32, learning_rate=args.lr,
        warmup_steps=0.1, optim="adafactor", gradient_checkpointing=cuda,
        bf16=cuda and torch.cuda.is_bf16_supported(), fp16=cuda and not torch.cuda.is_bf16_supported(),
        eval_strategy="no" if args.essai else "epoch", save_strategy="no", logging_steps=1 if args.essai else 10,
        seed=42, report_to=["mlflow"] if args.mlflow else ["none"], run_name=out_dir.name)
    evaluator = CrossEncoderRerankingEvaluator(samples=to_samples(val_rows), at_k=10, name="val",
                                               always_rerank_positives=True, write_csv=False)
    params = {"modele_base": args.base, "donnees": DATA_VERSION, "paires_entrainement": len(train),
              "questions_validation": len(val_rows), "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
              "pos_weight": round(pos_weight, 3), "parametres_entraines": trainable, "optimiseur": "adafactor",
              "table_des_mots": "figee", "separation": "test = SN-800, FL-96, PRC-B05, PRC-S05"}
    print(json.dumps(params, ensure_ascii=False, indent=2))

    run = None
    if args.mlflow:
        import mlflow
        s = get_settings()
        os.environ.setdefault("MLFLOW_TRACKING_URI", s.mlflow_tracking_uri)
        mlflow.set_tracking_uri(s.mlflow_tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        run = mlflow.start_run(run_name=f"{out_dir.name}_{datetime.now():%Y%m%d_%H%M}")
        mlflow.log_params(params)
        mlflow.log_artifact(str(DATA / "stats.json"))
    try:
        trainer = CrossEncoderTrainer(model=model, args=training_args, train_dataset=train,
                                      loss=BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(pos_weight)),
                                      evaluator=evaluator)
        trainer.train()
        if args.essai:
            print("\nEssai terminé : le pipeline fonctionne (aucun modèle enregistré).")
            return 0
        model.save_pretrained(str(out_dir))
        print(f"\nModèle adapté : {out_dir}")

        results = compare({"reranker_origine": args.base, "reranker_adapte": str(out_dir)}, "test")
        print_table(results, "test")
        path = save(results, "test", {"entrainement": params})
        print(f"\nDétail : {path}")
        if run:
            import mlflow
            for name, r in results.items():
                a = r["agregats"]
                mlflow.log_metrics({f"test_{name}_{m.replace('@', '_at_')}": a[m] for m in ("top1", "ndcg@5", "mrr@10")})
            mlflow.log_artifact(str(path))
            if args.mlflow_modele:
                mlflow.log_artifacts(str(out_dir), artifact_path="reranker_v1")
    finally:
        if run:
            import mlflow
            mlflow.end_run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
