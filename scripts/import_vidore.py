"""Jeu externe : manuels techniques réels de ViDoRe v3 « industrial » (Hugging Face, CC-BY 4.0), au format MaintiDoc.

    python scripts/import_vidore.py --liste            # sélection proposée, sans rien télécharger d'autre
    python scripts/import_vidore.py                    # télécharge et prépare data_vidore/ (~600 pages)
    python scripts/import_vidore.py --pages 300        # budget de pages plus petit (indexation plus courte)

Source : vidore/vidore_v3_industrial (révision figée ci-dessous) : 27 « Technical Orders » de l'US Air Force,
publics (« Distribution Statement A : approved for public release »), en anglais ; questions traduites en six
langues, dont 283 en français, avec les pages qui y répondent (annotées par des personnes).

Ce que fait le script, sans toucher au corpus synthétique (data/) :
1. choisit des manuels dans un budget de pages, ceux qui portent le plus de questions en français par page ;
2. télécharge leurs PDF d'origine dans data_vidore/corpus/ et écrit metadata.json au format du corpus ;
3. écrit data_vidore/eval/scenarios_vidore.jsonl : questions en français dont toutes les pages pertinentes sont
   dans la sélection, au format de eval/scenarios.jsonl, avec documents et pages attendus (pages comptées à
   partir de 1, comme le pipeline) et la réponse de référence ;
4. copie data/users.json (mêmes comptes ; les manuels sont ouverts aux trois groupes).

Ensuite, le pipeline MaintiDoc tourne tel quel sur ce dossier (README, « Jeu externe ViDoRe ») :
    $env:DATA_DIR="data_vidore"; $env:INDEX_VERSION="vidore1"
    python -m pipeline.ingest --no-store ; python -m pipeline.index
    python -m eval.run_retrieval --jeu data_vidore/eval/scenarios_vidore.jsonl
"""

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "vidore/vidore_v3_industrial"
REVISION = "e26c864724"          # révision lue le 2026-12-08 ; complétée par l'API au téléchargement
GROUPES = ["responsable", "tech_reseau", "tech_stockage"]
MAX_PDF_MO = 25                  # au-delà (TO_35-1-18 : 107 Mo, TO_36-1-191 : 380 Mo), document ignoré
ATTRIBUTION = ("ViDoRe v3 industrial (Illuin Technology et al.), https://huggingface.co/datasets/vidore/"
               "vidore_v3_industrial, licence CC-BY 4.0. Documents : US Air Force Technical Orders, "
               "Distribution Statement A (diffusion publique).")


# --------------------------------------------------------------------------- sélection (sans réseau, testable)

def slug(doc_id: str) -> str:
    return "vidore_" + doc_id.lower().replace(".", "-")


def choose_documents(pages_per_doc: dict[str, int], questions_per_doc: Counter, sizes_mo: dict[str, float],
                     budget: int) -> list[str]:
    """Manuels les plus riches en questions par page, dans le budget de pages ; ceux sans question sont ignorés."""
    candidates = [d for d in pages_per_doc if questions_per_doc[d] and sizes_mo.get(d, 0) <= MAX_PDF_MO]
    candidates.sort(key=lambda d: (-questions_per_doc[d] / max(pages_per_doc[d], 1), d))
    chosen, total = [], 0
    for d in candidates:
        if total + pages_per_doc[d] <= budget:
            chosen.append(d)
            total += pages_per_doc[d]
    return sorted(chosen)


def categorie(query: dict) -> str:
    """« image » si la réponse est dans une image, un schéma ou un graphique ; « texte » sinon."""
    kinds = {k.lower() for k in (query.get("content_type") or [])}
    visual = {"image", "infographic", "chart", "diagram", "figure"}
    return "image" if query.get("source_type") == "image" or kinds & visual else "texte"


def build_scenarios(queries: list[dict], relevant: dict[int, list[tuple[str, int]]], chosen: set[str],
                    user: str = "tech_s01") -> list[dict]:
    """Questions en français dont toutes les pages pertinentes sont dans les manuels choisis."""
    out = []
    for q in queries:
        pages = relevant.get(q["query_id"], [])
        if q.get("language") != "french" or not pages or any(doc not in chosen for doc, _ in pages):
            continue
        docs = sorted({slug(doc) for doc, _ in pages})
        out.append({
            "id": f"VID-{q['query_id']}", "categorie": categorie(q), "user": user, "question": q["query"].strip(),
            "photo": None, "source": "vidore", "note": f"ViDoRe v3 industrial, format {q.get('query_format')}",
            "attendu": {"documents": docs},
            "pages_attendues": sorted({f"{slug(doc)}:{page + 1}" for doc, page in pages}),
            "reponse_reference": q.get("answer"),
        })
    return out


def metadata_entry(doc: dict, fichier: str) -> dict:
    return {"document_id": slug(doc["doc_id"]), "titre": f"{doc['doc_id']} (USAF Technical Order, {doc.get('doc_year')})",
            "version": "v1", "famille": "industriel", "modele": None, "type": "manuel_technique",
            "fichier": fichier, "groupes_autorises": GROUPES, "langue": doc.get("doc_language"),
            "source": f"huggingface:{REPO}", "licence": "CC-BY-4.0 (jeu) ; diffusion publique (documents)"}


# --------------------------------------------------------------------------- téléchargement

def _load(revision: str):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download

    def table(config: str, columns=None):
        path = hf_hub_download(REPO, f"{config}/test-00000-of-00001.parquet", repo_type="dataset", revision=revision)
        return pq.read_table(path, columns=columns).to_pylist()

    docs = table("documents_metadata")
    queries = table("queries")
    qrels = table("qrels", ["query_id", "corpus_id", "score"])
    # Corpus : seulement les colonnes d'identification (les images de pages, ~2 Go, ne sont pas téléchargées).
    fs = HfFileSystem()
    pages = {}
    for f in sorted(fs.glob(f"datasets/{REPO}@{revision}/corpus/*.parquet")):
        with fs.open(f) as fh:
            for row in pq.read_table(fh, columns=["corpus_id", "doc_id", "page_number_in_doc"]).to_pylist():
                pages[row["corpus_id"]] = (row["doc_id"], row["page_number_in_doc"])
    return docs, queries, qrels, pages


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", type=int, default=600, help="budget de pages des manuels choisis (défaut 600)")
    parser.add_argument("--sortie", type=Path, default=ROOT / "data_vidore", help="dossier de sortie")
    parser.add_argument("--liste", action="store_true", help="afficher la sélection sans télécharger les PDF")
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True)
    revision = info.sha
    sizes = {Path(s.rfilename).stem: (s.size or 0) / 1e6 for s in info.siblings if s.rfilename.startswith("pdfs/")}
    docs, queries, qrels, pages = _load(revision)

    relevant: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for r in qrels:
        if r["score"] > 0 and r["corpus_id"] in pages:
            relevant[r["query_id"]].append(pages[r["corpus_id"]])
    french = [q for q in queries if q.get("language") == "french"]
    per_doc = Counter(doc for q in french for doc in {d for d, _ in relevant.get(q["query_id"], [])})
    by_id = {d["doc_id"]: d for d in docs}
    chosen = choose_documents({d: by_id[d]["page_number"] for d in by_id}, per_doc, sizes, args.pages)
    scenarios = build_scenarios(queries, relevant, set(chosen))

    print(f"Révision {revision[:10]} · {len(french)} questions en français · {len(docs)} manuels")
    for d in chosen:
        print(f"  {d:<22} {by_id[d]['page_number']:>4} pages  {sizes.get(d, 0):6.1f} Mo  {per_doc[d]:>3} questions")
    print(f"Sélection : {len(chosen)} manuels, {sum(by_id[d]['page_number'] for d in chosen)} pages, "
          f"{len(scenarios)} scénarios ({Counter(s['categorie'] for s in scenarios)})")
    if args.liste:
        return 0

    out = args.sortie
    (out / "corpus").mkdir(parents=True, exist_ok=True)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    meta = []
    for d in chosen:
        src = hf_hub_download(REPO, f"pdfs/{d}.pdf", repo_type="dataset", revision=revision)
        shutil.copyfile(src, out / "corpus" / f"{d}.pdf")
        meta.append(metadata_entry(by_id[d], f"corpus/{d}.pdf"))
    (out / "corpus" / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "eval" / "scenarios_vidore.jsonl", "w", encoding="utf-8") as f:
        for s in scenarios:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    shutil.copyfile(ROOT / "data" / "users.json", out / "users.json")
    (out / "SOURCE.md").write_text(f"# Source\n\n{ATTRIBUTION}\n\nRévision : {revision}\n", encoding="utf-8")
    print(f"Écrit : {out}  (corpus, metadata.json, eval/scenarios_vidore.jsonl, users.json, SOURCE.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
