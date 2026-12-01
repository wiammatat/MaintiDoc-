"""Jeu de données du fine-tuning du reranker (étapes 2.1 et 2.2 de la feuille de route).

Chaque exemple est une question, un passage positif (celui qui répond) et des passages négatifs difficiles
(qui ressemblent au bon sans l'être). Le corpus étant synthétique, la bonne réponse est connue par construction :
les questions sont écrites à partir du contenu du générateur (scripts/corpus_content.py), et chaque passage est
retrouvé dans les éléments réellement indexés (data/processed/elements.jsonl).

Négatifs difficiles, choisis par des règles vérifiables (jamais un passage du même modèle qui pourrait aussi
répondre) :
- alarme : la même ligne de code dans le tableau d'alarmes d'un AUTRE modèle de la famille (piège du mélange
  des modèles), et l'autre moitié du tableau du bon modèle (codes différents) ;
- seuil : le seuil d'un autre modèle de la famille (55 / 60 / 65 °C, 70 / 75 / 80 °C) ;
- caractéristiques : la fiche et la présentation d'un autre modèle de la famille ;
- voyants : le tableau des voyants de l'AUTRE famille (L2 orange = disque sur une baie, port sur un switch) ;
- procédures : une autre procédure de la même famille.

Séparation par document (étape 2.2) : les documents de la SN-800, du FL-96 et des procédures PRC-B05 et
PRC-S05 forment le jeu de TEST. Ils n'apparaissent jamais à l'entraînement, ni comme positif ni comme négatif.
La validation est tirée du reste par groupe de questions (toutes les formulations d'une même question restent
ensemble), pour qu'une reformulation vue à l'entraînement ne serve pas à valider.

    python -m finetuning.dataset            # écrit finetuning/data/{train,val,test}.jsonl + échantillon à vérifier
"""

import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

from common.config import get_settings
from indexing.text_index import context_text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from corpus_content import FAMILLES  # noqa: E402

OUT = Path(__file__).with_name("data")
TEST_MODELES = {"SN-800", "FL-96"}
TEST_DOCS = {"procedure_baie_prc-b05", "procedure_switch_prc-s05"}
VAL_PERCENT = 15
NEG_TRAIN = 3          # négatifs par question pour l'entraînement et la validation
VERSION = "v1"


# --------------------------------------------------------------------------- éléments indexés

def load_elements(path: Path | None = None) -> dict[str, list[dict]]:
    """Éléments textuels (ceux que le reranker relit : pas les pages entières), regroupés par document."""
    path = path or get_settings().data_dir / "processed" / "elements.jsonl"
    by_doc: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["type"] != "page" and e.get("text"):
            by_doc.setdefault(e["document_id"], []).append(e)
    return by_doc


def uid(e: dict) -> str:
    return f"{e['document_id']}:{e['version']}:{e['element_id']}"


def is_test_doc(doc_id: str) -> bool:
    return doc_id in TEST_DOCS or any(doc_id.endswith(m.lower()) for m in TEST_MODELES)


def split_of(doc_id: str, group: str) -> str:
    if is_test_doc(doc_id):
        return "test"
    return "val" if int(hashlib.md5(group.encode()).hexdigest(), 16) % 100 < VAL_PERCENT else "train"


# --------------------------------------------------------------------------- questions

def _doc(kind: str, famille: str, modele: str) -> str:
    return f"{kind}_{famille}_{modele.lower()}"


def _find(by_doc, doc_id, *needles, type_=None) -> dict | None:
    for e in by_doc.get(doc_id, []):
        if (type_ is None or e["type"] == type_) and all(n in e["text"] for n in needles):
            return e
    return None


def _articles(famille: str) -> dict:
    return {"le": "la", "un": "une", "Le": "La"} if famille == "baie" else {"le": "le", "un": "un", "Le": "Le"}


def build_queries(by_doc: dict[str, list[dict]]) -> list[dict]:
    """Questions avec leurs positifs et leurs négatifs candidats (du plus difficile au moins difficile)."""
    out = []

    def add(group, kind, query, positives, negatives):
        positives = [p for p in positives if p]
        if positives:
            out.append({"groupe": group, "type": kind, "query": query, "positives": positives,
                        "negatives": [n for n in negatives if n and n not in positives]})

    for fam, F in FAMILLES.items():
        modeles = list(F["modeles"])
        other_fam = next(f for f in FAMILLES if f != fam)
        for modele in modeles:
            a = _articles(fam)
            autres = [m for m in modeles if m != modele]
            alarmes = _doc("alarmes", fam, modele)
            manuel = _doc("manuel", fam, modele)
            fiche = _doc("fiche", fam, modele)

            # Alarmes : 6 formulations par code. Négatifs : même code chez un autre modèle de la famille (le plus
            # difficile : texte identique, seul le modèle du titre change), autre moitié du tableau du bon modèle,
            # puis le code de même numéro dans l'autre famille (E01 / F01 : même voyant, autre sens).
            for code, label, _, _, _ in F["alarmes"]:
                row = f"| {code} |"
                twin = f"| {FAMILLES[other_fam]['code_prefix']}{code[1:]} |"
                pos = _find(by_doc, alarmes, row, type_="table")
                negs = [_find(by_doc, _doc("alarmes", fam, m), row, type_="table") for m in autres]
                negs += [e for e in by_doc.get(alarmes, []) if e["type"] == "table" and row not in e["text"]]
                negs += [_find(by_doc, _doc("alarmes", other_fam, m), twin, type_="table")
                         for m in FAMILLES[other_fam]["modeles"]]
                low = label[0].lower() + label[1:]
                for q in (f"Que signifie l'alarme {code} sur {a['un']} {modele} ?",
                          f"{a['Le']} {modele} affiche le code {code} : que faut-il faire ?",
                          f"Quelle est la cause probable de l'alarme « {label} » sur {a['le']} {modele} ?",
                          f"{label} sur {a['le']} {modele} : quelle action mener ?",
                          f"j'ai l'alarme {code} sur {a['le']} {modele}, c'est grave ?",
                          f"Code {code} ({low}) sur {modele} : quelle procédure suivre ?"):
                    add(f"alarme:{modele}:{code}", "alarme", q, [pos], negs)

            # Seuil d'alarme (la note de service change celui de la SN-400 : question exclue, voir docs).
            seuil = F["seuil"]
            if (modele, seuil["code"]) != ("SN-400", "E03"):
                needle = f"Le seuil de l'alarme {seuil['code']}"
                pos = _find(by_doc, manuel, needle)
                negs = [_find(by_doc, _doc("manuel", fam, m), needle) for m in autres]
                for q in (f"Quel est le seuil de l'alarme {seuil['code']} sur {a['le']} {modele} ?",
                          f"À partir de quelle {seuil['label']} l'alarme {seuil['code']} se déclenche sur "
                          f"{a['un']} {modele} ?"):
                    add(f"seuil:{modele}", "seuil", q, [pos], negs)

            # Caractéristiques : la fiche (et la présentation du manuel, qui les reprend) du bon modèle.
            specs = F["modeles"][modele]
            questions = ({"capacite_brute": "Quelle est la capacité brute de {le} {m} ?",
                          "disques": "Combien de disques contient {le} {m}, et de quelle taille ?",
                          "ports_hotes": "Combien de ports hôtes a {le} {m} ?",
                          "alimentation": "Quelles alimentations équipent {le} {m} ?"} if fam == "baie" else
                         {"ports": "Combien de ports a {le} {m} ?",
                          "debit": "Quel est le débit par port du {m} ?",
                          "alimentation": "Quelles alimentations équipent {le} {m} ?",
                          "licences": "Combien de ports sont activés de base sur {le} {m} ?"})
            for key, template in questions.items():
                value = str(specs[key])
                pos = [e for d in (fiche, manuel) for e in by_doc.get(d, []) if value in e["text"]]
                # Fiche puis présentation d'un autre modèle, sauf si elles donnent la même valeur (ex. même débit
                # pour les trois switchs) : ce ne serait plus un négatif.
                negs = [e for m in autres for e in (_find(by_doc, _doc("fiche", fam, m), "| Caractéristique |"),
                                                    _find(by_doc, _doc("manuel", fam, m), f"{m} est "))
                        if e and value not in e["text"]]
                add(f"spec:{modele}:{key}", "caracteristique", template.format(le=a["le"], m=modele), pos, negs)

            # Voyants : le tableau du bon modèle ; négatifs = tableaux de l'AUTRE famille (même disposition,
            # autre sens). Les tableaux des autres modèles de la même famille disent la même chose : ni positifs,
            # ni négatifs.
            table_voyants = _find(by_doc, manuel, "| Voyant |", type_="table")
            negs = [_find(by_doc, _doc("manuel", other_fam, m), "| Voyant |", type_="table")
                    for m in FAMILLES[other_fam]["modeles"]]
            for led, couleur, _ in F["voyants"]:
                for q in (f"Que signifie le voyant {led} {couleur} sur {a['un']} {modele} ?",
                          f"Voyant {couleur} ({led}) allumé sur {a['le']} {modele} : qu'est-ce que ça veut dire ?"):
                    add(f"voyant:{modele}:{led}", "voyant", q, [table_voyants], negs)

            # Mise sous tension et arrêt : négatifs = même passage de l'autre famille (consignes différentes).
            for verbe, needle in (("démarrer", "Mise sous tension"), ("arrêter", "Arrêt :")):
                pos = _find(by_doc, manuel, needle)
                negs = [_find(by_doc, _doc("manuel", other_fam, m), needle) for m in FAMILLES[other_fam]["modeles"]]
                add(f"tension:{modele}:{verbe}", "mise_sous_tension",
                    f"Comment {verbe} {a['le']} {modele} correctement ?", [pos], negs)

        # Procédures (communes à la famille) : négatifs = autres procédures de la famille.
        procs = [(pid, titre, f"procedure_{fam}_{pid.lower()}") for pid, titre, *_ in F["procedures"]]
        for pid, titre, doc_id in procs:
            others = [d for _, _, d in procs if d != doc_id]
            steps = [e for e in by_doc.get(doc_id, []) if e["type"] == "passage"]
            table = [e for e in by_doc.get(doc_id, []) if e["type"] == "table"]
            neg_steps = [e for d in others for e in by_doc.get(d, []) if e["type"] == "passage"]
            neg_table = [e for d in others for e in by_doc.get(d, []) if e["type"] == "table"]
            low = titre[0].lower() + titre[1:]
            add(f"procedure:{pid}", "procedure", f"Quelle est la procédure de {low} ?", steps, neg_steps)
            add(f"procedure:{pid}", "procedure", f"{titre} : quelles sont les étapes ?", steps, neg_steps)
            add(f"outillage:{pid}", "procedure", f"Quel outillage faut-il prévoir pour : {low} ?", table, neg_table)
    return out


# --------------------------------------------------------------------------- séparation et écriture

def make_splits(queries: list[dict]) -> dict[str, list[dict]]:
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for i, q in enumerate(queries):
        split = split_of(q["positives"][0]["document_id"], q["groupe"])
        negs = q["negatives"]
        if split != "test":                    # aucun document de test à l'entraînement, même en négatif
            negs = [n for n in negs if not is_test_doc(n["document_id"])][:NEG_TRAIN]
        if not negs:
            continue
        splits[split].append({
            "id": f"{split}-{len(splits[split]) + 1:04d}", "groupe": q["groupe"], "type": q["type"],
            "query": q["query"],
            "positive_uids": [uid(p) for p in q["positives"]], "positives": [context_text(p) for p in q["positives"]],
            "negative_uids": [uid(n) for n in negs], "negatives": [context_text(n) for n in negs]})
    return splits


def triplets(rows: list[dict]) -> list[tuple[str, str, str]]:
    """(question, positif, négatif) : un triplet par négatif, avec le premier positif."""
    return [(r["query"], r["positives"][0], n) for r in rows for n in r["negatives"]]


def write_sample(rows: list[dict], path: Path, n: int = 60) -> None:
    """Échantillon à vérifier à la main (étape 2.1 : « vérifiés à la main ») : une ligne par triplet."""
    rng = random.Random(42)
    sample = rng.sample([(r, i) for r in rows for i in range(len(r["negatives"]))], min(n, sum(map(
        lambda r: len(r["negatives"]), rows))))

    def short(t: str) -> str:
        return " ".join(t.split())[:300]

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "question", "positif (document)", "positif (texte)", "négatif (document)",
                    "négatif (texte)", "valide (o/n)", "commentaire"])
        for r, i in sample:
            w.writerow([r["id"], r["query"], r["positive_uids"][0], short(r["positives"][0]),
                        r["negative_uids"][i], short(r["negatives"][i]), "", ""])


def build(out: Path = OUT, elements: Path | None = None) -> dict[str, list[dict]]:
    splits = make_splits(build_queries(load_elements(elements)))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                           encoding="utf-8")
    write_sample(splits["train"] + splits["val"], out / "echantillon_a_verifier.csv")
    stats = {name: {"questions": len(rows), "triplets": len(triplets(rows)),
                    "par_type": dict(Counter(r["type"] for r in rows))} for name, rows in splits.items()}
    (out / "stats.json").write_text(json.dumps({"version": VERSION, "splits": stats}, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    return splits


def main() -> None:
    splits = build()
    total = 0
    for name, rows in splits.items():
        n = len(triplets(rows))
        total += n
        types = ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["type"] for r in rows).items()))
        print(f"{name:<5} {len(rows):>4} questions  {n:>5} triplets   ({types})")
    print(f"total {total} triplets -> {OUT}")
    print(f"À vérifier à la main : {OUT / 'echantillon_a_verifier.csv'} (colonne « valide »)")


if __name__ == "__main__":
    main()
