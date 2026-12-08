"""Import du jeu externe ViDoRe v3 industrial : sélection et conversion, sans réseau (données factices)."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import import_vidore as iv  # noqa: E402

from eval.metrics import ranked_documents, retrieval_scores  # noqa: E402


def test_slug():
    assert iv.slug("TO_00-25-172") == "vidore_to_00-25-172"
    assert iv.slug("TO_1.2") == "vidore_to_1-2"


def test_choisit_les_manuels_les_plus_riches_dans_le_budget():
    pages = {"A": 100, "B": 50, "C": 300, "D": 40, "E": 10}
    questions = Counter({"A": 10, "B": 20, "C": 90, "D": 1})      # E sans question
    tailles = {"A": 5, "B": 5, "C": 5, "D": 30, "E": 1}           # D trop lourd
    assert iv.choose_documents(pages, questions, tailles, budget=160) == ["A", "B"]
    assert iv.choose_documents(pages, questions, tailles, budget=400) == ["B", "C"]
    assert iv.choose_documents(pages, questions, tailles, budget=10) == []


def test_categorie():
    assert iv.categorie({"content_type": ["text"], "source_type": "text"}) == "texte"
    assert iv.categorie({"content_type": ["Table", "Chart"]}) == "image"
    assert iv.categorie({"source_type": "image"}) == "image"
    assert iv.categorie({}) == "texte"


QUERIES = [
    {"query_id": 1, "query": " Quel couple de serrage ? ", "language": "french", "content_type": ["text"],
     "answer": "25 N.m", "query_format": "question"},
    {"query_id": 2, "query": "What torque?", "language": "english", "content_type": ["text"]},
    {"query_id": 3, "query": "Quel schéma ?", "language": "french", "content_type": ["diagram"]},
    {"query_id": 4, "query": "Question hors sélection", "language": "french", "content_type": ["text"]},
    {"query_id": 5, "query": "Sans page pertinente", "language": "french", "content_type": ["text"]},
]
RELEVANT = {1: [("A", 0), ("A", 4)], 2: [("A", 0)], 3: [("A", 2), ("B", 9)], 4: [("A", 1), ("Z", 3)]}


def test_scenarios_en_francais_dans_la_selection():
    out = iv.build_scenarios(QUERIES, RELEVANT, {"A", "B"})
    assert [s["id"] for s in out] == ["VID-1", "VID-3"]
    s1, s3 = out
    assert s1["question"] == "Quel couple de serrage ?"
    assert s1["attendu"] == {"documents": ["vidore_a"]}
    assert s1["pages_attendues"] == ["vidore_a:1", "vidore_a:5"]           # pages comptées à partir de 1
    assert s1["reponse_reference"] == "25 N.m" and s1["source"] == "vidore" and s1["photo"] is None
    assert s3["categorie"] == "image"
    assert s3["attendu"]["documents"] == ["vidore_a", "vidore_b"]


def test_scenario_au_format_du_jeu():
    from eval.scenarios import ATTENDU_KEYS, CATEGORIES
    for s in iv.build_scenarios(QUERIES, RELEVANT, {"A", "B"}):
        assert s["categorie"] in CATEGORIES and set(s["attendu"]) <= ATTENDU_KEYS
        assert {"id", "user", "question", "photo", "note", "source", "attendu"} <= set(s)


def test_metadata_au_format_du_corpus():
    m = iv.metadata_entry({"doc_id": "TO_00-25-172", "doc_year": 2019, "doc_language": "english"},
                          "corpus/TO_00-25-172.pdf")
    corpus = json.loads((ROOT / "data" / "corpus" / "metadata.json").read_text(encoding="utf-8"))
    communs = set.intersection(*(set(d) for d in corpus))          # champs présents dans tous les documents
    assert communs <= set(m)
    assert m["document_id"] == "vidore_to_00-25-172" and m["fichier"] == "corpus/TO_00-25-172.pdf"
    assert set(m["groupes_autorises"]) == {"responsable", "tech_reseau", "tech_stockage"}


def test_mesure_par_page():
    pages = ranked_documents(["vidore_a:5", "vidore_a:5", "vidore_a:2", "vidore_a:1"])
    scores = retrieval_scores(pages, ["vidore_a:1", "vidore_a:5"])
    assert scores["recall@5"] == 1.0 and scores["mrr@10"] == 1.0
