"""Jeu de données du fine-tuning du reranker (étapes 2.1 et 2.2) et calcul de la comparaison (2.4), sans modèle."""

import json
import sys

import pytest

from common.config import get_settings
from finetuning import dataset as ds
from finetuning.compare import aggregate, score_rows

ELEMENTS = get_settings().data_dir / "processed" / "elements.jsonl"
pytestmark = pytest.mark.skipif(not ELEMENTS.exists(), reason="corpus non ingéré (python -m pipeline.ingest)")
sys.path.insert(0, str(ds.ROOT / "scripts"))
from corpus_content import FAMILLES  # noqa: E402


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    return ds.build(tmp_path_factory.mktemp("ft"))


def _all(splits):
    return [r for rows in splits.values() for r in rows]


def test_taille_dans_la_cible_de_la_feuille_de_route(splits):
    n = len(ds.triplets(splits["train"])) + len(ds.triplets(splits["val"]))
    assert 800 <= n <= 1500                       # « 800 à 1 500 triplets »
    assert splits["test"] and all(len(splits[s]) for s in splits)


def test_aucun_document_de_test_a_l_entrainement(splits):
    for name in ("train", "val"):
        for r in splits[name]:
            docs = {u.split(":")[0] for u in r["positive_uids"] + r["negative_uids"]}
            assert not any(ds.is_test_doc(d) for d in docs), (r["id"], docs)
    assert all(ds.is_test_doc(r["positive_uids"][0].split(":")[0]) for r in splits["test"])


def test_reformulations_d_une_question_dans_un_seul_jeu(splits):
    groups = {name: {r["groupe"] for r in rows} for name, rows in splits.items()}
    assert not groups["train"] & groups["val"] and not groups["train"] & groups["test"]


def test_aucun_positif_parmi_les_negatifs(splits):
    for r in _all(splits):
        assert not set(r["positive_uids"]) & set(r["negative_uids"])
        assert len(r["positives"]) == len(r["positive_uids"]) and len(r["negatives"]) == len(r["negative_uids"])


def test_alarme_positif_contient_le_code_du_bon_modele(splits):
    for r in _all(splits):
        if r["type"] != "alarme":
            continue
        code = r["groupe"].split(":")[2]
        modele = r["groupe"].split(":")[1]
        assert f"| {code} |" in r["positives"][0] and modele in r["positive_uids"][0].upper().replace("_", "-")
        # le négatif le plus difficile : même code, autre modèle de la même famille
        famille = "baie" if code.startswith("E") else "switch"
        assert any(u.startswith(f"alarmes_{famille}_") and modele.lower() not in u for u in r["negative_uids"])


def test_voyants_negatifs_de_l_autre_famille_seulement(splits):
    for r in _all(splits):
        if r["type"] == "voyant":
            fam = r["positive_uids"][0].split("_")[1]
            assert all(u.split("_")[1] != fam for u in r["negative_uids"]), r["negative_uids"]


def test_caracteristique_negatif_ne_donne_pas_la_bonne_valeur(splits):
    for r in _all(splits):
        if r["type"] == "caracteristique":
            _, modele, key = r["groupe"].split(":")
            fam = "baie" if modele.startswith("SN") else "switch"
            value = str(FAMILLES[fam]["modeles"][modele][key])
            assert all(value in p for p in r["positives"])
            assert not any(value in n for n in r["negatives"]), (r["query"], value)


def test_seuil_sn400_exclu_car_la_note_de_service_le_modifie(splits):
    assert not any(r["groupe"] == "seuil:SN-400" for r in _all(splits))


def test_generation_deterministe(splits, tmp_path):
    again = ds.build(tmp_path)
    assert again == splits
    sample = (tmp_path / "echantillon_a_verifier.csv").read_text(encoding="utf-8-sig").splitlines()
    assert sample[0].startswith("id;question") and len(sample) == 61
    assert json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))["version"] == ds.VERSION


# --------------------------------------------------------------------------- comparaison (2.4)

class FakeModel:
    """Score = 1 si le passage contient le mot attendu, sinon 0 (le premier candidat gagne en cas d'égalité)."""

    def __init__(self, word):
        self.word = word

    def predict(self, pairs, **_):
        return [1.0 if self.word in p else 0.0 for _, p in pairs]


ROWS = [{"id": "t1", "type": "alarme", "query": "q", "positive_uids": ["pos"], "positives": ["bon passage"],
         "negative_uids": ["n1", "n2"], "negatives": ["piège A", "piège B"]}]


def test_metriques_bon_classement():
    q = score_rows(FakeModel("bon"), ROWS)[0]
    assert (q["top1"], q["ndcg@5"], q["mrr@10"], q["premier"]) == (1.0, 1.0, 1.0, "pos")


def test_metriques_mauvais_classement():
    q = score_rows(FakeModel("piège B"), ROWS)[0]
    assert q["top1"] == 0.0 and q["premier"] == "n2" and q["mrr@10"] == 0.5
    a = aggregate([q])
    assert a["questions"] == 1 and a["par_type"]["alarme"]["n"] == 1
