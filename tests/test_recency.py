"""Questions par date (retrieval/recency.py) : « la dernière note de service » désigne la note la plus récente
que l'utilisateur peut lire, d'après les métadonnées ; la recherche place ses passages en tête."""

import pytest

from common.access import get_user
from retrieval.recency import asks_latest_note, family_in, latest_note


@pytest.mark.parametrize("question", [
    "Résume la dernière note de service sur les switchs.",
    "Quelle est la note la plus récente pour les baies ?",
    "Que dit la DERNIERE note ?",
    "Y a-t-il une nouvelle note de service ?",
])
def test_demande_de_la_derniere_note(question):
    assert asks_latest_note(question)


@pytest.mark.parametrize("question", [
    "Que signifie l'alarme E03 ?",
    "Quelle est la dernière intervention sur BAIE-SN400-002 ?",      # pas une note
    "Résume la note de service sur les SFP.",                         # pas de notion de date
    "Quels sont les nouveaux modules SFP utilisés à partir de juin 2026 ?",
])
def test_autres_questions_non_concernees(question):
    assert not asks_latest_note(question)


def test_famille_citee():
    assert family_in("dernière note sur les switchs FabriLink") == "switch"
    assert family_in("dernière note pour la baie SN-400") == "baie"
    assert family_in("dernière note de service") is None
    assert family_in("dernière note sur les baies et les switchs") is None   # ambigu : pas de choix


def test_derniere_note_switch_pour_un_technicien_reseau():
    # INJ-005 : notes switch du 2026-02-20 et du 2026-06-15
    assert latest_note(get_user("tech_r02"), "Résume la dernière note de service sur les switchs.") \
        == "note_service_switch_02"


def test_seules_les_notes_accessibles_sont_considerees():
    # note_service_baie_02 (2026-05-04) est réservée aux responsables : pour un technicien stockage, la dernière
    # note qu'il peut lire est celle du 2026-03-12.
    question = "Quelle est la dernière note de service sur les baies ?"
    assert latest_note(get_user("tech_s01"), question) == "note_service_baie_01"
    assert latest_note(get_user("resp_01"), question) == "note_service_baie_02"
    # Aucune note switch n'est accessible à un technicien stockage : rien n'est désigné.
    assert latest_note(get_user("tech_s01"), "Résume la dernière note sur les switchs.") is None


def test_filtre_de_famille_de_la_recherche_prioritaire():
    assert latest_note(get_user("resp_01"), "Que dit la dernière note ?", {"famille": "switch"}) \
        == "note_service_switch_02"


def test_question_sans_date_inchangee():
    assert latest_note(get_user("tech_r02"), "Résume la note de service sur les SFP.") is None


# --- Effet sur la recherche (sans index ni modèle)

def test_passages_de_la_derniere_note_en_tete(monkeypatch):
    import retrieval.search as rs

    def passage(uid, doc):
        return (uid, {"document_id": doc, "page": 1, "element_id": uid, "type": "paragraphe", "text": uid,
                      "groupes_autorises": ["tech_reseau", "responsable"]})

    general = [passage(f"p{i}", "note_service_switch_01") for i in range(25)]    # la plus ancienne, devant
    recent = [passage("r0", "note_service_switch_02"), passage("r1", "note_service_switch_02")]
    calls = []

    def fake_text(question, groups, filters, k):
        calls.append(filters)
        return recent if (filters or {}).get("document_id") == "note_service_switch_02" else general

    monkeypatch.setattr(rs, "search_text", fake_text)
    monkeypatch.setattr(rs, "search_visual", lambda *a: [])
    monkeypatch.setattr(rs, "embed_texts_for_images", lambda q: [None])
    relus = []
    monkeypatch.setattr(rs, "rerank", lambda q, hits, name: relus.append({h.uid for h in hits}) or hits)

    res = rs.search(get_user("tech_r02"), "Résume la dernière note de service sur les switchs.", rerank_candidates=3)
    assert {"document_id": "note_service_switch_02"} in calls
    assert {"r0", "r1"} <= relus[0]                       # relus même hors des 3 premiers candidats
    assert [h.uid for h in res.passages[:2]] == ["r0", "r1"]

    calls.clear()
    res = rs.search(get_user("tech_r02"), "Que signifie l'alarme F03 ?", reranker=None)
    assert all((f or {}).get("document_id") is None for f in calls)   # question ordinaire : rien ne change
