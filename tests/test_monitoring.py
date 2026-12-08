"""Suivi de l'API (api/monitoring.py, GET /metrics) : erreurs, latences et refus, sans identifiant ni contenu."""

import json

import pytest
from fastapi.testclient import TestClient

from agent.mcp_client import InMemoryMCPClient
from api.main import app, get_mcp, get_optional_vlm, get_store
from api.monitoring import METRICS, Metrics, percentile

client = TestClient(app)


def auth(user_id: str) -> dict:
    r = client.post("/auth/token", data={"username": user_id, "password": f"{user_id}-demo"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture(autouse=True)
def compteurs_vides():
    METRICS.reset()
    yield
    METRICS.reset()


def test_percentile_par_rang():
    assert percentile([], 95) is None
    assert percentile([3.0], 95) == 3.0
    values = [float(i) for i in range(1, 101)]        # 1 à 100
    assert percentile(values, 50) == 50.0 and percentile(values, 95) == 95.0


def test_compteurs_par_route():
    m = Metrics(clock=lambda: 0.0)
    for status, duree in [(200, 1.0), (200, 3.0), (500, 2.0), (401, 0.1), (404, 0.1), (429, 0.1), (403, 0.1)]:
        m.record("POST /ask", status, duree)
    snap = m.snapshot()
    ask = snap["routes"]["POST /ask"]
    assert ask["requetes"] == 7 and ask["erreurs_serveur"] == 1 and ask["taux_erreurs"] == round(1 / 7, 4)
    assert ask["refus"] == {"non_authentifie": 1, "interdit": 1, "introuvable_ou_interdit": 1, "quota_depasse": 1}
    assert ask["latence_mediane_s"] == 0.1 and ask["latence_p95_s"] == 3.0
    assert snap["requetes"] == 7 and snap["refus"]["quota_depasse"] == 1


def test_metrics_reserve_aux_responsables():
    assert client.get("/metrics").status_code == 401
    r = client.get("/metrics", headers=auth("tech_s01"))
    assert r.status_code == 403
    r = client.get("/metrics", headers=auth("resp_01"))
    assert r.status_code == 200
    body = r.json()
    assert body["refus"]["non_authentifie"] >= 1 and body["refus"]["interdit"] >= 1
    # Mémoire des demandes partagée par toute la suite : d'autres tests peuvent y avoir laissé un brouillon.
    assert body["demandes_en_attente"] == get_store().pending_count()


def test_refus_comptes_par_modele_de_route_sans_identifiant():
    app.dependency_overrides[get_mcp] = InMemoryMCPClient
    app.dependency_overrides[get_optional_vlm] = lambda: None
    try:
        thread_id = "demande-inconnue-7f3a"
        r = client.post(f"/agent/{thread_id}/approval", headers=auth("tech_s01"), json={"approved": True})
        assert r.status_code == 404
        client.get("/chemin-de-scan-9c1e")                              # adresse qui n'existe pas
    finally:
        app.dependency_overrides.clear()
    snap = client.get("/metrics", headers=auth("resp_01")).json()
    route = snap["routes"]["POST /agent/{thread_id}/approval"]
    assert route["requetes"] == 1 and route["refus"]["introuvable_ou_interdit"] == 1
    assert snap["routes"]["adresse inconnue"]["refus"]["introuvable_ou_interdit"] == 1
    text = json.dumps(snap)
    assert thread_id not in text and "chemin-de-scan" not in text and "tech_s01" not in text


def test_latence_enregistree_pour_une_requete_reussie():
    client.get("/health")
    route = METRICS.snapshot()["routes"]["GET /health"]
    assert route["requetes"] == 1 and route["erreurs_serveur"] == 0 and route["latence_mediane_s"] is not None
