"""Quotas par utilisateur : fenêtre glissante d'une minute, 429 et Retry-After au-delà (api/quotas.py)."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.main import app, get_search_fn
from api.quotas import RateLimiter
from common.config import get_settings
from retrieval.search import SearchResult

client = TestClient(app)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# --- Compteur seul

def test_limite_atteinte_puis_liberee_apres_une_minute():
    clock = Clock()
    limiter = RateLimiter(clock)
    for _ in range(3):
        limiter.hit("modele:tech_s01", 3, "Trop.")
    with pytest.raises(HTTPException) as e:
        limiter.hit("modele:tech_s01", 3, "Trop.")
    assert e.value.status_code == 429 and e.value.headers["Retry-After"] == "60"
    clock.t += 59
    with pytest.raises(HTTPException) as e:
        limiter.hit("modele:tech_s01", 3, "Trop.")
    assert e.value.headers["Retry-After"] == "1"
    clock.t += 1                                   # la première requête sort de la fenêtre
    limiter.hit("modele:tech_s01", 3, "Trop.")


def test_compteurs_separes_par_utilisateur_et_par_type():
    limiter = RateLimiter(Clock())
    limiter.hit("modele:tech_s01", 1, "Trop.")
    limiter.hit("modele:tech_r01", 1, "Trop.")     # autre utilisateur
    limiter.hit("recherche:tech_s01", 1, "Trop.")  # autre type de requête
    with pytest.raises(HTTPException):
        limiter.hit("modele:tech_s01", 1, "Trop.")


def test_quota_a_zero_desactive():
    limiter = RateLimiter(Clock())
    for _ in range(100):
        limiter.hit("recherche:tech_s01", 0, "Trop.")


# --- Dans l'API

@pytest.fixture
def quotas(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "quota_search_per_minute", 2)
    monkeypatch.setattr(s, "quota_login_per_minute", 3)
    app.dependency_overrides[get_search_fn] = lambda: (lambda user, question, photo=None:
                                                       SearchResult(passages=[], images=[]))
    yield
    app.dependency_overrides.clear()


def _token(user_id):
    r = client.post("/auth/token", data={"username": user_id, "password": f"{user_id}-demo"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_api_recherche_limitee_par_utilisateur(quotas):
    s01, r01 = _token("tech_s01"), _token("tech_r01")
    for _ in range(2):
        assert client.post("/search", data={"question": "E01"}, headers=s01).status_code == 200
    r = client.post("/search", data={"question": "E01"}, headers=s01)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
    assert "Trop de recherches" in r.json()["detail"]
    assert client.post("/search", data={"question": "E01"}, headers=r01).status_code == 200   # autre compte


def test_api_connexion_limitee_par_identifiant(quotas):
    for _ in range(3):
        bad = client.post("/auth/token", data={"username": "tech_s01", "password": "mauvais"})
        assert bad.status_code == 401
    # Même le bon mot de passe est refusé tant que la minute n'est pas écoulée : la rafale est freinée.
    r = client.post("/auth/token", data={"username": "TECH_S01 ", "password": "tech_s01-demo"})
    assert r.status_code == 429
    assert client.post("/auth/token", data={"username": "tech_r01", "password": "tech_r01-demo"}).status_code == 200


def test_api_sans_connexion_pas_de_quota_consomme(quotas):
    """Une requête non authentifiée est refusée (401) avant le quota : elle ne bloque pas le vrai utilisateur."""
    for _ in range(5):
        assert client.post("/search", data={"question": "E01"}).status_code == 401
    assert client.post("/search", data={"question": "E01"}, headers=_token("tech_s01")).status_code == 200


def test_api_questions_au_modele_limitees(quotas, monkeypatch):
    """/ask et /agent partagent le quota « modèle » : il est compté avant même d'appeler le modèle."""
    from fastapi import status

    from api.main import get_vlm

    def no_vlm():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "VLM indisponible")

    monkeypatch.setattr(get_settings(), "quota_model_per_minute", 2)
    app.dependency_overrides[get_vlm] = no_vlm
    h = _token("tech_s01")
    assert client.post("/ask", data={"question": "E01"}, headers=h).status_code == 503
    assert client.post("/agent", data={"question": "E01"}, headers=h).status_code == 503
    r = client.post("/ask", data={"question": "E01"}, headers=h)
    assert r.status_code == 429 and "Trop de questions au modèle" in r.json()["detail"]
