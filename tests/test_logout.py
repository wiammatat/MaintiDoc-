"""Déconnexion (POST /auth/logout) : le jeton est révoqué côté API, pas seulement oublié par l'interface."""

import jwt
from fastapi.testclient import TestClient

from api.auth import RevokedTokens
from api.main import app
from common.access import get_user
from common.tokens import create_token

client = TestClient(app)


def login(user_id: str = "tech_s01") -> str:
    r = client.post("/auth/token", data={"username": user_id, "password": f"{user_id}-demo"})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_jeton_refuse_apres_deconnexion():
    token = login()
    assert client.get("/me", headers=bearer(token)).status_code == 200
    assert client.post("/auth/logout", headers=bearer(token)).status_code == 204
    assert client.get("/me", headers=bearer(token)).status_code == 401
    assert client.post("/search", headers=bearer(token), data={"question": "voyant"}).status_code == 401
    assert client.post("/auth/logout", headers=bearer(token)).status_code == 401    # déjà révoqué


def test_autre_session_du_meme_utilisateur_non_touchee():
    a, b = login(), login()
    assert client.post("/auth/logout", headers=bearer(a)).status_code == 204
    assert client.get("/me", headers=bearer(b)).status_code == 200


def test_deconnexion_sans_jeton_refusee():
    assert client.post("/auth/logout").status_code == 401


def test_chaque_jeton_a_un_identifiant_unique():
    t1, t2 = create_token(get_user("tech_s01"))[0], create_token(get_user("tech_s01"))[0]
    j1, j2 = (jwt.decode(t, options={"verify_signature": False})["jti"] for t in (t1, t2))
    assert j1 and j2 and j1 != j2


def test_liste_purgee_des_jetons_expires():
    now = [1_000.0]
    revoked = RevokedTokens(clock=lambda: now[0])
    revoked.add("ancien", expires=1_500.0)
    assert "ancien" in revoked
    now[0] = 2_000.0
    revoked.add("recent", expires=5_000.0)          # l'ajout purge les jetons déjà expirés
    assert "ancien" not in revoked and "recent" in revoked and len(revoked) == 1
