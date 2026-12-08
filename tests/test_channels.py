"""Messageries (channels/) : liaison des comptes, appel de l'agent au nom de l'utilisateur lié, authentification des
appels de Telegram, WhatsApp et Discord. Sans réseau : faux clients HTTP et signatures produites par le test."""

import hashlib
import hmac
import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient
from pydantic import SecretStr

import channels.gateway as gw
from channels.core import HELP, Channels, Incoming
from channels.format import agent_text
from channels.links import LinkStore
from common.config import get_settings
from ui.client import ApiError

ANSWER = {"thread_id": "t1", "status": "termine",
          "answer": {"status": "answered", "answer": "Disque défaillant.",
                     "citations": [{"document_id": "manuel_baie_sn-400", "page": 2, "element_id": "table_2_1_1"}],
                     "uncertainties": []}}
DRAFT = {"thread_id": "t2", "status": "en_attente_approbation", "answer": ANSWER["answer"],
         "ticket_draft": {"equipment_id": "BAIE-SN400-002", "title": "Disque L2", "description": "..."}}


class FakeApi:
    """Client de l'API enregistré : question reçue, jeton utilisé, déconnexion."""

    def __init__(self, response=ANSWER, error: ApiError | None = None):
        self.response, self.error, self.calls, self.logged_out = response, error, [], False

    def __call__(self, token):
        self.token = token
        return self

    def agent(self, question, photo=None):
        self.calls.append((question, photo))
        if self.error:
            raise self.error
        return self.response

    def logout(self):
        self.logged_out = True


@pytest.fixture
def links():
    return LinkStore(None)


def link(links, canal="telegram", compte="42", user="tech_s01"):
    code, _ = links.create_code(user)
    assert links.consume(code, canal, compte) == user


# --- Liaison des comptes

def test_code_a_usage_unique(links):
    code, ttl = links.create_code("tech_s01")
    assert len(code) == 8 and ttl == get_settings().channels_link_minutes * 60
    assert links.consume(code.lower(), "telegram", "42") == "tech_s01"     # casse indifférente
    assert links.consume(code, "telegram", "99") is None                   # déjà utilisé
    assert links.user_for("telegram", "42") == "tech_s01" and links.user_for("telegram", "99") is None


def test_code_expire_et_nouveau_code_annule_l_ancien():
    now = [1_000.0]
    links = LinkStore(None, clock=lambda: now[0])
    old, ttl = links.create_code("tech_s01")
    new, _ = links.create_code("tech_s01")
    assert links.consume(old, "telegram", "1") is None
    now[0] += ttl + 1
    assert links.consume(new, "telegram", "1") is None                    # expiré


def test_code_jamais_stocke_en_clair(tmp_path):
    path = tmp_path / "liens.db"
    code, _ = LinkStore(path).create_code("tech_s01")
    assert code.encode() not in path.read_bytes()


def test_deliaison(links):
    link(links)
    assert links.unlink("telegram", "42") and links.user_for("telegram", "42") is None
    assert [c for c, _ in links.links_of("tech_s01")] == []


# --- Traitement d'un message

def test_compte_non_lie_ne_recoit_que_la_marche_a_suivre(links):
    api = FakeApi()
    assert Channels(links, api).handle(Incoming("telegram", "42", "voyant orange ?")) == HELP
    assert api.calls == []


def test_liaison_depuis_la_messagerie(links):
    code, _ = links.create_code("tech_s01")
    ch = Channels(links, FakeApi())
    assert "Compte lié" in ch.handle(Incoming("telegram", "42", f"/lier {code}"))
    assert "invalide" in ch.handle(Incoming("telegram", "43", f"/lier {code}"))
    assert ch.handle(Incoming("telegram", "42", "/delier")) == "Liaison supprimée."


def test_essais_de_liaison_limites(links):
    ch = Channels(links, FakeApi())
    replies = [ch.handle(Incoming("telegram", "42", "/lier AAAAAAAA")) for _ in range(6)]
    assert "invalide" in replies[0] and "Trop d'essais" in replies[5]


def test_question_au_nom_de_l_utilisateur_lie_jeton_revoque(links):
    link(links)
    api = FakeApi()
    reply = Channels(links, api).handle(Incoming("telegram", "42", "Voyant orange ?", photo=b"jpg"))
    assert api.calls[0][0] == "Voyant orange ?" and api.calls[0][1].data == b"jpg"
    assert api.token and api.logged_out                                   # jeton de cette seule demande
    assert "Disque défaillant" in reply and "manuel_baie_sn-400 p. 2" in reply


def test_brouillon_jamais_approuve_depuis_la_messagerie(links):
    link(links)
    reply = Channels(links, FakeApi(DRAFT)).handle(Incoming("telegram", "42", "prépare un ticket"))
    assert "n'est PAS créé" in reply and "interface" in reply


def test_modele_indisponible_et_quota(links):
    link(links)
    assert "indisponible" in Channels(links, FakeApi(error=ApiError(503, "x"))).handle(Incoming("telegram", "42", "q"))
    assert "Réessayez" in Channels(links, FakeApi(error=ApiError(429, "Réessayez dans 30 s."))).handle(
        Incoming("telegram", "42", "q"))


def test_message_vocal_refuse_si_non_active(links, monkeypatch):
    link(links)
    monkeypatch.setattr(get_settings(), "voice_model", "")
    api = FakeApi()
    assert "pas activés" in Channels(links, api).handle(Incoming("telegram", "42", audio=b"ogg"))
    assert api.calls == []


def test_message_vocal_transcrit(links, monkeypatch):
    import channels.core as core
    link(links)
    monkeypatch.setattr(core, "transcribe", lambda audio: "que signifie l'alarme E03")
    api = FakeApi()
    reply = Channels(links, api).handle(Incoming("telegram", "42", audio=b"ogg"))
    assert api.calls[0][0] == "que signifie l'alarme E03" and "Message vocal" in reply


def test_texte_tronque_a_la_limite():
    long = ANSWER | {"answer": ANSWER["answer"] | {"answer": "x" * 5000}}
    assert len(agent_text(long, 1900)) == 1900


# --- Passerelle : authentification des appels

class FakeHttp:
    def __init__(self):
        self.sent = []

    def post(self, url, json=None, **kw):
        self.sent.append(("post", url, json))

    def patch(self, url, json=None, **kw):
        self.sent.append(("patch", url, json))


@pytest.fixture
def gateway(links, monkeypatch):
    s = get_settings()
    for name, value in [("telegram_bot_token", SecretStr("123:abc")), ("telegram_webhook_secret", SecretStr("s" * 32)),
                        ("whatsapp_access_token", SecretStr("wa")), ("whatsapp_app_secret", SecretStr("app-secret")),
                        ("whatsapp_verify_token", SecretStr("verif")), ("whatsapp_phone_number_id", "555")]:
        monkeypatch.setattr(s, name, value)
    http = FakeHttp()
    api = FakeApi()
    monkeypatch.setattr(gw, "get_http", lambda: http)
    monkeypatch.setattr(gw, "get_channels", lambda: Channels(links, api))
    monkeypatch.setattr(gw, "SEEN", gw._Seen())
    return TestClient(gw.app), http, api


def test_canal_desactive_par_defaut(monkeypatch):
    monkeypatch.setattr(get_settings(), "telegram_bot_token", SecretStr(""))
    assert TestClient(gw.app).post("/telegram", json={}).status_code == 404


def test_telegram_secret_obligatoire_puis_reponse(gateway, links):
    client, http, api = gateway
    update = {"update_id": 7, "message": {"chat": {"id": 42, "type": "private"}, "from": {"id": 42}, "text": "E03 ?"}}
    assert client.post("/telegram", json=update).status_code == 403
    assert client.post("/telegram", json=update, headers={"X-Telegram-Bot-Api-Secret-Token": "faux"}).status_code == 403
    ok = {"X-Telegram-Bot-Api-Secret-Token": "s" * 32}
    assert client.post("/telegram", json=update, headers=ok).status_code == 200
    assert http.sent[-1][2]["chat_id"] == 42 and http.sent[-1][2]["text"] == HELP    # compte non lié
    link(links)
    client.post("/telegram", json=update | {"update_id": 8}, headers=ok)
    assert "Disque défaillant" in http.sent[-1][2]["text"]
    client.post("/telegram", json=update | {"update_id": 8}, headers=ok)              # renvoi : ignoré
    assert len(api.calls) == 1


def test_telegram_groupes_ignores(gateway):
    client, http, _ = gateway
    update = {"update_id": 9, "message": {"chat": {"id": -1, "type": "group"}, "from": {"id": 42}, "text": "E03 ?"}}
    client.post("/telegram", json=update, headers={"X-Telegram-Bot-Api-Secret-Token": "s" * 32})
    assert http.sent == []


def test_whatsapp_verification_et_signature(gateway, links):
    client, http, _ = gateway
    q = {"hub.mode": "subscribe", "hub.verify_token": "verif", "hub.challenge": "1234"}
    assert client.get("/whatsapp", params=q).text == "1234"
    assert client.get("/whatsapp", params=q | {"hub.verify_token": "faux"}).status_code == 403

    link(links, canal="whatsapp", compte="33600000000")
    body = json.dumps({"entry": [{"changes": [{"value": {"messages": [
        {"from": "33600000000", "id": "wamid.1", "type": "text", "text": {"body": "E03 ?"}}]}}]}]}).encode()
    assert client.post("/whatsapp", content=body, headers={"X-Hub-Signature-256": "sha256=00"}).status_code == 403
    sig = "sha256=" + hmac.new(b"app-secret", body, hashlib.sha256).hexdigest()
    assert client.post("/whatsapp", content=body, headers={"X-Hub-Signature-256": sig}).status_code == 200
    method, url, payload = http.sent[-1]
    assert url.endswith("/555/messages") and payload["to"] == "33600000000" and "Disque" in payload["text"]["body"]


def test_discord_signature_ed25519(gateway, monkeypatch, links):
    client, http, _ = gateway
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    monkeypatch.setattr(get_settings(), "discord_public_key", public)
    monkeypatch.setattr(get_settings(), "discord_application_id", "app1")

    def signed(payload: dict) -> dict:
        body = json.dumps(payload).encode()
        return {"content": body, "headers": {"X-Signature-Ed25519": key.sign(b"1700000000" + body).hex(),
                                             "X-Signature-Timestamp": "1700000000"}}

    assert client.post("/discord", content=b"{}", headers={"X-Signature-Ed25519": "00" * 64,
                                                           "X-Signature-Timestamp": "1"}).status_code == 401
    assert client.post("/discord", **signed({"type": 1})).json() == {"type": 1}           # PING -> PONG
    link(links, canal="discord", compte="777")
    command = {"type": 2, "id": "i1", "token": "tok", "member": {"user": {"id": "777"}},
               "data": {"name": "maintidoc", "options": [{"name": "question", "value": "E03 ?"}]}}
    r = client.post("/discord", **signed(command))
    assert r.json()["type"] == 5 and r.json()["data"]["flags"] == 64                     # différé, éphémère
    method, url, payload = http.sent[-1]
    assert method == "patch" and url.endswith("/webhooks/app1/tok/messages/@original") and "Disque" in payload["content"]


# --- API : code de liaison et demandes en attente

def test_api_code_de_liaison(monkeypatch, links):
    import api.main as api_main
    monkeypatch.setattr(api_main, "get_links", lambda: links)
    client = TestClient(api_main.app)
    r = client.post("/auth/token", data={"username": "tech_s01", "password": "tech_s01-demo"})
    h = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert client.post("/channels/link-code").status_code == 401
    code = client.post("/channels/link-code", headers=h).json()["code"]
    assert links.consume(code, "discord", "777") == "tech_s01"
    assert [x["canal"] for x in client.get("/channels/links", headers=h).json()] == ["discord"]
