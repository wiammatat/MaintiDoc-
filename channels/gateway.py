"""Passerelle des messageries : seul service à exposer sur Internet (par un tunnel HTTPS), jamais l'API elle-même.

    uvicorn channels.gateway:app --host 127.0.0.1 --port 8010

Routes : POST /telegram, GET|POST /whatsapp, POST /discord. Chaque canal reste désactivé (404) tant que ses
réglages ne sont pas remplis dans .env. Chaque appel est authentifié selon la messagerie (secret Telegram, signature
HMAC de Meta, signature Ed25519 de Discord) avant toute lecture du contenu.

La passerelle répond tout de suite (les messageries renvoient un message resté sans réponse rapide) et traite la
demande en arrière-plan ; un même message reçu deux fois (renvoi par la messagerie) n'est traité qu'une fois.
L'agent est appelé par l'API locale (channels.core) : droits, quotas, garde-fous et journal identiques à l'interface.

Données : les messages passent par les serveurs de Telegram, Meta ou Discord. À réserver aux données fictives du
prototype ; une vraie documentation de maintenance exigerait l'accord de l'entreprise (voir docs/choix_techniques.md).
"""

import json
import logging
import threading
from collections import OrderedDict
from functools import lru_cache

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, PlainTextResponse

from channels import discord, telegram, whatsapp
from channels.core import Channels, Incoming
from channels.links import default_links

log = logging.getLogger("maintidoc.channels")
app = FastAPI(title="MaintiDoc · messageries", docs_url=None, redoc_url=None, openapi_url=None)
FORBIDDEN = HTTPException(status.HTTP_403_FORBIDDEN, "Signature invalide")
DISABLED = HTTPException(status.HTTP_404_NOT_FOUND, "Introuvable")


@lru_cache
def get_channels() -> Channels:
    return Channels(default_links())


@lru_cache
def get_http() -> httpx.Client:
    return httpx.Client(timeout=30, follow_redirects=True)


class _Seen:
    """Identifiants des derniers messages traités : une notification renvoyée n'est pas traitée deux fois."""

    def __init__(self, size: int = 2000):
        self._ids: OrderedDict[str, None] = OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    def first_time(self, key: str) -> bool:
        with self._lock:
            if key in self._ids:
                return False
            self._ids[key] = None
            if len(self._ids) > self._size:
                self._ids.popitem(last=False)
            return True


SEEN = _Seen()


def _reply(canal: str, send, incoming: Incoming, limit: int) -> None:
    """Traitement en arrière-plan : réponse de l'agent, ou message d'erreur générique (sans détail interne)."""
    try:
        text = get_channels().handle(incoming, limit)
    except Exception as e:                       # noqa: BLE001 - l'utilisateur doit toujours recevoir une réponse
        log.error("canal=%s erreur de traitement : %s", canal, type(e).__name__)
        text = "MaintiDoc n'a pas pu traiter la demande."
    try:
        send(text)
    except httpx.HTTPError as e:
        log.error("canal=%s envoi impossible : %s", canal, type(e).__name__)


# --------------------------------------------------------------------------- Telegram

@app.post("/telegram")
async def telegram_webhook(request: Request, background: BackgroundTasks):
    if not telegram.enabled():
        raise DISABLED
    if not telegram.verify(request.headers.get("X-Telegram-Bot-Api-Secret-Token")):
        raise FORBIDDEN
    update = await request.json()
    if not SEEN.first_time(f"telegram:{update.get('update_id')}"):
        return {"ok": True}

    def work():
        http = get_http()
        try:
            parsed = telegram.parse(update, http)
        except (ValueError, KeyError, httpx.HTTPError):
            return
        if parsed:
            incoming, chat_id = parsed
            _reply("telegram", lambda t: telegram.send(http, chat_id, t), incoming, telegram.LIMIT)
    background.add_task(work)
    return {"ok": True}


# --------------------------------------------------------------------------- WhatsApp

@app.get("/whatsapp")
def whatsapp_subscribe(request: Request):
    if not whatsapp.enabled():
        raise DISABLED
    q = request.query_params
    if not whatsapp.verify_subscription(q.get("hub.mode"), q.get("hub.verify_token")):
        raise FORBIDDEN
    return PlainTextResponse(q.get("hub.challenge", ""))


@app.post("/whatsapp")
async def whatsapp_webhook(request: Request, background: BackgroundTasks):
    if not whatsapp.enabled():
        raise DISABLED
    body = await request.body()
    if not whatsapp.verify_signature(body, request.headers.get("X-Hub-Signature-256")):
        raise FORBIDDEN
    payload = json.loads(body)

    def work():
        http = get_http()
        try:
            messages = whatsapp.parse(payload, http)
        except (ValueError, KeyError, httpx.HTTPError):
            return
        for incoming, sender, message_id in messages:
            if SEEN.first_time(f"whatsapp:{message_id}"):
                _reply("whatsapp", lambda t, to=sender: whatsapp.send(http, to, t), incoming, whatsapp.LIMIT)
    background.add_task(work)
    return {"ok": True}


# --------------------------------------------------------------------------- Discord

@app.post("/discord")
async def discord_interaction(request: Request, background: BackgroundTasks):
    if not discord.enabled():
        raise DISABLED
    body = await request.body()
    if not discord.verify(body, request.headers.get("X-Signature-Ed25519"),
                          request.headers.get("X-Signature-Timestamp")):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Signature invalide")   # code attendu par Discord
    interaction = json.loads(body)
    if interaction.get("type") == discord.PING:
        return JSONResponse({"type": discord.PONG})
    if not SEEN.first_time(f"discord:{interaction.get('id')}"):
        return JSONResponse(discord.deferred())
    token = interaction.get("token", "")

    def work():
        http = get_http()
        try:
            incoming = discord.parse(interaction, http)
        except (ValueError, KeyError, httpx.HTTPError):
            incoming = None
        if incoming is None:
            discord.send_followup(http, token, "Commande non reconnue : /maintidoc question:<votre question>")
            return
        _reply("discord", lambda t: discord.send_followup(http, token, t), incoming, discord.LIMIT)
    background.add_task(work)
    return JSONResponse(discord.deferred())


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "telegram": telegram.enabled(), "whatsapp": whatsapp.enabled(),
            "discord": discord.enabled()}
