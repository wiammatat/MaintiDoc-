"""Traitement d'un message reçu par une messagerie, commun à Telegram, WhatsApp et Discord.

1. « /lier CODE » ou « /delier » : liaison du compte (channels/links.py), essais limités (5 par minute) ;
2. compte non lié : aucune donnée, seulement la marche à suivre ;
3. message vocal : transcrit localement (channels/voice.py) ;
4. appel de l'API MaintiDoc au nom de l'utilisateur lié, avec un jeton créé pour cette seule demande puis
   révoqué : mêmes droits, quotas, garde-fous et journal que l'interface ;
5. brouillon de ticket : jamais approuvé depuis la messagerie, seulement dans l'interface, où le contenu exact
   est affiché et modifiable.

Rien n'est journalisé du contenu des messages (règle de l'API).
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException

from api.quotas import RateLimiter
from channels.format import agent_text
from channels.links import LinkStore
from channels.voice import VoiceUnavailable, transcribe
from common.access import load_users
from common.config import get_settings
from common.tokens import create_token
from ui.client import ApiClient, ApiError, Photo

log = logging.getLogger("maintidoc.channels")
LINK_ATTEMPTS_PER_MINUTE = 5
LINK_RE = re.compile(r"^/?(lier|link)\s+([A-Za-z0-9]{6,12})\s*$", re.IGNORECASE)
UNLINK_RE = re.compile(r"^/?(delier|délier|unlink)\s*$", re.IGNORECASE)
HELP = ("Bonjour, ici MaintiDoc (assistant de maintenance SAN, données fictives).\n"
        "Pour utiliser ce compte : connectez-vous à l'interface MaintiDoc, cliquez « Lier une messagerie », puis "
        "envoyez ici « /lier CODE ». « /delier » retire la liaison.")


@dataclass
class Incoming:
    canal: str                 # telegram | whatsapp | discord
    compte: str                # identifiant du compte sur la messagerie
    text: str = ""
    photo: bytes | None = None
    audio: bytes | None = None


class Channels:
    def __init__(self, links: LinkStore, client_factory: Callable[[str], ApiClient] | None = None,
                 limiter: RateLimiter | None = None):
        self.links = links
        self.limiter = limiter or RateLimiter()
        s = get_settings()
        self.client_factory = client_factory or (lambda token: ApiClient(s.channels_api_url, token=token,
                                                                          timeout=s.ui_timeout))

    def handle(self, msg: Incoming, limit: int = 4000) -> str:
        text = (msg.text or "").strip()
        if m := LINK_RE.match(text):
            return self._link(msg, m.group(2))
        if UNLINK_RE.match(text):
            removed = self.links.unlink(msg.canal, msg.compte)
            return "Liaison supprimée." if removed else "Ce compte n'était lié à aucun utilisateur."

        user = load_users().get(self.links.user_for(msg.canal, msg.compte) or "")
        if user is None:                 # compte non lié, ou utilisateur supprimé depuis
            return HELP

        if msg.audio is not None:
            try:
                text = transcribe(msg.audio)
            except VoiceUnavailable as e:
                return str(e)
            if not text:
                return "Message vocal incompréhensible : réessayez ou écrivez votre question."
        if not text and msg.photo is None:
            return "Écrivez votre question (une photo peut l'accompagner)."
        if not text:
            text = "Que montre cette photo ?"

        token = create_token(user)[0]
        client = self.client_factory(token)
        try:
            photo = Photo("photo.jpg", msg.photo, "image/jpeg") if msg.photo else None
            r = client.agent(text, photo)
            prefix = f"(Message vocal : « {text} »)\n\n" if msg.audio is not None else ""
            return prefix + agent_text(r, limit - len(prefix))
        except ApiError as e:
            if e.status == 503:
                return "Le modèle est indisponible pour le moment. Réessayez plus tard."
            if e.status == 429:
                return str(e)
            log.warning("canal=%s erreur API statut=%s", msg.canal, e.status)
            return "MaintiDoc n'a pas pu traiter la demande."
        finally:
            try:
                client.logout()          # jeton de cette seule demande : révoqué aussitôt
            except ApiError:
                pass

    def _link(self, msg: Incoming, code: str) -> str:
        try:
            self.limiter.hit(f"liaison:{msg.canal}:{msg.compte}", LINK_ATTEMPTS_PER_MINUTE,
                             "Trop d'essais de liaison.")
        except HTTPException as e:
            return str(e.detail)
        user_id = self.links.consume(code, msg.canal, msg.compte)
        if user_id is None:
            return "Code invalide ou expiré : demandez-en un nouveau dans l'interface MaintiDoc."
        user = load_users().get(user_id)
        return f"Compte lié à {user.nom if user else user_id}. Posez votre question."
