"""WhatsApp (API Cloud de Meta) : webhook signé, réponse par l'API Graph.

Configuration (application Meta « WhatsApp », numéro de test) : WHATSAPP_ACCESS_TOKEN, WHATSAPP_APP_SECRET,
WHATSAPP_VERIFY_TOKEN (valeur choisie, recopiée dans la console Meta) et WHATSAPP_PHONE_NUMBER_ID. Adresse du webhook
à déclarer dans la console : https://<adresse publique>/whatsapp, champ « messages ».

- vérification initiale : Meta appelle GET avec hub.verify_token, comparé à WHATSAPP_VERIFY_TOKEN ;
- chaque notification : en-tête X-Hub-Signature-256 = HMAC-SHA256 du corps brut avec WHATSAPP_APP_SECRET ; sans
  signature valable, refus (403) avant toute lecture du contenu.
"""

import hashlib
import hmac

import httpx

from channels.core import Incoming
from common.config import get_settings

LIMIT = 4000                    # 4 096 caractères au plus par message texte
MAX_DOWNLOAD = 10 * 1024 * 1024


def enabled() -> bool:
    s = get_settings()
    return all((s.whatsapp_access_token.get_secret_value(), s.whatsapp_app_secret.get_secret_value(),
                s.whatsapp_verify_token.get_secret_value(), s.whatsapp_phone_number_id))


def verify_subscription(mode: str | None, token: str | None) -> bool:
    expected = get_settings().whatsapp_verify_token.get_secret_value()
    return mode == "subscribe" and bool(expected) and hmac.compare_digest(token or "", expected)


def verify_signature(body: bytes, header: str | None) -> bool:
    secret = get_settings().whatsapp_app_secret.get_secret_value()
    if not secret or not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(header.removeprefix("sha256="), expected)


def _auth() -> dict:
    return {"Authorization": f"Bearer {get_settings().whatsapp_access_token.get_secret_value()}"}


def parse(payload: dict, http: httpx.Client) -> list[tuple[Incoming, str, str]]:
    """-> [(message, numéro de l'expéditeur, identifiant du message)] ; les accusés de lecture sont ignorés."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for m in (change.get("value") or {}).get("messages", []):
                sender = m.get("from", "")
                incoming = Incoming(canal="whatsapp", compte=sender)
                kind = m.get("type")
                if kind == "text":
                    incoming.text = m["text"].get("body", "")
                elif kind == "image":
                    incoming.text = m["image"].get("caption", "")
                    incoming.photo = _media(http, m["image"]["id"])
                elif kind == "audio":
                    incoming.audio = _media(http, m["audio"]["id"])
                else:
                    continue                          # vidéo, document, position... : non traités
                out.append((incoming, sender, m.get("id", "")))
    return out


def _media(http: httpx.Client, media_id: str) -> bytes:
    info = http.get(f"{get_settings().whatsapp_graph_url}/{media_id}", headers=_auth()).json()
    if int(info.get("file_size") or 0) > MAX_DOWNLOAD:
        raise ValueError("média WhatsApp trop volumineux")
    return http.get(info["url"], headers=_auth()).content


def send(http: httpx.Client, to: str, text: str) -> None:
    s = get_settings()
    http.post(f"{s.whatsapp_graph_url}/{s.whatsapp_phone_number_id}/messages", headers=_auth(),
              json={"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text[:LIMIT]}})
