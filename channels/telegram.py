"""Telegram (API Bot) : webhook vérifié par un secret partagé, réponse par sendMessage.

Configuration : TELEGRAM_BOT_TOKEN (de @BotFather) et TELEGRAM_WEBHOOK_SECRET (valeur aléatoire), puis
python -m channels.setup telegram https://<adresse publique>/telegram : Telegram envoie ce secret dans l'en-tête
X-Telegram-Bot-Api-Secret-Token de chaque appel ; un appel sans ce secret est refusé (403).
"""

import hmac

import httpx

from channels.core import Incoming
from common.config import get_settings

API = "https://api.telegram.org"
LIMIT = 4000                    # 4 096 caractères au plus par message Telegram
MAX_DOWNLOAD = 10 * 1024 * 1024


def _token() -> str:
    return get_settings().telegram_bot_token.get_secret_value()


def enabled() -> bool:
    s = get_settings()
    return bool(_token() and s.telegram_webhook_secret.get_secret_value())


def verify(secret_header: str | None) -> bool:
    expected = get_settings().telegram_webhook_secret.get_secret_value()
    return bool(expected) and hmac.compare_digest(secret_header or "", expected)


def parse(update: dict, http: httpx.Client) -> tuple[Incoming, int] | None:
    """-> (message, chat_id), ou None si la mise à jour n'est pas un message privé exploitable."""
    msg = update.get("message") or {}
    chat = msg.get("chat") or {}
    if not msg or chat.get("type") != "private":         # groupes refusés : réponses visibles par d'autres
        return None
    incoming = Incoming(canal="telegram", compte=str(msg["from"]["id"]), text=msg.get("text") or msg.get("caption") or "")
    if msg.get("photo"):
        incoming.photo = _download(http, msg["photo"][-1]["file_id"])     # la plus grande taille
    elif (msg.get("voice") or msg.get("audio")):
        incoming.audio = _download(http, (msg.get("voice") or msg["audio"])["file_id"])
    return incoming, chat["id"]


def _download(http: httpx.Client, file_id: str) -> bytes:
    info = http.get(f"{API}/bot{_token()}/getFile", params={"file_id": file_id}).json()
    if not info.get("ok") or info["result"].get("file_size", 0) > MAX_DOWNLOAD:
        raise ValueError("fichier Telegram indisponible ou trop volumineux")
    return http.get(f"{API}/file/bot{_token()}/{info['result']['file_path']}").content


def send(http: httpx.Client, chat_id: int, text: str) -> None:
    http.post(f"{API}/bot{_token()}/sendMessage", json={"chat_id": chat_id, "text": text[:LIMIT]})


def set_webhook(http: httpx.Client, url: str) -> dict:
    s = get_settings()
    return http.post(f"{API}/bot{_token()}/setWebhook",
                     json={"url": url, "secret_token": s.telegram_webhook_secret.get_secret_value(),
                           "allowed_updates": ["message"], "drop_pending_updates": True}).json()
