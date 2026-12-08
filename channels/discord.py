"""Discord (interactions HTTP) : commande /maintidoc, signature Ed25519 vérifiée, réponse différée.

Configuration : application Discord (portail développeur), DISCORD_PUBLIC_KEY et DISCORD_APPLICATION_ID ; adresse
« Interactions Endpoint URL » : https://<adresse publique>/discord. Enregistrer la commande une fois :
python -m channels.setup discord (demande DISCORD_BOT_TOKEN).

Discord exige une réponse en 3 s : la passerelle répond « en cours » (type 5, visible du seul demandeur), puis
remplace ce message quand l'agent a fini. Les réponses sont éphémères : seul le demandeur les voit, même dans un
salon partagé.
"""

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from channels.core import Incoming
from common.config import get_settings

API = "https://discord.com/api/v10"
LIMIT = 1900                    # 2 000 caractères au plus par message Discord
EPHEMERAL = 1 << 6
PING, COMMAND = 1, 2
PONG, DEFERRED = 1, 5
MAX_DOWNLOAD = 10 * 1024 * 1024
COMMAND_SPEC = {
    "name": "maintidoc", "type": 1, "description": "Poser une question à MaintiDoc (maintenance SAN)",
    "options": [
        {"type": 3, "name": "question", "description": "Votre question, ou « lier CODE »", "required": True},
        {"type": 11, "name": "photo", "description": "Photo de l'équipement (facultative)", "required": False},
    ],
}


def enabled() -> bool:
    s = get_settings()
    return bool(s.discord_public_key and s.discord_application_id)


def verify(body: bytes, signature: str | None, timestamp: str | None) -> bool:
    key = get_settings().discord_public_key
    if not key or not signature or not timestamp:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(bytes.fromhex(signature),
                                                                      timestamp.encode() + body)
        return True
    except (InvalidSignature, ValueError):
        return False


def parse(interaction: dict, http: httpx.Client) -> Incoming | None:
    if interaction.get("type") != COMMAND or (interaction.get("data") or {}).get("name") != "maintidoc":
        return None
    user = (interaction.get("member") or {}).get("user") or interaction.get("user") or {}
    options = {o["name"]: o.get("value") for o in interaction["data"].get("options", [])}
    incoming = Incoming(canal="discord", compte=str(user.get("id", "")), text=str(options.get("question") or ""))
    if options.get("photo"):
        att = interaction["data"].get("resolved", {}).get("attachments", {}).get(options["photo"], {})
        if att.get("content_type", "").startswith("image/") and att.get("size", 0) <= MAX_DOWNLOAD:
            incoming.photo = http.get(att["url"]).content
    return incoming


def deferred() -> dict:
    return {"type": DEFERRED, "data": {"flags": EPHEMERAL}}


def send_followup(http: httpx.Client, interaction_token: str, text: str) -> None:
    app_id = get_settings().discord_application_id
    http.patch(f"{API}/webhooks/{app_id}/{interaction_token}/messages/@original", json={"content": text[:LIMIT]})


def register_command(http: httpx.Client) -> dict:
    s = get_settings()
    return http.post(f"{API}/applications/{s.discord_application_id}/commands", json=COMMAND_SPEC,
                     headers={"Authorization": f"Bot {s.discord_bot_token.get_secret_value()}"}).json()
