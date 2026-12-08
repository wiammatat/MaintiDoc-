"""Déclaration des messageries, une fois l'adresse publique de la passerelle connue.

    python -m channels.setup telegram https://<adresse publique>/telegram   # webhook + secret
    python -m channels.setup discord                                         # commande /maintidoc

WhatsApp se déclare dans la console Meta (adresse https://<adresse publique>/whatsapp, jeton WHATSAPP_VERIFY_TOKEN).
Aucun jeton n'est affiché.
"""

import sys

import httpx

from channels import discord, telegram


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    with httpx.Client(timeout=30) as http:
        if argv[0] == "telegram" and len(argv) == 2:
            if not argv[1].startswith("https://"):
                print("L'adresse doit être en HTTPS.")
                return 1
            r = telegram.set_webhook(http, argv[1])
            print("Webhook Telegram :", "déclaré" if r.get("ok") else r.get("description"))
            return 0 if r.get("ok") else 1
        if argv[0] == "discord":
            r = discord.register_command(http)
            print("Commande Discord :", "enregistrée" if r.get("id") else r.get("message"))
            return 0 if r.get("id") else 1
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
