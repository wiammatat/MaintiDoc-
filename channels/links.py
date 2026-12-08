"""Liaison d'un compte de messagerie (Telegram, WhatsApp, Discord) à un utilisateur MaintiDoc.

Un identifiant de messagerie ne donne aucun droit par lui-même : l'utilisateur, connecté à l'interface, demande
un code (POST /channels/link-code), puis l'envoie à MaintiDoc depuis la messagerie (« /lier CODE »).

- code aléatoire de 8 caractères, valable CHANNELS_LINK_MINUTES (10 min), utilisable une seule fois ;
- seule son empreinte SHA-256 est stockée ;
- un nouveau code annule le précédent du même utilisateur ;
- un compte de messagerie est lié à un seul utilisateur ; « /delier » supprime la liaison.

Base : data/channels/liens.db (non versionnée), partagée par l'API (création des codes) et la passerelle.
"""

import hashlib
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from common.config import get_settings

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # sans 0/O ni 1/I : se recopie sans erreur
CODE_LENGTH = 8
SCHEMA = """
CREATE TABLE IF NOT EXISTS codes (empreinte TEXT PRIMARY KEY, user_id TEXT NOT NULL, expire_le REAL NOT NULL);
CREATE TABLE IF NOT EXISTS liens (canal TEXT NOT NULL, compte TEXT NOT NULL, user_id TEXT NOT NULL,
                                  lie_le REAL NOT NULL, PRIMARY KEY (canal, compte));
"""


def _digest(code: str) -> str:
    return hashlib.sha256(code.strip().upper().encode()).hexdigest()


class LinkStore:
    def __init__(self, path: Path | None = None, clock=time.time):
        """path : fichier SQLite ; None : en mémoire (tests)."""
        self._clock = clock
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(":memory:" if path is None else str(path), check_same_thread=False)
        with self._lock, self._db:
            self._db.executescript(SCHEMA)

    def create_code(self, user_id: str) -> tuple[str, int]:
        """Renvoie (code, validité en secondes). Le code n'est montré qu'une fois et jamais stocké en clair."""
        ttl = get_settings().channels_link_minutes * 60
        code = "".join(secrets.choice(ALPHABET) for _ in range(CODE_LENGTH))
        with self._lock, self._db:
            self._db.execute("DELETE FROM codes WHERE user_id = ? OR expire_le < ?", (user_id, self._clock()))
            self._db.execute("INSERT INTO codes VALUES (?, ?, ?)", (_digest(code), user_id, self._clock() + ttl))
        return code, ttl

    def consume(self, code: str, canal: str, compte: str) -> str | None:
        """Lie le compte si le code est valable ; renvoie l'utilisateur, sinon None. Le code est détruit."""
        with self._lock, self._db:
            row = self._db.execute("SELECT user_id, expire_le FROM codes WHERE empreinte = ?",
                                   (_digest(code),)).fetchone()
            if row is None:
                return None
            self._db.execute("DELETE FROM codes WHERE empreinte = ?", (_digest(code),))
            user_id, expires = row
            if expires < self._clock():
                return None
            self._db.execute("INSERT OR REPLACE INTO liens VALUES (?, ?, ?, ?)", (canal, compte, user_id, self._clock()))
            return user_id

    def user_for(self, canal: str, compte: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT user_id FROM liens WHERE canal = ? AND compte = ?", (canal, compte)).fetchone()
        return row[0] if row else None

    def unlink(self, canal: str, compte: str) -> bool:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM liens WHERE canal = ? AND compte = ?", (canal, compte)).rowcount > 0

    def links_of(self, user_id: str) -> list[tuple[str, float]]:
        """Messageries liées à un utilisateur : [(canal, date)], sans l'identifiant du compte."""
        with self._lock:
            return list(self._db.execute("SELECT canal, lie_le FROM liens WHERE user_id = ? ORDER BY lie_le", (user_id,)))


def default_links() -> LinkStore:
    return LinkStore(get_settings().data_dir / "channels" / "liens.db")
