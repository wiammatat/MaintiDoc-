"""Mémoire des demandes de l'agent : état LangGraph (checkpointer) et demandes en attente d'approbation.

Avant : InMemorySaver, donc une demande en attente d'approbation était perdue au redémarrage de l'API.
Maintenant : SqliteSaver (paquet officiel langgraph-checkpoint-sqlite) dans data/agent/demandes.db.

Minimisation (l'état contient la question et la photo de l'utilisateur) :
- une demande terminée (réponse sans ticket, ticket créé ou refusé) est effacée aussitôt ;
- une demande en attente est gardée au plus AGENT_PENDING_HOURS heures, puis effacée (purge à chaque nouvelle
  demande et au démarrage de l'API) ;
- le jeton de connexion n'est jamais écrit : il passe par la configuration d'exécution, pas par l'état
  (vérifié par tests/test_store.py).

AGENT_STORE=memory garde l'ancien comportement (tests, démonstration sans disque).
"""

import sqlite3
import threading
import time
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from common.config import get_settings

SCHEMA = """CREATE TABLE IF NOT EXISTS demandes_en_attente (
    thread_id TEXT PRIMARY KEY,
    user_id   TEXT NOT NULL,
    cree_le   REAL NOT NULL
)"""


class AgentStore:
    def __init__(self, path: Path | None):
        """path : fichier SQLite ; None : en mémoire (perdu au redémarrage)."""
        self.path = path
        self._lock = threading.Lock()
        if path is None:
            self.checkpointer: BaseCheckpointSaver = InMemorySaver()
            self._db = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            from langgraph.checkpoint.sqlite import SqliteSaver
            path.parent.mkdir(parents=True, exist_ok=True)
            saver = SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))
            saver.setup()
            self.checkpointer = saver
            self._db = sqlite3.connect(str(path), check_same_thread=False)
        with self._lock, self._db:
            self._db.execute(SCHEMA)

    def mark_pending(self, thread_id: str, user_id: str, now: float | None = None) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO demandes_en_attente VALUES (?, ?, ?)",
                             (thread_id, user_id, now if now is not None else time.time()))

    def forget(self, thread_id: str) -> None:
        """Efface l'état complet d'une demande (question, photo, brouillon)."""
        self.checkpointer.delete_thread(thread_id)
        with self._lock, self._db:
            self._db.execute("DELETE FROM demandes_en_attente WHERE thread_id = ?", (thread_id,))

    def purge_expired(self, max_age_hours: float | None = None, now: float | None = None) -> int:
        """Efface les demandes restées en attente trop longtemps ; renvoie leur nombre."""
        hours = get_settings().agent_pending_hours if max_age_hours is None else max_age_hours
        limit = (now if now is not None else time.time()) - hours * 3600
        with self._lock:
            old = [r[0] for r in self._db.execute(
                "SELECT thread_id FROM demandes_en_attente WHERE cree_le < ?", (limit,))]
        for thread_id in old:
            self.forget(thread_id)
        return len(old)

    def pending_for(self, user_id: str) -> list[str]:
        """Demandes en attente d'approbation de cet utilisateur, la plus récente d'abord."""
        with self._lock:
            return [r[0] for r in self._db.execute(
                "SELECT thread_id FROM demandes_en_attente WHERE user_id = ? ORDER BY cree_le DESC", (user_id,))]

    def pending_count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM demandes_en_attente").fetchone()[0]


def default_store() -> AgentStore:
    s = get_settings()
    return AgentStore(None if s.agent_store == "memory" else s.data_dir / "agent" / "demandes.db")
