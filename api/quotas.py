"""Quotas par utilisateur (étape 5.1 de la feuille de route : limiter les abus).

Fenêtre glissante d'une minute, en mémoire. Trois compteurs indépendants :
- « modele »    : /ask et /agent, qui occupent le GPU (jusqu'à 6 appels au modèle par demande) ;
- « recherche » : /search, plus léger mais coûteux sur processeur (reranker) ;
- « connexion » : tentatives de connexion par identifiant, contre l'essai de mots de passe en rafale.

Au-delà du quota : 429 Too Many Requests avec l'en-tête Retry-After (secondes à attendre).
Un quota à 0 le désactive. L'approbation d'un ticket n'est pas limitée : elle ne fait qu'un appel MCP, et
bloquer une décision humaine déjà demandée serait pire que l'abus qu'on cherche à éviter.

Limite du prototype : compteurs en mémoire, propres à un processus. Avec plusieurs processus ou plusieurs
machines, il faudrait un stockage partagé (Redis, par exemple).
"""

import math
import threading
import time
from collections import deque

from fastapi import HTTPException, status

WINDOW_SECONDS = 60.0


class RateLimiter:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, message: str) -> None:
        """Compte une requête pour `key` ; lève 429 si `limit` requêtes ont déjà eu lieu dans la dernière minute."""
        if limit <= 0:
            return
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= limit:
                retry = max(1, math.ceil(WINDOW_SECONDS - (now - hits[0])))
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                    f"{message} Réessayez dans {retry} s.", headers={"Retry-After": str(retry)})
            hits.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


LIMITER = RateLimiter()
