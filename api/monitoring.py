"""Suivi de l'API (étape 5.4, point 5) : erreurs, latences et refus d'accès, en mémoire.

Ce qui est compté, par route : nombre de requêtes, erreurs serveur (5xx), refus (401, 403, 404, 429), latence
médiane et p95 sur les dernières requêtes. Rien d'autre : ni utilisateur, ni texte, ni identifiant de demande.
La route est le modèle déclaré (« /agent/{thread_id}/approval »), pas l'adresse appelée : les identifiants de
demande n'y apparaissent pas et le nombre de lignes reste borné.

Limites (docs/limites.md) : compteurs propres à un processus et remis à zéro au redémarrage, comme les quotas.
En production : export Prometheus et tableau de bord, alertes sur le taux d'erreurs et la latence p95.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field

REFUS = {401: "non_authentifie", 403: "interdit", 404: "introuvable_ou_interdit", 429: "quota_depasse"}
WINDOW = 500   # latences gardées par route pour la médiane et le p95


def percentile(values: list[float], q: float) -> float | None:
    """Percentile par rang le plus proche (pas d'interpolation) ; None si aucune valeur."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))   # plafond de n * q / 100
    return ordered[int(rank) - 1]


@dataclass
class RouteStats:
    requetes: int = 0
    erreurs_serveur: int = 0
    refus: dict[str, int] = field(default_factory=lambda: {name: 0 for name in REFUS.values()})
    latences: deque = field(default_factory=lambda: deque(maxlen=WINDOW))


class Metrics:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._routes: dict[str, RouteStats] = {}
            self._start = self._clock()

    def record(self, route: str, status_code: int, duration_s: float) -> None:
        with self._lock:
            stats = self._routes.setdefault(route, RouteStats())
            stats.requetes += 1
            stats.latences.append(duration_s)
            if status_code >= 500:
                stats.erreurs_serveur += 1
            elif status_code in REFUS:
                stats.refus[REFUS[status_code]] += 1

    def snapshot(self) -> dict:
        with self._lock:
            routes = {}
            for route, st in sorted(self._routes.items()):
                lat = list(st.latences)
                routes[route] = {
                    "requetes": st.requetes,
                    "erreurs_serveur": st.erreurs_serveur,
                    "taux_erreurs": round(st.erreurs_serveur / st.requetes, 4),
                    "refus": dict(st.refus),
                    "latence_mediane_s": _round(percentile(lat, 50)),
                    "latence_p95_s": _round(percentile(lat, 95)),
                }
            return {
                "depuis_s": round(self._clock() - self._start, 1),
                "requetes": sum(r["requetes"] for r in routes.values()),
                "erreurs_serveur": sum(r["erreurs_serveur"] for r in routes.values()),
                "refus": {name: sum(r["refus"][name] for r in routes.values()) for name in REFUS.values()},
                "routes": routes,
            }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


METRICS = Metrics()
