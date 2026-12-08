"""Authentification de l'API : jetons JWT signés, utilisateur courant et révocation à la déconnexion.

Le jeton ne porte que l'identifiant : les groupes sont relus côté serveur à chaque requête,
pour qu'un changement de droits s'applique immédiatement et qu'un jeton ne puisse pas les modifier.
La création et la vérification des jetons sont partagées avec le serveur MCP (common/tokens.py).

Révocation : à la déconnexion (POST /auth/logout), l'identifiant du jeton (« jti ») est refusé jusqu'à son
expiration. Le serveur MCP n'en a pas besoin : il n'est joint que par l'API, qui vérifie le jeton avant de le
lui transmettre. Limite : liste en mémoire, propre au processus ; après un redémarrage de l'API, un jeton révoqué
redevient valable jusqu'à son expiration (60 min au plus).
"""

import threading
import time

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer

from common.access import User
from common.tokens import InvalidToken, create_token, token_claims, user_from_claims

__all__ = ["REVOKED", "create_token", "current_user", "oauth2_scheme", "revoke"]

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")

UNAUTHORIZED = HTTPException(status.HTTP_401_UNAUTHORIZED, "Authentification requise ou jeton invalide",
                             headers={"WWW-Authenticate": "Bearer"})


class RevokedTokens:
    """Identifiants de jetons révoqués, chacun gardé jusqu'à l'expiration de son jeton."""

    def __init__(self, clock=time.time):
        self._clock = clock
        self._lock = threading.Lock()
        self._until: dict[str, float] = {}

    def add(self, jti: str, expires: float) -> None:
        with self._lock:
            self._until[jti] = expires
            now = self._clock()
            for old in [j for j, exp in self._until.items() if exp <= now]:   # inutile de garder un jeton expiré
                del self._until[old]

    def __contains__(self, jti: object) -> bool:
        with self._lock:
            return jti in self._until

    def __len__(self) -> int:
        with self._lock:
            return len(self._until)

    def reset(self) -> None:
        with self._lock:
            self._until.clear()


REVOKED = RevokedTokens()


def _claims(token: str) -> dict:
    try:
        claims = token_claims(token)
    except InvalidToken:
        raise UNAUTHORIZED from None
    if claims.get("jti") in REVOKED:
        raise UNAUTHORIZED
    return claims


def current_user(request: Request, token: str = Depends(oauth2_scheme)) -> User:
    claims = _claims(token)
    request.state.token_claims = claims       # pour la déconnexion : jti et expiration du jeton présenté
    try:
        return user_from_claims(claims)
    except InvalidToken:
        raise UNAUTHORIZED from None


def revoke(claims: dict) -> None:
    """Refuse ce jeton jusqu'à son expiration. Un jeton sans « jti » (ancien format) ne peut pas être révoqué."""
    if claims.get("jti"):
        REVOKED.add(claims["jti"], float(claims["exp"]))
