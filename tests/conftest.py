"""Réglages communs aux tests."""

import os

import pytest

# Les tests de l'API ne doivent pas écrire dans la vraie mémoire des demandes (data/agent/demandes.db) ;
# le stockage sur disque est testé à part, dans des fichiers temporaires (tests/test_store.py).
os.environ.setdefault("AGENT_STORE", "memory")


@pytest.fixture(autouse=True)
def quotas_remis_a_zero():
    """Chaque test part de compteurs vides : les quotas de l'API (api/quotas.py) sont en mémoire et partagés."""
    from api.quotas import LIMITER
    LIMITER.reset()
    yield
    LIMITER.reset()
