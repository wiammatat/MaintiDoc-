"""Réglages communs aux tests."""

import pytest


@pytest.fixture(autouse=True)
def quotas_remis_a_zero():
    """Chaque test part de compteurs vides : les quotas de l'API (api/quotas.py) sont en mémoire et partagés."""
    from api.quotas import LIMITER
    LIMITER.reset()
    yield
    LIMITER.reset()
