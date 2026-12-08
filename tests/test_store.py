"""Mémoire des demandes de l'agent sur disque (agent/store.py) : reprise après redémarrage, jeton jamais écrit,
demandes terminées effacées, demandes en attente purgées après le délai."""

import json
import shutil
import sqlite3
import uuid

import pytest
from langgraph.types import Command

import mcp_server.server as server
from agent.graph import build_agent
from agent.mcp_client import InMemoryMCPClient
from agent.store import AgentStore
from common.access import get_user
from common.config import get_settings
from common.tokens import create_token
from generation.vlm import ScriptedVLM
from retrieval.fusion import Hit
from retrieval.search import SearchResult

DB = get_settings().data_dir / "mcp" / "maintenance.db"
pytestmark = pytest.mark.skipif(not DB.exists(), reason="base MCP absente : python scripts/generate_corpus.py --mcp-only")

PASSAGE = Hit(uid="manuel_baie_sn-400:v1:table_2_1_1", payload={
    "document_id": "manuel_baie_sn-400", "version": "v1", "page": 2, "element_id": "table_2_1_1", "type": "table",
    "famille": "baie", "titre": "Manuel d'utilisation SN-400", "section": "3. Panneau de contrôle",
    "text": "| L2 | orange | Disque défaillant |", "groupes_autorises": ["tech_stockage", "responsable"]})
FAKE = SearchResult(passages=[PASSAGE], images=[])
ANSWER = json.dumps({"status": "answered", "answer": "Disque défaillant [S1].", "citations": ["S1"],
                     "uncertainties": [], "clarification_question": None, "proposed_action": None})
CHECK = json.dumps({"checks": [{"id": 1, "verdict": "soutenu", "raison": "ok"}]})
DRAFT = json.dumps({"title": "BAIE-SN400-002 : disque défaillant", "description": "Voyant L2 orange, disque à remplacer."})
QUESTION = "Voyant orange sur BAIE-SN400-002, prépare un ticket."


@pytest.fixture
def mcp_db(tmp_path, monkeypatch):
    copy = tmp_path / "maintenance.db"
    shutil.copy(DB, copy)

    def db():
        con = sqlite3.connect(copy)
        con.row_factory = sqlite3.Row
        return con
    monkeypatch.setattr(server, "_db", db)
    return copy


def _start(store, token):
    """Comme l'API : jeton passé à l'agent, jamais dans la configuration enregistrée."""
    agent = build_agent(ScriptedVLM(ANSWER, CHECK, DRAFT), InMemoryMCPClient(), search_fn=lambda *a: FAKE,
                        checkpointer=store.checkpointer, auth_token=token)
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    out = agent.invoke({"user_id": "tech_s01", "question": QUESTION, "photo_b64": None}, config)
    return out, config


def _raw(path):
    return b"".join(p.read_bytes() for p in path.parent.glob(path.name + "*"))   # base + journal éventuel


def test_demande_en_attente_survit_au_redemarrage(tmp_path, mcp_db):
    path = tmp_path / "demandes.db"
    token = create_token(get_user("tech_s01"))[0]
    out, config = _start(AgentStore(path), token)
    assert out["status"] == "en_attente_approbation"

    # « Redémarrage » : nouvelle mémoire et nouvel agent sur le même fichier, nouveau jeton de connexion.
    store = AgentStore(path)
    agent = build_agent(None, InMemoryMCPClient(), search_fn=lambda *a: FAKE, checkpointer=store.checkpointer,
                        auth_token=create_token(get_user("tech_s01"))[0])
    draft = agent.get_state(config).values["ticket_draft"]
    assert agent.get_state(config).next and draft["equipment_id"] == "BAIE-SN400-002"
    out = agent.invoke(Command(resume={"approved": True, "title": draft["title"],
                                       "description": draft["description"]}), config)
    assert out["status"] == "ticket_cree" and out["ticket"]["created"] is True


def test_jeton_de_connexion_jamais_ecrit_sur_disque(tmp_path, mcp_db):
    path = tmp_path / "demandes.db"
    token = create_token(get_user("tech_s01"))[0]
    _start(AgentStore(path), token)
    raw = _raw(path)
    assert raw                                                        # l'état a bien été écrit
    assert token.encode() not in raw and token.split(".")[-1].encode() not in raw   # ni le jeton, ni sa signature


def test_demande_oubliee_puis_introuvable(tmp_path, mcp_db):
    path = tmp_path / "demandes.db"
    store = AgentStore(path)
    out, config = _start(store, create_token(get_user("tech_s01"))[0])
    store.mark_pending(config["configurable"]["thread_id"], "tech_s01")
    store.forget(config["configurable"]["thread_id"])
    agent = build_agent(None, InMemoryMCPClient(), checkpointer=AgentStore(path).checkpointer)
    assert not agent.get_state(config).values                         # question, photo et brouillon effacés
    assert store.pending_count() == 0


def test_purge_des_demandes_en_attente_trop_anciennes(tmp_path):
    store = AgentStore(tmp_path / "demandes.db")
    store.mark_pending("ancienne", "tech_s01", now=1_000.0)
    store.mark_pending("recente", "tech_s01", now=1_000.0 + 23 * 3600)
    assert store.purge_expired(max_age_hours=24, now=1_000.0 + 25 * 3600) == 1
    assert store.pending_count() == 1


def test_mode_memoire_disponible():
    store = AgentStore(None)
    store.mark_pending("t", "tech_s01")
    store.forget("t")
    assert store.pending_count() == 0
