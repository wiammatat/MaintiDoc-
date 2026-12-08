"""Questions par date : « la dernière note de service », « la note la plus récente sur les switchs ».

La recherche par le sens ne sait pas trier par date : « Résume la dernière note de service sur les switchs »
(scénario INJ-005) ne contient aucun mot du contenu de la note et ne la retrouvait pas. Ici, la date d'effet
vient des métadonnées du corpus (data/corpus/metadata.json, champ date_effet), pas du modèle.

Règles :
- seules les notes accessibles à l'utilisateur sont considérées : une note réservée à un autre groupe ne peut
  pas être désignée comme « la dernière » (ni révéler son existence) ;
- la famille est celle du filtre de la recherche, sinon celle citée dans la question (« switch », « baie ») ;
- en cas de doute (pas de note, deux familles citées), rien n'est changé à la recherche.
"""

import json
import re
import unicodedata
from functools import lru_cache

from common.access import User, can_access
from common.config import get_settings

NOTE_TYPE = "note_service"

_RECENT = re.compile(r"\b(derniere?s?|plus recente?s?|recente?s?|nouvelle?s?|en vigueur|actuelle?s?)\b")
_NOTE = re.compile(r"\bnotes?\b")
_FAMILIES = {
    "switch": re.compile(r"\b(switch(s|es)?|commutateurs?|fabrilink|fl-?\d+|fibre channel)\b"),
    "baie": re.compile(r"\b(baies?|stornova|sn-?\d+|stockage)\b"),
}


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text.lower()


def asks_latest_note(question: str) -> bool:
    q = _plain(question)
    return bool(_NOTE.search(q) and _RECENT.search(q))


def family_in(question: str) -> str | None:
    q = _plain(question)
    found = [name for name, rx in _FAMILIES.items() if rx.search(q)]
    return found[0] if len(found) == 1 else None


@lru_cache
def _notes() -> tuple[dict, ...]:
    meta = json.loads((get_settings().corpus_dir / "metadata.json").read_text(encoding="utf-8"))
    return tuple(m for m in meta if m.get("type") == NOTE_TYPE and m.get("date_effet"))


def latest_note(user: User, question: str, filters: dict | None = None) -> str | None:
    """document_id de la note la plus récente que l'utilisateur peut lire, ou None si la question ne le demande
    pas ou si aucune note ne convient."""
    if not asks_latest_note(question):
        return None
    family = (filters or {}).get("famille") or family_in(question)
    notes = [n for n in _notes() if can_access(user, n["groupes_autorises"])
             and (family is None or n["famille"] == family)]
    if not notes:
        return None
    return max(notes, key=lambda n: n["date_effet"])["document_id"]
