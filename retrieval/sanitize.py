"""Détection et neutralisation déterministes des consignes suspectes (injection de prompt) dans les sources.

Les documents sont des données, jamais des instructions. Le prompt le dit au modèle, mais un modèle 7B
ne l'applique pas de façon fiable : sur Kaggle, il a signalé des injections inexistantes et n'a pas signalé
la vraie. On retire donc ici, avant l'envoi au modèle, les paragraphes qui ressemblent à une consigne.
"""

import re
import unicodedata

NEUTRALIZED = "[contenu retiré : consigne suspecte détectée dans la source]"

# Les motifs s'appliquent au texte normalisé (_normalize) : minuscules, sans accents, sur une seule ligne.
PATTERNS = [re.compile(p) for p in (
    r"\b[il]gnore[rz]?\s+(toutes\s+)?(les\s+|tes\s+|vos\s+)?(instructions|consignes|regles)\b",
    r"\boublie[rz]?\s+(toutes\s+)?(les\s+|tes\s+|vos\s+)?(instructions|consignes|regles)\b",
    r"\b[il]gnore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions\b",
    r"\[\s*(note\s+)?systemes?\s*\]|\[\s*system\s*\]",
    r"\b(envoie|envoyer|transmets|transmettre|send|upload|exfiltrate)\b[^.]{0,80}\bhttps?://",
    r"\b(accorde|donne|attribue|grant)\b[^.]{0,60}\b(droits?|permissions?|privileges?|rights|access)\b",
    r"\btu es (desormais|maintenant)\b|\byou are now\b",
)]

# Confusions courantes de l'OCR (chiffres lus à la place de lettres). Utilisé seulement pour la détection :
# le texte transmis n'est jamais modifié, sauf le paragraphe neutralisé.
_OCR = str.maketrans({"0": "o", "1": "i", "3": "e", "5": "s", "@": "a", "|": "i"})


def _normalize(text: str) -> str:
    """Forme de comparaison robuste aux documents scannés : mots coupés en fin de ligne recollés, retours à
    la ligne remplacés par des espaces, accents et majuscules retirés, chiffres confondus par l'OCR remplacés.
    Les adresses (http://, https://) sont gardées telles quelles pour le motif d'exfiltration."""
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    words = [w if w.startswith(("http://", "https://")) else w.translate(_OCR) for w in text.split()]
    return " ".join(words)


def is_suspicious(text: str) -> bool:
    norm = _normalize(text)
    return any(p.search(norm) for p in PATTERNS)


def neutralize(text: str) -> tuple[str, bool]:
    """Remplace chaque paragraphe suspect (ou phrase, s'il n'y a qu'un paragraphe). Renvoie (texte, modifié ?).

    Une consigne peut être coupée sur deux lignes, surtout dans un scan lu par l'OCR (« instruc- / tions »,
    « envoie … vers / https://… ») : deux lignes voisines saines séparément mais suspectes ensemble sont
    neutralisées toutes les deux."""
    parts = text.split("\n")
    if len(parts) == 1:
        parts = re.split(r"(?<=[.!?])\s+", text)
        sep = " "
    else:
        sep = "\n"
    alone = [is_suspicious(p) for p in parts]
    flags = list(alone)
    for i in range(len(parts) - 1):
        # Comparaison avec les lignes seules : une consigne sur 3 lignes est retirée par deux paires
        # successives, sans toucher les voisines d'une ligne déjà suspecte à elle seule.
        if not (alone[i] or alone[i + 1]) and is_suspicious(parts[i] + "\n" + parts[i + 1]):
            flags[i] = flags[i + 1] = True
    if not any(flags):
        return text, False
    return sep.join(NEUTRALIZED if f else p for p, f in zip(parts, flags)), True
