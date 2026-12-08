"""Réponse de l'agent mise en texte simple pour une messagerie (pas de HTML : le texte vient du modèle et des
documents, il n'est jamais interprété comme une mise en forme)."""

STATUS = {
    "answered": "Réponse",
    "needs_clarification": "Précision nécessaire",
    "abstained": "Pas de réponse fiable",
}


def agent_text(r: dict, limit: int) -> str:
    parts = []
    answer = r.get("answer") or {}
    if r.get("clarification_question") and not answer:
        parts.append(f"Précision nécessaire : {r['clarification_question']}")
    if answer:
        parts.append(f"{STATUS.get(answer.get('status'), 'Réponse')} : {answer.get('answer', '').strip()}")
        if answer.get("clarification_question"):
            parts.append(f"Question : {answer['clarification_question']}")
        cites = answer.get("citations") or []
        if cites:
            parts.append("Sources : " + " ; ".join(f"{c['document_id']} p. {c['page']}" for c in cites[:5]))
        for u in (answer.get("uncertainties") or [])[:3]:
            parts.append(f"À vérifier : {u}")
    hist = (r.get("historique") or {}).get("interventions") or []
    if hist:
        last = hist[0]
        parts.append(f"Dernière intervention : {last.get('date', '?')} · {last.get('description', '')}".strip())
    if r.get("status") == "en_attente_approbation" and r.get("ticket_draft"):
        d = r["ticket_draft"]
        parts.append(f"Brouillon de ticket préparé : « {d.get('title', '')} ». Il n'est PAS créé : relisez-le et "
                     "approuvez-le dans l'interface MaintiDoc (Assistant > Demandes en attente).")
    if r.get("errors") and not answer:
        parts.append("Erreur : " + " ; ".join(r["errors"][:2]))
    text = "\n\n".join(p for p in parts if p) or "Aucune réponse."
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
