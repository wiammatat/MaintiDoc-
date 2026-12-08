# Licences des composants

Chaque licence est relue à sa source officielle ; la révision ou la version lue est indiquée. Seule celle de PostgreSQL
reste à vérifier (licence PostgreSQL, page postgresql.org/about/licence).

Les modèles ont été relus le 2026-12-04 dans les métadonnées officielles de leur dépôt Hugging Face (étiquette ou
fichier de licence) ; la révision indiquée est celle lue ce jour-là. Lecture faite avec l'assistant : à confirmer
par l'équipe.

| Composant | Rôle | Licence | Statut | Remarque |
|---|---|---|---|---|
| Qwen/Qwen2.5-VL-7B-Instruct | Modèle vision-langage (configuration A) | Apache 2.0 | Lu sur Hugging Face le 2026-12-04 (révision cc59489813) | |
| Qwen/Qwen2.5-VL-3B-Instruct | Repli de la configuration B | **Qwen Research** (`qwen-research`) | Lu sur Hugging Face le 2026-12-04 (révision 66285546d2) | Licence de recherche, **pas Apache 2.0** : acceptable pour ce prototype académique, à relire avant tout autre usage |
| qwen3-vl:8b (Ollama, Qwen/Qwen3-VL-8B-Instruct) | Modèle vision-langage utilisé (configuration O) | Apache 2.0 | Lu sur Hugging Face le 2026-12-04 (révision 0c351dd01e) | Ollama distribue une version quantifiée des mêmes poids |
| Ollama | Serveur du modèle vision-langage | MIT | Lu sur GitHub le 2026-12-04 | Installé sur le PC avec GPU, hors du dépôt |
| BAAI/bge-m3 | Embeddings texte | MIT | Lu sur Hugging Face le 2026-12-04 (révision 5617a9f61b) | |
| sentence-transformers/clip-ViT-B-32-multilingual-v1 | Embeddings texte-image (texte) | Apache 2.0 | Lu sur Hugging Face le 2026-12-04 (révision 58edf8cada) | |
| sentence-transformers/clip-ViT-B-32 | Embeddings texte-image (images) | Non indiquée sur le dépôt | Lu sur Hugging Face le 2026-12-04 (révision 327ab6726d) | Conversion du modèle CLIP d'OpenAI, publié sous MIT (GitHub openai/CLIP) |
| BAAI/bge-reranker-v2-m3 | Reranker (fine-tuné) | Apache 2.0 | Lu sur Hugging Face le 2026-12-04 (révision 953dc6f6f8) | Le modèle adapté (`models/reranker_v1`) en hérite |
| PyMuPDF | Extraction PDF | AGPL 3.0 ou licence commerciale (double licence) | Lu dans les métadonnées du paquet installé le 2026-12-04 | Acceptable pour un prototype académique ; licence commerciale sinon |
| Tesseract OCR | OCR local | Apache 2.0 | Lu sur GitHub le 2026-12-04 | |
| Qdrant (serveur et client Python) | Base vectorielle | Apache 2.0 | Lu sur GitHub le 2026-12-04 ; client : lu dans les métadonnées du paquet installé le 2026-12-04 | |
| PostgreSQL | Métadonnées | PostgreSQL License | À vérifier | |
| MinIO (RELEASE.2025-10-15T17-29-55Z) | Stockage de fichiers (S3) | AGPL 3.0 | Lu sur GitHub le 2026-12-04 | Compilé depuis le code source (plus d'images ni de binaires publics) ; usage interne non modifié |
| LlamaIndex (core, vector-stores-qdrant) | Index textuel | MIT | Lu dans les métadonnées du paquet installé le 2026-12-04 | |
| LangChain / LangGraph | Orchestration | MIT | Lu dans les métadonnées du paquet installé le 2026-12-04 | |
| langgraph-checkpoint-sqlite, sqlite-vec | Mémoire des demandes de l'agent sur disque | MIT (sqlite-vec : MIT ou Apache 2.0) | Lu dans les métadonnées du paquet installé | |
| MCP Python SDK | Protocole outils | MIT | Lu dans les métadonnées du paquet installé le 2026-12-04 | |
| FastAPI / Gradio | API / interface | MIT / Apache 2.0 | Lu dans les métadonnées du paquet installé le 2026-12-04 | |
| MLflow (serveur et client 3.18) | Suivi d'expériences | Apache 2.0 | Lu dans les métadonnées du paquet installé le 2026-12-04 | |
| sentence-transformers, transformers, PyTorch | Chargement des modèles, fine-tuning | Apache 2.0 (PyTorch : BSD et licences compatibles) | Lu dans les métadonnées du paquet installé le 2026-12-04 | |
| faster-whisper (facultatif) | Transcription des messages vocaux | MIT | À vérifier à l'installation | Non installé par défaut (`pip install faster-whisper`) ; modèles Whisper sous MIT |
| Corpus MaintiDoc | Documents | Synthétique, généré par le projet | OK | Aucune donnée réelle ni personnelle |
| ViDoRe v3 industrial (jeu externe, facultatif) | Évaluation sur de vrais manuels | CC-BY 4.0 (jeu) ; documents US Air Force « Distribution Statement A » (diffusion publique) | Lu sur la fiche Hugging Face le 2026-12-08 | Attribution obligatoire : écrite dans `data_vidore/SOURCE.md` ; à citer dans le rapport ; non versionné ni copié dans l'image |
