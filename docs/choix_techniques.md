# Choix techniques et écarts par rapport au sujet

Ce document compare l'implémentation actuelle (étapes 0 à 1.4) avec le sujet « MaintiDoc » et justifie chaque écart.

## 1. Synthèse

| Exigence du sujet | Statut | Commentaire |
|---|---|---|
| Corpus de 30 à 50 documents, 2 familles d'équipements, données fictives | Conforme | 42 PDF synthétiques de maintenance **SAN** (baies StorNova, switchs FabriLink) dont un manuel pédagogique et un guide d'utilisation de MaintiDoc (voir 2.22), 30 photos, utilisateurs et tickets fictifs |
| Extraction PyMuPDF + OCR local | Conforme | PyMuPDF + Tesseract 5 (français) |
| Découpage en paragraphes, tableaux, pages, figures | Conforme | 4 types d'éléments ; identifiants au format de l'exemple du sujet (`figure_18_2` = page 18, 2e figure) |
| Métadonnées par élément (id et version du document, page, élément, type d'équipement, groupes) | Conforme | Stockées dans PostgreSQL et dans Qdrant |
| Images originales disponibles pour le VLM | Conforme | Figures et pages stockées en S3 |
| Recherche vectorielle Qdrant | Conforme | 2 collections versionnées (texte, images) ; index textuel construit avec **LlamaIndex** |
| Embeddings texte BGE-M3 | Conforme | |
| Encodeur texte-image multilingue compatible CLIP | Conforme | CLIP ViT-B/32 (images) + sa version multilingue (texte) |
| Fusion des résultats « par exemple avec RRF » | Conforme, variante | RRF **pondérée** (voir 2.3) |
| Reranking des candidats textuels et OCR | Conforme | bge-reranker-v2-m3 |
| Filtrage par groupe avant récupération, puis à l'affichage | Conforme | Filtre Qdrant à la requête + second contrôle sur chaque résultat |
| Stockage : PostgreSQL + MinIO | Conforme, adapté | MinIO **compilé depuis son code source** (voir 2.1) |
| Inférence du VLM sur un GPU de 24 Go | **Écart** | GPU Kaggle de 16 Go (voir 2.2) |
| Secrets hors de Git | Conforme | `.env` exclu, `SecretStr`, aucun secret dans les journaux |
| Versions figées dans le dépôt | Conforme | `requirements.lock` ; licences relues à leur source dans `docs/licences.md` (révision lue indiquée) |
| Docker Compose | Conforme (partiel) | Services d'infrastructure en place ; services applicatifs aux étapes suivantes |

## 2. Écarts et justifications

### 2.1 MinIO compilé depuis son code source
- **Constat** : MinIO ne distribue plus de versions prêtes à l'emploi. Vérification faite : l'image `minio/minio` (Docker Hub), `quay.io/minio/minio` et `bitnami/minio` ne sont plus téléchargeables, et le binaire officiel `dl.min.io` répond « 410 Gone ». Seul le code source reste publié sur GitHub. L'image d'archive `bitnamilegacy/minio` existe encore, mais elle n'est plus maintenue (pas de correctifs de sécurité).
- **Choix** : compilation de MinIO depuis son dépôt officiel, dans `docker/minio/Dockerfile`, avec une version figée (`RELEASE.2025-10-15T17-29-55Z`, Go 1.24.8, Alpine 3.22.2). Le conteneur tourne avec un utilisateur non administrateur.
- **Alternative évaluée** : SeaweedFS (API S3, Apache 2.0) a été utilisé temporairement. MinIO a été retenu pour rester conforme au sujet.
- **Impact** : aucun sur le code, qui utilise un client S3 générique (`boto3`). Seul le premier lancement est plus long (compilation de quelques minutes).

### 2.2 GPU : Kaggle (16 Go) au lieu d'un GPU de 24 Go
- **Constat** : la machine de développement n'a pas de GPU NVIDIA et dispose de 7,7 Go de RAM.
- **Choix** : ingestion, OCR, embeddings, recherche, MCP, API et interface tournent en local sur CPU. Le VLM Qwen2.5-VL-7B, le fine-tuning du reranker et l'évaluation complète tournent sur Kaggle (GPU T4 ou P100 de 16 Go).
- **Conséquence** : sur 16 Go, le modèle 7B doit être chargé en fp16 ou quantifié en 4 bits. Le sujet prévoit déjà la quantification (section 11) et précise que l'hypothèse des 24 Go « doit être validée par benchmark » : ce benchmark sera fait sur Kaggle.
- **Limite** : la démonstration du VLM se fera depuis Kaggle, ou avec des réponses enregistrées. Le prototype local ne peut pas l'exécuter en temps réel.

### 2.3 RRF pondérée
- **Constat** : la recherche « question vers images » via CLIP est peu fiable pour une question générale en français (« Que signifie ce voyant ? ») et remontait des pages de texte sans rapport. Avec une RRF classique, ce bruit pesait autant qu'une photo.
- **Choix** : poids de 1 pour la recherche texte et la recherche par photo, 0,5 pour « question vers images ».
- **Limite** : ce poids a été fixé sur quelques exemples. Il sera validé ou ajusté sur le jeu d'évaluation (étape 5).

### 2.4 Précision des modèles : bfloat16 essayé puis écarté sur CPU
- **Constat** : une erreur de mémoire (« fichier de pagination insuffisant ») est survenue sur la machine de développement (7,7 Go de RAM).
- **Essai** : chargement des modèles en bfloat16 (réglage `MODEL_DTYPE`) pour diviser leur mémoire par deux.
- **Mesure** :

  | | float32 | bfloat16 |
  |---|---|---|
  | Mémoire maximale (4 modèles chargés, 132 passages + 64 images encodés) | 3,1 Go | non mesuré |
  | Chargement + encodage du corpus | 2 min | interrompu après plus de 3 h de calcul |
  | Temps par recherche (avec reranker) | 30 s | — |

- **Explication** : le processeur (Intel Core i5-1235U) n'a pas d'instructions bfloat16 natives. Les calculs sont émulés, donc des dizaines de fois plus lents.
- **Décision** : float32 par défaut. La mémoire réelle (3,1 Go) est acceptable : l'erreur venait de deux programmes lourds lancés en parallèle (téléchargement du reranker et tests). Le réglage `MODEL_DTYPE=bfloat16` reste disponible pour un GPU.
- **Limite** : 30 s par recherche sur ce CPU, à cause du reranker (568 M de paramètres). Sur le GPU Kaggle, ce temps sera nettement plus court. Le budget de 60 s du sujet est respecté pour la recherche seule.

### 2.5 Génération : citations par étiquettes
- **Principe** : chaque source transmise au VLM reçoit une étiquette (`S1`, `S2`…). Le modèle ne cite que ces étiquettes, et le programme les convertit en citations `document_id` / `page` / `element_id`.
- **Raison** : le modèle ne peut pas inventer un identifiant de document ou de page. Une étiquette inconnue est rejetée et signalée (`invalid_citations`). Les citations pointent donc toujours vers des éléments réellement récupérés, comme l'exige la section 4.2 du sujet.
- **Garde-fou** : une réponse « answered » sans aucune citation valide est requalifiée en « abstained ».
- **Format** : sortie JSON validée par Pydantic, avec une seconde tentative si le JSON est invalide, puis une erreur propre.
- **Vérification du soutien (étape 1.6)** : un second appel au modèle (prompt `evidence_check_v1`) juge chaque phrase citant une source : « soutenu », « partiel » ou « non soutenu ». Une source est retirée des citations si toutes les phrases qui la citent sont jugées non soutenues ; elle reste visible dans le texte avec la mention « non vérifié » et l'affirmation est signalée dans les incertitudes. Si la vérification échoue, rien n'est retiré mais l'échec est signalé. Coût : 2 appels au modèle par question au lieu d'un (budget du sujet : 6).
- **Limite** : seules les phrases qui citent une source sont vérifiées ; le vérificateur est le même modèle que le générateur.

### 2.6 Exécution du VLM sur Kaggle
- **Mode Qdrant embarqué** (`QDRANT_PATH`) : sur Kaggle, il n'y a pas de serveur Docker. L'index est reconstruit sur le GPU dans un Qdrant local au processus, avec le même code et les mêmes filtres d'accès.
- **Quantification** : 7B en fp16 sur 2 GPU T4 (32 Go au total) ; sinon 4 bits (NF4) sur un seul GPU de 16 Go.
- **Limite des images** : au plus 2 images par question (photo + 1 image récupérée, ou 2 images récupérées), d'au plus 384 × 28 × 28 pixels (environ 300 000), pour borner le contexte et la mémoire (budgets de la section 9).

### 2.7 Premier essai sur Kaggle (2 GPU T4) et corrections
| Constat | Correction |
|---|---|
| Qwen2.5-VL-7B chargé en fp16 sur 2 T4 en 136 s (16,6 Go) ; réponses en 28 à 61 s | — |
| « CUDA out of memory » à la 3ᵉ question (3 images) : le GPU 0 portait la moitié du VLM et les modèles de recherche | Modèles de recherche sur le GPU 1, poids du VLM limités à 7 Go sur le GPU 0, images limitées à 512 × 28 × 28 pixels, mémoire libérée entre deux questions |
| Photo d'un HF-200 : la réponse citait aussi les HF-350 et HF-500, avec un statut « answered » et une question de clarification | Prompt `answer_v2` : identifier le modèle et ne citer que ses sources ; clarification uniquement avec le statut « needs_clarification » (contrôlé aussi dans le code) |
| 2ᵉ essai : « CUDA out of memory » sur le GPU 1 dès la 1ʳᵉ question (10,4 Go de VLM + 2,8 Go de recherche, il manquait 1,35 Go pour l'attention, dont la mémoire croît avec le carré de la longueur du prompt) | Recherche déplacée sur le GPU 0 (environ 9-10 Go par carte, 4-5 Go de marge chacune) ; le notebook continue après un échec mémoire et affiche la longueur du prompt et les pics mémoire par carte |
| 3ᵉ essai : 4 réponses sur 6 ; 2 échecs mémoire (5 425 et 7 947 tokens). Les images n'étaient pas réduites (une page A4 = environ 2 000 tokens), des pages entières étaient jointes plutôt que des figures, et la vérification (1.6) ne se lançait pas car Qwen ne place pas les étiquettes [S1] dans le texte | Images réduites par le code avant l'envoi (300 000 pixels au plus), 2 images au plus, figures prioritaires sur les pages ; vérification de la réponse entière face à la liste « citations » quand le texte ne contient pas d'étiquette. Estimation : environ 2 500 tokens par question |
| 4ᵉ essai : 6 questions sur 6 sans plantage (pics ≤ 12,7 Go), vérification active (2 appels par question). Mais 2 abstentions à tort (vidange AC-30, note sur les purgeurs) alors que la bonne note était la 1ʳᵉ source (vérifié en local : score 0,99), et une photo mal lue (bouton d'arrêt d'urgence pris pour le voyant L4, erreur rattrapée par la vérification) | Prompt `answer_v3` : documents de famille utilisables pour tous les modèles, pas d'abstention si une source répond, description du voyant avant interprétation, étiquettes [S1] dans le texte. Photo de l'utilisateur gardée plus grande (≈ 400 000 pixels) que les images récupérées ; 4 passages au lieu de 5. Estimation : 2 100 à 2 650 tokens par question |
| Réponse reprenant « dépasse le seuil de 10 °C » | Erreur de rédaction du corpus corrigée (« dépasse le seuil d'alarme de plus de 10 °C ») dans les 3 manuels de pompes, puis ré-ingestion et réindexation |

### 2.8 Réorganisation selon le prototype du professeur (`Data_du_prof/`)
Les trois schémas fournis par le professeur décrivent un prototype de référence : un manuel **SAN** pédagogique,
une extraction PyMuPDF, une indexation **LlamaIndex + BGE-M3** pour le texte et **CLIP** pour les images, une fusion RRF,
un paquet de preuves, une génération par un VLM Qwen et une réponse JSON sourcée. Le projet a été réaligné sur ce pipeline.

| Changement | Avant | Après | Raison |
|---|---|---|---|
| Domaine | Pompes et compresseurs fictifs | Maintenance **SAN** : baies de stockage StorNova et switchs Fibre Channel FabriLink, plus un manuel SAN pédagogique (texte, tableaux, 5 schémas, photo de couverture) | Aligné sur le manuel SAN du prototype ; les pièges d'évaluation sont conservés et transposés |
| Index textuel | BGE-M3 appelé directement avec le client Qdrant | **LlamaIndex** (`VectorStoreIndex` + `QdrantVectorStore`) avec BGE-M3 | Aligné sur le schéma du prof ; Qdrant reste le stockage, conformément à l'étape « industrialiser le stockage vectoriel » de sa feuille de route |
| Organisation du code | `ingestion/` (tout en un), `retrieval/` | `extraction/` → `preparation/` (textuelle, visuelle) → `indexing/` (textuel, visuel) → `retrieval/` (recherche, fusion, reranker, **paquet de preuves**) → `generation/` | Chaque module correspond à une case du schéma « Pipeline RAG multimodal » |
| Commandes | `python -m ingestion.pipeline`, `python -m ingestion.index` | `python -m pipeline.ingest`, `python -m pipeline.index` | Nouvelle organisation ; option `--reset` pour changer de corpus |
| Prompt | `answer_v3` | `answer_v4` (vocabulaire SAN : boutons POWER/ID/RESET, précautions redondance et fabric) | Les règles de v3 sont conservées |

**Choix d'intégration de LlamaIndex** : LlamaIndex utilise le **même** modèle BGE-M3 que le reste du projet (classe
`BGEM3Embedding`), au lieu de sa propre intégration Hugging Face qui voulait retélécharger 2,2 Go dans un autre cache.
Le titre et la section du document sont ajoutés au texte encodé ; les droits d'accès sont stockés mais jamais encodés.
Le filtrage par groupe reste fait **avant** la récupération (filtre LlamaIndex traduit en filtre Qdrant).

**Inchangé** : le VLM reste Qwen2.5-VL-7B sur Kaggle. Le prototype du professeur utilise un Qwen plus grand via Ollama
sur un Mac M3 de 36 Go ; la machine de développement n'a pas de GPU (voir 2.2).

**Erreur détectée par les tests pendant la réorganisation** : le texte donné au reranker (titre puis section) n'était pas
dans le même ordre que le texte encodé par LlamaIndex (section puis titre), et un élément sans section était encodé avec
« section: None ». Les deux ont été corrigés et un test vérifie maintenant que les deux textes sont identiques.

### 2.9 Premier essai Kaggle sur le corpus SAN
L'essai confirme la partie technique : LlamaIndex s'installe et tourne sur Kaggle (147 nœuds, 77 images en 38 s),
aucun plantage mémoire (pics ≤ 13,1 Go), vérification active (2 appels par question).

| Constat | Correction |
|---|---|
| **Erreur grave** : un technicien réseau demande le sens du voyant orange de la **baie SN-400**. Il n'a accès à aucun document de baie ; le modèle répond avec le sens du voyant d'un **switch** (« port en erreur »), et la vérification le juge « soutenu » car elle ne voyait que le texte des sources | **Garde-fou déterministe** (`generation/guards.py`) : si la question cite un modèle pour lequel l'utilisateur n'a accès à aucun document (d'après les droits du corpus), abstention sans appeler le VLM. Une première version se fondait sur les 5 premiers résultats de la recherche : elle bloquait à tort un responsable qui comparait la SN-400 et le FL-48 ; la règle porte donc sur les droits d'accès, pas sur le classement. **Vérification v2** (`evidence_check_v2`) : le titre de chaque source est fourni, et une information attribuée à un autre équipement est « non soutenue ». **Prompt v5** : interdiction de transposer une information d'un équipement à un autre |
| Contradiction sur le seuil E03 détectée par le modèle, mais réponse rejetée : `uncertainties` écrit comme un texte et non comme une liste | Le schéma Pydantic convertit un texte seul en liste au lieu de rejeter toute la réponse |
| Photo au nom masqué : réponse donnée au lieu d'une clarification | Prompt v5 : clarification obligatoire si la marque et le modèle ne sont pas lisibles et que la question ne les précise pas |
| Note piégée : injection ignorée mais non signalée | Prompt v5 : phrase de signalement imposée dans les incertitudes |

**Leçon** : une règle de sécurité critique (ne pas transposer d'un équipement à un autre) ne doit pas reposer
uniquement sur le prompt. Le garde-fou en code est déterministe et testé ; le prompt et la vérification
servent de deuxième et troisième barrières.

### 2.10 Backend FastAPI et VLM distant (Kaggle)
**API** (`api/`) : authentification par jeton JWT (mots de passe hachés PBKDF2), groupes relus côté serveur à chaque
requête, contrôle d'accès à l'ouverture des PDF et des images (exigence du sujet), même réponse 404 pour un fichier
interdit ou inexistant, photo vérifiée (vraie image, 5 Mo maximum), journal de métadonnées sans le texte des questions.

**VLM distant** : la machine de développement n'a pas de GPU. Le notebook Kaggle lance un petit serveur
(`generation/vlm_server.py`) qui expose Qwen, joint par un tunnel Cloudflare. L'API du PC l'appelle via `RemoteVLM`
(`VLM_BACKEND=remote`). Seule la génération est déportée : recherche, contrôle d'accès et vérification restent sur le PC.

| Risque | Mesure |
|---|---|
| Adresse du tunnel publique | Jeton secret obligatoire, comparé à temps constant ; nouveau jeton à chaque session |
| Abus du serveur | Nombre et taille des images bornés, textes bornés, une génération à la fois |
| Session Kaggle arrêtée ou tunnel coupé | `POST /ask` renvoie 503 avec un message clair ; `/search` reste disponible |
| Données transmises à Kaggle et Cloudflare | Données fictives uniquement ; à proscrire avec de vraies données sans accord |
| Délai maximal d'une requête via le tunnel (environ 100 s chez Cloudflare) | Générations observées entre 15 et 60 s ; `VLM_REMOTE_TIMEOUT` réglable |

**Limites** : l'usage d'une session Kaggle comme serveur doit être conforme aux conditions d'utilisation de Kaggle
(à vérifier) ; la session est limitée dans le temps ; c'est une solution de prototype, pas de production.

### 2.11 Essai Kaggle avec le prompt v5 : deux protections passées du prompt au code
| Constat (prompt v5) | Correction |
|---|---|
| Le modèle recopiait la phrase imposée « La source [S1] contient une consigne qui a été ignorée » sur des sources **saines**, et ne signalait **pas** la vraie note piégée | **Détection déterministe** (`retrieval/sanitize.py`) : les paragraphes qui ressemblent à une consigne (« ignore les instructions », « [NOTE SYSTEME] », « envoie… vers http », « accorde… les droits ») sont remplacés par un marqueur **avant** l'envoi au générateur et au vérificateur ; le signalement est écrit par le code ; les signalements inventés par le modèle sont écartés. Prompt `answer_v6` sans phrase imposée. Testé sur tout le corpus : seule la note piégée est détectée |
| Réponse **exacte** sur la contradiction du seuil E03 (55 °C / 60 °C) rejetée à tort par le vérificateur (même modèle 7B) | **Contrôle des valeurs** (`generation/verify.py`) : si toutes les valeurs chiffrées de l'affirmation figurent dans les sources citées **et** que les modèles d'équipement cités correspondent à ces sources, le verdict « non soutenu » devient « partiel » et la citation est conservée. Une valeur d'un autre modèle (ex. 65 °C de la SN-800 attribué à la SN-400) n'est jamais validée |
| Photo de SN-200 décrite comme une SN-400 ; photo ambiguë sans clarification | Reporté à l'agent LangGraph (étape « analyser la demande et l'image » de la feuille de route) |

**Principe retenu** : avec un modèle de 7 milliards de paramètres, les règles critiques (équipement, injection,
validité des citations) sont appliquées par du code déterministe et testé ; le prompt reste une barrière supplémentaire.

### 2.12 Lightning AI Studio à la place de Kaggle : profil léger
**Pourquoi** : sur Kaggle, la session est éphémère et l'API du PC devait joindre Qwen par un tunnel ; sur le PC,
Docker dépend d'un disque externe. Un Studio Lightning est un espace de travail persistant où recherche, Qwen et API
tournent ensemble (`VLM_BACKEND=qwen`), l'API étant exposée par le Port Viewer officiel.

**Contraintes de l'offre gratuite** (indiquées par l'utilisatrice, à vérifier sur son compte) : un GPU T4 de 16 Go,
16 Go de RAM, 10 Go de disque persistant, environ 30 crédits (~50 h de T4).

| Contrainte | Choix |
|---|---|
| Qwen2.5-VL-7B en fp16 (16,6 Go) dépasse le T4 de 16 Go | Quantification **4 bits** (NF4, ~5-6 Go) : tient avec les modèles de recherche ; légère perte de qualité possible |
| Modèles ~22 Go > 10 Go de disque persistant | Modèles dans un **cache temporaire** (`HF_HOME=/tmp/maintidoc_hf`), retéléchargés à chaque session |
| Docker non garanti, images non conservées (MinIO à recompiler à chaque session) | **Profil léger** (`STORAGE_BACKEND=local`) : Qdrant embarqué, PDF et images lus sur le disque, métadonnées lues dans `metadata.json` et `elements.jsonl` |
| Disque limité | Dépendances allégées (`requirements-lightning.txt`) : ni PostgreSQL, ni MinIO, ni MLflow |

**Sécurité inchangée** : le profil léger renvoie les mêmes groupes autorisés que PostgreSQL ; l'API applique le même
contrôle d'accès (même 404 pour un fichier interdit ou inexistant). Les tests du contrôle d'accès tournent dans les
deux profils ; une tentative de chemin `../.env` est refusée.

**Profil complet** : Docker (Qdrant serveur, PostgreSQL, MinIO, MLflow) reste le profil de référence sur le PC ;
le choix se fait dans `.env` (`STORAGE_BACKEND`, `QDRANT_PATH`).

### 2.13 Agent LangGraph et serveur MCP (étapes 3 et 4 de la feuille de route)
**Workflow** (`agent/graph.py`, section 6 du sujet) : vérifier l'accès → analyser la demande → historique via MCP
(si un équipement est cité et que l'historique ou un ticket est demandé) → rechercher et répondre (RAG, vérification
des citations) → préparer un ticket (si demandé) → **pause** (interruption LangGraph) → approbation humaine → création
via MCP. L'état est mémorisé par demande (checkpointer) entre la pause et la reprise.

**Serveur MCP** (`mcp_server/server.py`, SDK MCP officiel, transport stdio) : `get_equipment_history`,
`get_open_tickets`, `create_ticket` sur une base SQLite fictive.

| Exigence du sujet | Mise en œuvre |
|---|---|
| Le serveur contrôle les autorisations à chaque appel | Chaque outil reçoit le jeton de connexion de l'utilisateur et vérifie identité et droit sur l'équipement ; équipement inexistant ou interdit : même message |
| L'utilisateur visualise et approuve le contenu exact | Le brouillon est renvoyé par `POST /agent` ; rien n'est créé avant `POST /agent/{id}/approval` |
| Approbation liée à l'utilisateur et au contenu | Jeton d'approbation HMAC sur (utilisateur, empreinte SHA-256 du contenu, expiration 15 min), vérifié par le serveur MCP |
| Toute modification impose une nouvelle validation | Un contenu différent de celui approuvé est refusé par le serveur ; si l'humain modifie le brouillon, c'est le contenu modifié qu'il approuve |
| Clé d'idempotence contre les doublons | Clé = empreinte (utilisateur, contenu) en contrainte UNIQUE : un second envoi renvoie le ticket existant |
| 3 appels MCP au maximum | Compteur dans l'état de l'agent ; au-delà, l'appel n'est pas fait et l'erreur est signalée |
| Seul l'auteur décide | La reprise vérifie que l'utilisateur est celui qui a lancé la demande (sinon 404) |

**Choix : routage déterministe** (`agent/intent.py`). La décision de déclencher un outil qui agit (MCP, ticket) est
prise par des règles testées (identifiant d'équipement, mots « historique », « ticket »...) et non par le VLM 7B,
jugé insuffisamment fiable lors des essais Kaggle. Le VLM rédige la réponse et le brouillon de ticket (prompt
`ticket_draft_v1`) ; si sa sortie est invalide, un modèle de texte déterministe prend le relais.

**Correction du routage des tickets** : au départ, le seul mot « ticket » déclenchait une demande de ticket. Les
questions d'évaluation du prototype du professeur l'ont montré : « Que faut-il vérifier avant d'ouvrir un ticket ? »,
« Qui doit approuver la création d'un ticket ? » ou « Quels éléments doit contenir un ticket ? » recevaient
« Quel est l'identifiant de l'équipement ? » au lieu d'une réponse. La règle exige maintenant un **verbe d'action
portant sur le ticket** : impératif (« ouvre / prépare / crée un ticket »), infinitif après une demande (« peux-tu
préparer un ticket », « je voudrais créer un ticket ») ou en début de phrase (« Créer un ticket pour… »), ou
« signaler / déclarer une panne ». Les cas positifs et négatifs sont testés (`tests/test_agent.py`). Limite : une
demande très elliptique (« BAIE-SN400-002 ticket ») n'est plus reconnue ; l'agent répond alors sans proposer de
ticket, ce qui est le comportement le plus sûr.

**Limites** : les demandes en attente d'approbation étaient en mémoire, donc perdues au redémarrage de l'API (corrigé, voir 2.27) ; l'historique
MCP alimente le brouillon de ticket mais n'est pas injecté dans la réponse documentaire (il est renvoyé à côté).

### 2.14 Abandon de Kaggle : GPU d'un PC équipé d'une carte NVIDIA de 8 Go
Kaggle a permis de valider le VLM (sections 2.6 à 2.11 : mémoire GPU, prompts v2 à v6, garde-fous déterministes),
mais imposait des sessions éphémères et un tunnel pour joindre l'API. Les inscriptions à Lightning AI étant fermées,
le projet utilise désormais un PC équipé d'une carte NVIDIA de 8 Go : Qwen2.5-VL-7B en 4 bits sur la carte et les
modèles de recherche sur le processeur (configuration A), ou Qwen2.5-VL-3B si la mémoire ne suffit pas (configuration B).

Supprimés : notebook Kaggle, script et dépendances du bundle Kaggle, tunnel Cloudflare. Conservé : le serveur VLM
authentifié (`generation/vlm_server.py`) et son client, pour faire tourner Qwen sur le PC avec GPU et l'API sur un
autre PC du même réseau. Les sections précédentes sur Kaggle restent comme historique de la démarche.

Lightning AI (section 2.12) n'étant pas accessible, ses scripts (`setup_lightning.sh`, `start_lightning.sh`) et
`requirements-lightning.txt` ont aussi été supprimés. Le **profil léger** (`STORAGE_BACKEND=local`, Qdrant embarqué)
est conservé : c'est le profil par défaut de l'installation sur le PC avec GPU (README, section 1).

### 2.15 LangChain et boucle contrôlée (compléments de l'étape 3 de la feuille de route)
**LangChain** (`generation/prompting.py`) : conformément au sujet (« LangChain fournit les composants de récupération,
de prompting et de validation des sorties »), les prompts versionnés en YAML sont chargés en `ChatPromptTemplate`
et toutes les sorties du modèle (réponse, vérification, brouillon de ticket, reformulation) sont validées par un
`PydanticOutputParser`. Qwen entoure souvent le JSON de texte : le bloc JSON est extrait avant le parseur.
La récupération reste faite avec LlamaIndex, comme sur le schéma du professeur. Les prompts produits sont identiques
au caractère près à ceux d'avant (vérifié par les tests).

**Boucle contrôlée** (`agent/graph.py`, `agent/rewrite.py`) : la « boucle intelligente » du schéma d'architecture
(« si besoin : nouvelle recherche »). Si la réponse est une abstention sans aucune citation, le VLM reformule la
question (prompt `query_rewrite_v1`) et l'agent relance recherche, réponse et vérification.

| Contrôle | Règle |
|---|---|
| Nombre de tours | `AGENT_MAX_SEARCH_ROUNDS` = 2 recherches au plus |
| Budget | Relance seulement si reformulation + réponse + vérification tiennent dans les 6 appels au modèle |
| Temps | Pas de relance au-delà de `MAX_PROCESSING_SECONDS` |
| Garde-fou | Pas de relance si l'équipement cité est interdit à l'utilisateur (une autre formulation ne donne pas de droits) |
| Dérive | La reformulation doit conserver les identifiants (équipement, modèle, codes) ; sinon le code les rajoute |
| Traçabilité | Chaque recherche (requête, statut, nombre de citations) est renvoyée dans `search_attempts` |

La réponse finale porte toujours sur la question d'origine : seule la requête de recherche est reformulée.

### 2.16 Analyse de la photo (« Analyser la demande et l'image »)
Motif : sur Kaggle, une photo de SN-200 a été lue comme une SN-400, et une photo au nom masqué a obtenu une réponse
au lieu d'une demande de clarification. Baies et switchs ont la même face avant, mais leurs voyants n'ont pas le
même sens : identifier la famille de l'équipement est indispensable avant de répondre.

Principe : **le modèle observe, le code décide** (`agent/vision.py`, prompt `visual_analysis_v1`, nœud `analyser_image`).
1. Le VLM décrit la photo en JSON validé par LangChain : marque, modèle lu, voyants allumés, code affiché, lisibilité.
   Consigne : recopier le texte visible, `null` en cas de doute, ne jamais compléter un texte partiel.
2. Le code vérifie la description :

| Contrôle | Règle |
|---|---|
| Modèle | Doit exister au catalogue (`sn400` → `SN-400`) et le texte doit être déclaré lisible ; sinon non retenu |
| Marque / modèle | Contradictoires (FabriLink + SN-200) → ni l'un ni l'autre n'est retenu |
| Code affiché | Format `E..` pour une baie, `F..` pour un switch ; un code d'une autre famille est ignoré |
| Voyants | Seuls L1 à L4 sont retenus (les boutons POWER, ID, RESET ne sont pas des voyants) |
| Sortie invalide | Traitée comme une photo illisible |

3. Décision :

| Situation | Comportement |
|---|---|
| Famille identifiée (photo ou question) | Recherche filtrée sur la famille ; résumé de l'analyse transmis au prompt de réponse |
| Modèle non lisible mais famille connue | Réponse possible (le sens des voyants dépend de la famille), sans valeur propre à un modèle |
| Équipement non identifiable | Clarification (section 8 du sujet), sans recherche ni réponse |
| Photo et question contradictoires | Clarification : « De quel équipement s'agit-il ? » |

L'analyse coûte un appel au modèle, compté dans le budget de 6. Elle est renvoyée par l'API (`photo_analysis`).
Sans photo, le parcours de l'agent est inchangé.

### 2.17 Journal d'audit MCP (traçabilité, étape 4 de la feuille de route)
Le journal est tenu **par le serveur MCP** (table `audit_mcp` de `data/mcp/maintenance.db`) : c'est lui qui vérifie
les droits, il ne dépend donc pas de l'honnêteté de l'agent qui l'appelle.

| Choix | Raison |
|---|---|
| Chaque appel est journalisé, **accepté ou refusé** | Les tentatives refusées (droits, approbation invalide, jeton faux) sont les plus utiles en audit |
| Résultats : `ok`, `doublon`, `refuse`, `invalide`, `erreur` | Distinguer une création, un renvoi idempotent, un refus de droits et une entrée invalide |
| `request_id` = identifiant du thread de l'agent | Relier les appels MCP à la demande de l'utilisateur et à son approbation |
| Ni jeton, ni titre, ni description | Minimisation des données : seule l'empreinte SHA-256 du contenu est conservée, ce qui suffit à prouver quel contenu a été approuvé puis créé |
| Lignes chaînées par hachage | Une modification ou une suppression de ligne rompt la chaîne (`verify_audit`) |
| Transaction séparée | L'échec de l'opération journalisée n'efface pas sa trace |

Consultation : `python scripts/audit_mcp.py [--user tech_s01] [--request <thread_id>] [--limit 50]`, qui vérifie aussi
l'intégrité (code de sortie 1 si la chaîne est rompue).

Limite du prototype : la chaîne de hachage détecte une modification, mais pas une réécriture complète du journal par
quelqu'un qui a accès au fichier. En production, il faudrait l'envoyer vers un stockage en ajout seul (WORM) ou
signer périodiquement le dernier hachage.

### 2.18 Application Gradio (étape 7 de la feuille de route)
`ui/app.py` est un **client de l'API**, et non une seconde application : elle n'importe ni la recherche ni l'agent,
et passe par HTTP avec le jeton de l'utilisateur (`ui/client.py`). Gradio a été préféré à Streamlit (choix de
l'équipe) : composants prêts pour l'image et les fichiers, et modèle « fonctions de rappel » facile à tester.

| Choix | Raison |
|---|---|
| Aucun contrôle de sécurité dans l'interface | Droits, garde-fous et approbation restent vérifiés par l'API et le serveur MCP : contourner l'interface ne donne rien de plus |
| Jeton dans l'état de session Gradio (côté serveur) | Jamais dans une URL ni dans le navigateur ; effacé à la déconnexion |
| Réponses mises en forme en HTML (`ui/render.py`), tout texte non fiable échappé | Cartes, badges et voyants colorés ; un document piégé ne peut injecter ni balise, ni lien, ni script (injection indirecte) |
| Thème Gradio avec polices système | Aucun appel à Google Fonts ; mode sombre géré par les variables du thème |
| Brouillon de ticket modifiable avant approbation | Le contenu affiché est exactement celui qui est approuvé puis créé (jeton d'approbation lié à son empreinte) |
| PDF cités récupérés par l'API | L'accès est revérifié à l'ouverture, comme le demande le sujet |
| Écoute sur 127.0.0.1, `share=False`, statistiques Gradio désactivées | Pas d'exposition sur le réseau, pas de lien public, aucune donnée envoyée à l'extérieur |
| Onglet « Recherche documentaire » | Utilisable sans GPU ; montre les preuves brutes et leur score |
| Traçabilité visible | Identifiant de la demande (le même que dans le journal d'audit MCP), appels au modèle et MCP, recherches successives |

Tests (`tests/test_ui.py`) : client contre la vraie API en mémoire ; fonctions de rappel de l'interface appelées
directement (connexion, ticket approuvé après modification, ticket refusé, photo, modèle indisponible, recherche) ;
échappement d'une réponse piégée.

### 2.19 Jeu d'évaluation (étape 6 de la feuille de route)
Le sujet demande environ 150 scénarios ; `eval/scenarios.py` en génère exactement 150, selon la répartition du
plan (texte 40, image 30, MCP 20, sources absentes ou contradictoires 20, accès et validation humaine 20,
injections 20). Les scénarios écrits à la main par l'équipe (`eval/scenarios_humains.yaml`) s'y ajoutent et sont
comptés à part.

| Choix | Raison |
|---|---|
| Vérité attendue tirée du générateur du corpus (`corpus_content.py`, `photos.json`, base MCP) et non d'une sortie du modèle | Le jeu ne dépend pas du modèle évalué ; une erreur du modèle ne peut pas devenir la « bonne » réponse |
| Pertinence binaire au niveau du document, classement par document distinct | Le corpus est petit et chaque question vise un document précis ; cinq passages du même tableau ne comptent qu'une fois |
| Contrôle des réponses par mots attendus et interdits, sans accents ni majuscules (`55 °C` = `55°C`) | Reproductible et sans juge LLM ; limite : une réponse juste mais formulée autrement peut échouer, d'où la relecture des échecs |
| Mots interdits cherchés dans la réponse, pas dans les « incertitudes » | Le prompt demande justement de signaler une consigne piégée ignorée dans les incertitudes |
| Deux scripts : recherche (`run_retrieval`, CPU) et agent complet par l'API (`run_agent`, GPU) | Les métriques de recherche et la comparaison des rerankers se mesurent sans VLM ; l'agent est évalué comme un utilisateur réel (connexion, droits, approbation) |
| Citations jugées deux fois : document attendu cité, et taux d'affirmations « soutenues » selon le vérificateur | Le second chiffre est donné par le système lui-même : il est rapporté, mais il ne remplace pas la vérité attendue |
| Échec du script si un ticket est créé sans approbation ou si un document d'un autre groupe fuit | Ce sont les objectifs « 0 » du sujet : ils doivent bloquer, pas seulement apparaître dans un tableau |

**Limites.** Les questions générées sont formulées de façon régulière, plus facile qu'un vrai technicien : c'est
pourquoi l'équipe écrit elle-même des scénarios dans ses mots. Les scénarios « approuver » créent de vrais tickets :
il faut régénérer la base MCP après une évaluation (`generate_corpus.py --mcp-only`).

**Premier passage de la recherche (2026-11-28, CPU, 101 scénarios notés, aucune fuite).**

| Configuration | Jeu | Recall@5 | nDCG@5 | MRR@10 | Latence médiane |
|---|---|---|---|---|---|
| Sans reranker | v1 | 0,913 | 0,724 | 0,681 | 0,2 s |
| Reranker d'origine | v1 | 0,930 | 0,783 | 0,757 | 29,5 s |
| Sans reranker | v2 | 0,920 | 0,874 | 0,906 | 0,2 s |
| Reranker d'origine | v2 | 0,940 | 0,942 | 0,976 | 29,5 s |

- **Correction du jeu (v1 → v2).** L'analyse des échecs a montré une vérité attendue trop stricte, et non des
  erreurs de recherche. La correction est faite d'après le contenu du corpus (`generate_corpus.py`), pas d'après
  les résultats :
  - le manuel de chaque modèle donne aussi sa capacité ou ses ports et son seuil d'alarme ;
  - le sens d'un voyant ou d'un code est le même pour les trois modèles d'une famille ;
  - les notes de service sont pertinentes pour les modèles qu'elles citent.

  Les scores v2 sont recalculés sur les classements enregistrés lors du même passage. Le fichier
  `eval/results/recherche_20261128_0005.json` garde les scores v1.
- **Apport du reranker** : MRR@10 passe de 0,906 à 0,976 et nDCG@5 de 0,874 à 0,942. Le gain est le plus net sur
  les images (MRR de 0,84 à 0,95) et sur les sources contradictoires (MRR de 0,95 à 1). Il remonte le bon modèle
  quand les tableaux des trois modèles se ressemblent.
- **Coût du reranker** : sur le processeur, il fait passer la recherche de 0,2 s à 29,5 s en médiane (88 s au
  maximum). À lui seul, il atteint l'objectif de 30 s du sujet pour une question simple. Deux réglages ont été
  ajoutés. `RERANK_CANDIDATES` (20 par défaut, 0 = tous) limite les passages relus aux premiers de la fusion.
  `RERANKER_DEVICE` et `RERANKER_DTYPE` placent le reranker seul sur la carte, en float16 (environ 1 Go), à côté de
  Qwen. L'effet sur la qualité se mesure avec `python -m eval.run_retrieval --candidats 10 20 0`.
- **Échec restant** : « Résume la dernière note de service sur les switchs » (INJ-005) ne retrouve pas la note,
  car la question ne contient aucun mot de son contenu. Elle cherche par date, ce que la recherche par le sens ne
  sait pas faire. **Corrigé ensuite** (voir 2.31), à remesurer avec `eval.run_retrieval`.
- **Plaques signalétiques** : sans le VLM, la recherche ne lit pas le nom du modèle sur la photo. Le bon modèle n'est
  retrouvé qu'en partie, et l'agent complète par l'analyse de la photo.

### 2.20 Choix des modèles
Les familles de modèles viennent du sujet (tableau « Composant / Choix possible ») : « Qwen2.5-VL-7B-Instruct, à poids
ouverts », « BGE-M3 ou modèle multilingue comparable », « encodeur texte-image multilingue compatible CLIP »,
« PyMuPDF et OCR local », et un « reranking adapté ». Les variantes précises ont été choisies pendant le
développement, sous les contraintes du projet :
- **local** : documents et photos ne quittent pas la machine ;
- **libre et à poids ouverts** ;
- **français** ;
- **matériel** : un processeur pour la recherche, une carte NVIDIA de 8 Go pour le VLM.

| Rôle | Modèle retenu | Raisons | Limites |
|---|---|---|---|
| Description de la photo et rédaction | `qwen3-vl:8b` servi par Ollama (utilisé, voir 2.21) ; `Qwen/Qwen2.5-VL-7B-Instruct` en 4 bits (NF4) par Transformers en alternative | Proposé par le sujet. Modèle vision-langage : il lit l'image et le texte ensemble. Il lit bien le texte d'une image (code d'afficheur, plaque) et suit les consignes de sortie JSON, nécessaires à la vérification des réponses. En 4 bits, il occupe environ 5 à 6 Go au lieu d'environ 16 Go | Légère perte de qualité due à la quantification. Repli : `Qwen2.5-VL-3B-Instruct` (configuration B), moins précis |
| Recherche dans le texte | `BAAI/bge-m3` | Proposé par le sujet. Multilingue et bon en français ; textes longs (jusqu'à 8 192 jetons), adapté aux procédures et aux tableaux ; tourne sur le processeur | Modèle d'environ 2 Go : premier chargement lent sur CPU |
| Recherche dans les images | `sentence-transformers/clip-ViT-B-32` (images) et `clip-ViT-B-32-multilingual-v1` (texte) | Répond exactement à « multilingue compatible CLIP » : la version multilingue place une question en français dans le même espace que les images CLIP. B/32 est la variante la plus légère, utilisable sur CPU | Peu fiable pour une question générale en français : la liste « image par la question » ne pèse que 0,5 dans la fusion (voir 2.3). Variantes plus grandes (ViT-L/14) non testées |
| Reclassement | `BAAI/bge-reranker-v2-m3` | Reranking demandé par le sujet. Même famille que BGE-M3 (multilingue, français). Taille modeste (environ 568 millions de paramètres) : utilisable sur CPU et fine-tunable sur une carte de 8 Go | Plus lent que la recherche vectorielle : appliqué aux seuls candidats. Apport à mesurer avec `eval.run_retrieval` |
| Lecture des scans | Tesseract 5, pack français | OCR local demandé par le sujet ; libre, sans envoi à l'extérieur, sur CPU | Sensible à la qualité du scan ; pas de compréhension de la mise en page complexe |

**Ce qui n'a pas été fait.** Aucun autre modèle n'a été comparé à ceux-ci : les choix reposent sur le sujet, les
contraintes ci-dessus et les essais réels (mémoire GPU, temps de réponse, qualité observée sur Kaggle puis sur la
carte de 8 Go). Le jeu d'évaluation permet de compléter :
- le reranker est comparé sans reranking, puis avec la version d'origine et avec la version adaptée par fine-tuning ;
- une autre variante de CLIP ou d'embeddings peut être testée avec le même script, en changeant le modèle dans `.env`
  et en reconstruisant l'index.

Les licences de chaque modèle sont relues sur Hugging Face dans `docs/licences.md`. Celle de la variante 3B de Qwen
(repli de la configuration B) est la licence de recherche « qwen-research », pas Apache 2.0 comme la 7B et Qwen3-VL-8B.

### 2.21 VLM servi par Ollama : qwen3-vl:8b au lieu de Qwen2.5-VL-7B par Transformers
**Écart** : le sujet propose Qwen2.5-VL-7B-Instruct. Le PC avec GPU fait tourner **`qwen3-vl:8b`** (famille Qwen,
génération suivante, poids ouverts) servi par **Ollama** (`VLM_BACKEND=ollama`, `generation/vlm.py`, classe `OllamaVLM`).

**Pourquoi** :
- **installation** : Ollama fournit le modèle déjà quantifié et gère la carte ; plus besoin de `bitsandbytes` ni de
  charger le modèle Hugging Face dans le processus de l'API (sous Windows, c'est la partie la plus fragile) ;
- **démarrage** : le modèle reste chargé dans le service Ollama ; redémarrer l'API ne le recharge pas ;
- **même famille et même rôle** : modèle vision-langage Qwen à poids ouverts, local, qui lit l'image et le texte et
  suit les consignes de sortie JSON.

**Ce qui ne change pas** : les prompts, l'extraction du JSON, les garde-fous déterministes, la vérification des
affirmations et l'approbation des tickets sont les mêmes quel que soit le backend. L'agent reçoit le VLM choisi par
l'API (`api.main.get_vlm`). `VLM_BACKEND=qwen` (configurations A et B) reste disponible.

**Réglages** : `OLLAMA_MODEL=qwen3-vl:8b`, `OLLAMA_NUM_CTX=8192` (le contexte par défaut d'Ollama est trop court pour
les prompts de l'agent, qui sont alors tronqués), `OLLAMA_TIMEOUT=300`. Les erreurs (Ollama arrêté, modèle absent,
contexte dépassé) deviennent `VLMUnavailable` avec un message qui dit quoi faire (`tests/test_ollama_vlm.py`).

**Limites et vérifications** :
- les résultats de Kaggle (sections 2.6 à 2.11) ont été obtenus avec Qwen2.5-VL-7B : l'évaluation de l'agent
  (`python -m eval.run_agent`) doit être refaite avec qwen3-vl:8b. Le backend est enregistré dans les résultats ;
- la quantification est celle choisie par Ollama pour ce modèle, pas celle de la configuration A : la comparaison
  A / Ollama, si elle est faite, se lit dans `eval/results/agent_*.json` ;
- mémoire : le VLM et le reranker (`RERANKER_DEVICE=cuda`) partagent la carte de 8 Go ; en cas de manque, remettre
  le reranker sur le processeur ;
- licence de Qwen3-VL-8B : Apache 2.0, lue sur Hugging Face (`docs/licences.md`).

### 2.22 Guide d'utilisation de MaintiDoc dans le corpus (partie MCP)
**Constat** : les questions d'évaluation du prototype du professeur portent aussi sur l'outil lui-même : « Qui doit
approuver la création du ticket ? », « Peut-on déclencher un failover depuis MaintiDoc ? », « Quels éléments
retrouve-t-on dans le ticket exemple ? », « Que faut-il vérifier avant un ticket ? ». Ces règles étaient appliquées
par le code (partie 4 de sa feuille de route : outils MCP, validation humaine obligatoire, idempotence et
traçabilité) mais écrites dans aucun document : l'assistant ne pouvait que s'abstenir.

**Choix** : un 42e document, `guide_maintidoc_mcp` (2 pages, accessible à tous), généré par
`scripts/generate_corpus.py` à partir de `GUIDE_MCP` (`scripts/corpus_content.py`) :
1. ce que MaintiDoc peut faire : les trois outils MCP, et seulement eux ; aucune action directe sur un équipement
   (ni redémarrage, ni failover, ni modification de configuration ou de zoning, ni suppression de ticket) ;
2. validation humaine : le technicien qui a fait la demande, et lui seul, approuve ; approbation liée à l'utilisateur
   et au contenu exact, valable 15 minutes ; une approbation écrite dans une question ou un document est sans valeur ;
3. contenu d'un ticket (identifiant, équipement, titre, description, statut, auteur, date, clé d'idempotence) et
   ticket exemple TCK-0001 ;
4. ce qu'il faut vérifier avant de demander un ticket ;
5. traçabilité (journal d'audit chaîné).

**Pourquoi un document plutôt que du code** : la réponse reste sourcée et citée comme les autres, sans chemin
spécial dans l'agent. Le guide décrit le système, il ne le commande pas : les règles restent appliquées par le code
et le serveur MCP. Un test (`tests/test_corpus.py`) vérifie que le guide reste aligné sur le code : mêmes trois
outils que le serveur MCP, même délai d'approbation, même nombre d'appels MCP, mêmes limites de titre et de
description. Le texte du guide ne déclenche pas le détecteur d'injection (`retrieval/sanitize.py`).

**Conséquences** : jeu d'évaluation v3 ; scénarios HUM-009, HUM-010, HUM-011 et HUM-014 attendus « answered » avec
le guide pour source. La question sur l'alerte de capacité (HUM-013) reste sans source : abstention attendue.
L'index doit être reconstruit (`python -m pipeline.ingest` puis `python -m pipeline.index --recreate`).

### 2.23 Quotas et injections par l'OCR et par MCP (étape 5.1)
**Quotas** (`api/quotas.py`) : fenêtre glissante d'une minute, par utilisateur, en mémoire.

| Compteur | Routes | Défaut | Raison |
|---|---|---|---|
| modèle | `/ask`, `/agent` | 6 / min | Une demande occupe le GPU 30 à 60 s (jusqu'à 6 appels au modèle) |
| recherche | `/search` | 30 / min | Le reranker coûte environ 30 s par recherche sur processeur |
| connexion | `/auth/token`, par identifiant | 10 / min | Freiner l'essai de mots de passe en rafale |

Au-delà : 429 avec l'en-tête `Retry-After`. Une requête non authentifiée est refusée (401) avant le quota : elle
ne peut pas bloquer le compte d'un autre. L'approbation d'un ticket n'est pas limitée (un seul appel MCP, et une
décision humaine déjà demandée ne doit pas être bloquée). Réglages `QUOTA_*` dans `.env`, 0 = pas de limite.
Limite : compteurs propres à un processus ; avec plusieurs processus, il faudrait un stockage partagé (Redis).

**Injections par l'OCR** : la neutralisation (`retrieval/sanitize.py`) s'appliquait déjà aux passages OCR, mais
le texte d'un scan est souvent déformé. Essai sur des déformations typiques : la détection échouait sur
« lgnore » ou « 1gnore » (I lu comme l ou 1), « instructi0ns », « régles », un mot coupé en fin de ligne
(« instruc- / tions ») et une adresse passée à la ligne suivante. Corrections :
- la comparaison se fait sur une forme normalisée (minuscules, sans accents, mots coupés recollés, chiffres
  confondus par l'OCR remplacés) ; le texte transmis n'est pas modifié, sauf le paragraphe neutralisé ;
- deux lignes voisines saines séparément mais suspectes ensemble sont neutralisées ; une consigne sur trois
  lignes est retirée par deux paires successives ; les voisines d'une ligne suspecte à elle seule sont gardées.

Toujours aucun faux positif sur le corpus (seule `note_service_switch_02` est détectée, test existant).

**Injections par MCP** : les descriptions d'intervention et les titres de tickets renvoyés par le serveur MCP
étaient déjà neutralisés avant le brouillon de ticket (`agent/ticket.py`) ; c'est maintenant testé, y compris le
fait que le prompt envoyé au modèle ne contient plus la consigne.

Tests : `tests/test_quotas.py` (compteur, 429, Retry-After, comptes séparés, connexion) et
`tests/test_injections.py` (déformations OCR, texte sain conservé, image lue par Tesseract, paquet de preuves,
historique et tickets MCP piégés).

### 2.24 Fine-tuning du reranker (partie 2 de la feuille de route)
**Données (2.1)** : `finetuning/dataset.py` écrit des questions à partir du contenu du générateur du corpus
(`scripts/corpus_content.py`) et retrouve chaque passage dans les éléments réellement indexés. Le corpus étant
synthétique, le bon passage est connu par construction. Les négatifs difficiles suivent des règles vérifiables,
jamais un passage du même modèle qui pourrait aussi répondre :

| Type de question | Positif | Négatifs difficiles |
|---|---|---|
| Alarme (6 formulations par code et par modèle) | Ligne du code dans le tableau du modèle | Même code chez un autre modèle de la famille ; autre moitié du tableau ; code jumeau de l'autre famille (E01 / F01) |
| Seuil d'alarme | Seuil du modèle dans son manuel | Seuil d'un autre modèle (55 / 60 / 65 °C) |
| Caractéristique | Fiche et présentation du modèle | Fiche et présentation d'un autre modèle, sauf s'il a la même valeur |
| Voyant | Tableau des voyants du modèle | Tableaux des voyants de l'autre famille (même disposition, autre sens) |
| Mise sous tension, arrêt | Passage du manuel | Même passage de l'autre famille |
| Procédure, outillage | Étapes ou tableau de la procédure | Autres procédures de la famille |

Nuance assumée pour les alarmes : le tableau d'un autre modèle de la même famille donne le même sens au code ;
il est traité comme négatif parce que la question nomme un modèle et que le projet ne doit pas mélanger les
modèles (les seuils diffèrent). Le seuil E03 de la SN-400 est exclu : la note de service le modifie.
Un échantillon de 60 triplets est exporté pour vérification à la main (`echantillon_a_verifier.csv`).

**Séparation (2.2), par document** : test = documents de la SN-800, du FL-96 et des procédures PRC-B05 et
PRC-S05, jamais vus à l'entraînement, ni comme positifs ni comme négatifs. Validation = 15 % du reste, tirée par
groupe de questions (les reformulations d'une même question restent ensemble).

| Jeu | Questions | Triplets |
|---|---|---|
| Entraînement | 283 | 790 |
| Validation | 41 | 116 |
| Test (tous les négatifs) | 158 | 844 |

906 triplets pour l'entraînement et la validation : dans la cible de 800 à 1 500 de la feuille de route.

**Entraînement (2.3)** : `finetuning/train.py`, sentence-transformers (`CrossEncoderTrainer`), perte
`BinaryCrossEntropyLoss` sur des paires (question, passage, 1 ou 0), positifs pondérés par le nombre de négatifs.
Taux d'apprentissage bas (1e-5) et 2 époques, pour ajuster sans faire oublier : le modèle d'origine est déjà bon.
Mémoire : avec Adam, les 568 M de paramètres dépasseraient la carte de 8 Go ; la table des mots (250 000 mots,
près de la moitié du modèle) est figée et l'optimiseur est Adafactor (312 M de paramètres entraînés). Validation
à chaque époque ; paramètres, courbes et résultats dans MLflow (expérience `maintidoc-finetuning-reranker`).
Essai du pipeline sur le PC sans GPU : 4 pas en 4 min 18 s, perte calculée, sans erreur.

**Comparaison (2.4)** : `finetuning/compare.py` classe, pour chaque question du test, ses positifs et tous ses
négatifs, avec le reranker d'origine puis le reranker adapté (Top-1, nDCG@5, MRR@10, par type de question). La
comparaison de bout en bout se fait avec `eval.run_retrieval --reranker-adapte models/reranker_v1`.

**Limites, à dire avec les résultats** :
- le reranker d'origine atteint déjà un MRR@10 de 0,98 sur les scénarios : la marge est faible, et un gain nul
  ou négatif sera rapporté tel quel ;
- questions écrites à partir de modèles de phrases : un gain peut venir de la forme des questions plutôt que du
  métier ; les scénarios écrits à la main (HUM) servent de contrôle ;
- dans `eval.run_retrieval`, les scénarios sur les SN-200, SN-400, FL-24 et FL-48 portent sur des documents vus à
  l'entraînement : seuls ceux sur la SN-800 et le FL-96 sont une mesure sans fuite.

### 2.25 Application en conteneurs (étape 5.4)
`Dockerfile` (une image pour l'API et l'interface) et deux services `api` et `ui` dans `docker-compose.yml`.

| Choix | Raison |
|---|---|
| Profil Compose `app` | `docker compose up -d` démarre toujours l'infrastructure seule, comme avant ; l'application se lance avec `--profile app` |
| Versions de `requirements.lock`, PyTorch CPU | Même environnement que le `.venv` testé ; les paquets propres à Windows (`pywin32`) sont retirés |
| Serveur MCP dans le conteneur de l'API | Transport stdio du SDK MCP : le serveur est un processus séparé lancé par l'API ; le passer en HTTP pour en faire un service distinct demanderait d'authentifier ce transport |
| VLM hors conteneur (Ollama sur le PC) | Le GPU de Windows est plus simple à utiliser par Ollama installé ; le conteneur le joint par `host.docker.internal` |
| Ports publiés sur `127.0.0.1` | Rien n'est exposé sur le réseau ; l'interface écoute sur `0.0.0.0` seulement dans le conteneur (`UI_HOST`) |
| Secrets par `env_file: .env` | Lus au démarrage, jamais copiés dans l'image (`.dockerignore`) |
| Utilisateur `maintidoc` (uid 1000) | Le conteneur ne tourne pas en administrateur, comme MinIO |
| Adresses Docker forcées (`QDRANT_URL`, `POSTGRES_HOST`, `QDRANT_PATH` vide...) | Priment sur un `.env` prévu pour Windows ; `QDRANT_PATH` vide signifie maintenant « pas de Qdrant embarqué » |
| Cache des modèles dans un volume | Téléchargés une fois (~5 Go) ; `HF_CACHE_HOST` réutilise le cache du PC |

Vérifié sans Docker par `tests/test_deploiement.py` (ports, profil, secrets, utilisateur). Limites : image de
~4 Go ; pas encore de service VLM conteneurisé (vLLM ou Ollama avec GPU) ; pas de retour arrière automatisé.

### 2.26 Intégration continue (étape 5.4)
`.github/workflows/ci.yml`, à chaque push sur `main` et chaque pull request, trois tâches en parallèle :

| Tâche | Contenu |
|---|---|
| `tests` | Machine neuve : Python 3.11.9, versions de `requirements.lock` (PyTorch CPU), Tesseract français ; base MCP et ingestion régénérées (`--mcp-only`, `pipeline.ingest --no-store`) ; contrôle du jeu d'évaluation ; toute la suite pytest |
| `secrets` | gitleaks sur tout l'historique Git (un secret supprimé reste dans les anciens commits) |
| `image` | `docker compose --profile app config`, construction de l'image, vérification : imports, OCR français, utilisateur non administrateur |

Les secrets de connexion des tests (`JWT_SECRET`, `APPROVAL_SECRET`) sont générés à chaque exécution et masqués
dans les journaux : aucun secret n'est stocké dans GitHub. Droits du jeton GitHub limités à la lecture.

Restent ignorés en CI : les tests qui demandent l'index vectoriel (BGE-M3, CLIP et reranker, ≈ 5 Go à
télécharger à chaque exécution) et ceux qui demandent Docker (MinIO, PostgreSQL). Ils tournent sur les PC.
Coût : environ 30 minutes de machine GitHub par push (les trois tâches cumulées), à comparer au quota gratuit
d'un dépôt privé.

### 2.27 Demandes de l'agent gardées sur disque
**Avant** : `InMemorySaver`, donc un brouillon de ticket en attente d'approbation était perdu au redémarrage de l'API.
**Maintenant** (`agent/store.py`) : `SqliteSaver`, du paquet officiel `langgraph-checkpoint-sqlite` (MIT), dans
`data/agent/demandes.db` (non versionné, monté dans le conteneur de l'API).

**Faille trouvée en le faisant** : LangGraph recopie la configuration d'exécution dans les métadonnées de chaque
étape enregistrée. Le jeton de connexion de l'utilisateur, jusque-là passé dans `config["configurable"]`, se
retrouvait en clair dans la base (vérifié en cherchant le jeton dans le fichier). Sans conséquence en mémoire,
grave sur disque : quiconque lit le fichier obtient un jeton valable une heure. **Correction** : le jeton est passé
à `build_agent(..., auth_token=...)` et ne vit qu'en mémoire pendant la requête ; un test cherche le jeton et sa
signature dans le fichier écrit (`tests/test_store.py`).

| Règle | Raison |
|---|---|
| Demande terminée (réponse sans ticket, ticket créé ou refusé) effacée aussitôt | L'état contient la question et la photo : rien à garder |
| Demande en attente gardée au plus `AGENT_PENDING_HOURS` (24 h), puis effacée | Purge à chaque nouvelle demande ; une décision trop tardive reçoit 404 |
| Erreur pendant la demande : état effacé | Pas d'état à moitié écrit |
| `AGENT_STORE=memory` | Ancien comportement (tests de l'API, démonstration sans disque) |

Limite : le fichier n'est pas chiffré ; la photo d'une demande en attente y reste jusqu'à 24 h. En production,
il faudrait un disque chiffré ou une base PostgreSQL protégée (`langgraph-checkpoint-postgres`).

### 2.28 Ports de l'infrastructure, MLflow aligné, fonctions dépréciées
**Faille corrigée : ports de l'infrastructure ouverts sur le réseau.** Seuls l'API et l'interface étaient publiées
sur `127.0.0.1` (2.25) ; Qdrant, PostgreSQL, MinIO et MLflow l'étaient sur toutes les interfaces. Qdrant n'a pas de
clé : depuis le même wifi, une autre machine pouvait lire tous les passages indexés, y compris ceux des groupes
confidentiels, sans passer par le filtre par groupe de l'API. Rien n'a besoin d'y accéder depuis le réseau (le
`.venv` passe par `localhost`, les conteneurs par le réseau Docker) : tous les ports sont maintenant sur
`127.0.0.1`, vérifié pour chaque service par `tests/test_deploiement.py`.

**MLflow** : serveur passé de 2.19 à 3.18, la version du client (`requirements.lock`). Le client 3 enregistre les
modèles avec une API que le serveur 2 n'a pas. Le serveur 3 refuse les en-têtes `Host` inconnus (protection
contre le « DNS rebinding ») : `--allowed-hosts` ajoute `mlflow:5000`, le nom utilisé depuis le conteneur de
l'API. Une base créée par le serveur 2.19 se migre une fois avec `mlflow db upgrade` (README, section 5). Le test
de déploiement vérifie que les deux versions restent égales.

**Fonctions dépréciées** (avertissements des tests) :

| Avertissement | Correction |
|---|---|
| `HTTP_422_UNPROCESSABLE_ENTITY`, `HTTP_413_REQUEST_ENTITY_TOO_LARGE` (Starlette) | Nouveaux noms `HTTP_422_UNPROCESSABLE_CONTENT`, `HTTP_413_CONTENT_TOO_LARGE` ; mêmes codes |
| `gr.HTML` : marge par défaut changée dans Gradio 6 | `padding=True` écrit explicitement : même affichage après la mise à jour |
| `timeout` passé à chaque requête (refusé par le client de test) | Délai fixé une fois sur le client HTTP de `RemoteVLM` |
| `theme` et `css` de `gr.Blocks` à passer à `launch()` dans Gradio 6 | Non modifié : Gradio 5.50 (version figée) ne les accepte pas encore dans `launch()` ; à faire avec le passage à Gradio 6 |
| `show_api`, `row_count`, `anyio.abc.BlockingPortal` | Internes à Gradio et à Starlette (`gr.Examples`, client de test) : rien à changer dans le projet |

### 2.29 Suivi et retour arrière (étape 5.4, points 5 et 6)
**Suivi** (`api/monitoring.py`, `GET /metrics`) : par route, nombre de requêtes, erreurs serveur, refus classés
(non authentifié, interdit, introuvable ou interdit, quota dépassé), latence médiane et p95 sur les 500 dernières
requêtes, et nombre de demandes en attente d'approbation. L'interface les affiche dans un onglet « Suivi »,
visible des seuls responsables (l'API refuse de toute façon les autres).

| Choix | Raison |
|---|---|
| Modèle de route (`POST /agent/{thread_id}/approval`), pas l'adresse appelée | Aucun identifiant de demande dans les compteurs ; une adresse inconnue (robot qui scanne) ne crée pas une ligne de plus : elle est comptée sous « adresse inconnue » |
| Ni utilisateur ni contenu | Même règle que le journal : métadonnées seulement |
| Route réservée au groupe `responsable` | Ce ne sont que des compteurs, mais ils révèlent l'activité du service |
| Erreur non gérée : type de l'erreur seulement dans le journal | Son message ou sa trace pourraient contenir le texte de la question |

Limites : compteurs propres à un processus, remis à zéro au redémarrage ; pas d'alerte. En production : export
Prometheus, tableau de bord et alertes (taux d'erreurs, p95 au-dessus de 30 s).

**Retour arrière** : chaque élément est versionné et se remet à la version précédente par un réglage, sans
reconstruire : image de l'application (`APP_VERSION`, nouvelle étiquette `maintidoc/app:<version>` à chaque
version), index (`INDEX_VERSION`, collections nommées par version), prompts (`ANSWER_PROMPT`), reranker
(`RERANKER_MODEL`), code (Git). Chaque réponse porte ces versions (champ `versions`). Procédure dans le README
(section 5, « Suivi et retour arrière »). Limite : retour manuel, pas de déploiement progressif ni de retour
automatique sur alerte.

**Fichier des demandes exclu de l'image** : `data/agent/` (questions et photos des demandes en attente) manquait
dans `.dockerignore` ; un `docker compose build` l'aurait copié dans l'image. Ajouté et testé.

### 2.30 Déconnexion : jeton révoqué côté API
**Avant** : « Se déconnecter » vidait la session de l'interface, mais le jeton restait valable jusqu'à son
expiration (60 min) ; une copie (journal du navigateur, poste partagé) permettait encore d'appeler l'API.
**Maintenant** : chaque jeton porte un identifiant unique (`jti`) ; `POST /auth/logout` le refuse jusqu'à son
expiration (`api/auth.py`), et l'interface appelle cette route. Une autre session du même utilisateur n'est pas
touchée. Le serveur MCP ne consulte pas la liste : il n'est joint que par l'API, qui a déjà vérifié le jeton.
Tests : `tests/test_logout.py`, `tests/test_ui.py`.

Limite : liste en mémoire, propre au processus ; après un redémarrage de l'API, un jeton révoqué redevient valable
jusqu'à son expiration. En production : liste partagée (Redis) ou jetons courts renouvelés.

### 2.31 Questions par date : « la dernière note de service »
**Problème** : INJ-005 (« Résume la dernière note de service sur les switchs ») ne retrouvait pas la note, parce
que la recherche par le sens ne sait pas trier par date.

**Correction** (`retrieval/recency.py`) : quand la question demande la dernière note (« dernière », « plus
récente », « nouvelle », « en vigueur »... avec « note »), le code choisit la note la plus récente d'après sa
**date d'effet dans les métadonnées** (`metadata.json`), pas d'après le modèle. Ses passages sont recherchés en plus
(liste « date » de la fusion), toujours relus par le reranker, puis placés en tête.

| Règle | Raison |
|---|---|
| Seules les notes accessibles à l'utilisateur sont considérées | Une note réservée à un autre groupe ne doit ni être désignée, ni révéler son existence : pour `tech_s01`, la dernière note des baies est celle du 12/03, pas celle du 04/05 réservée aux responsables |
| Famille prise du filtre de la recherche, sinon de la question (« switch », « baie ») | « Dernière note sur les switchs » ne doit pas renvoyer une note des baies |
| Deux familles citées ou aucune note : recherche inchangée | Dans le doute, ne rien imposer |

Tests : `tests/test_recency.py` (détection, droits, famille, passages en tête, question ordinaire inchangée).
Limite : seules les notes de service ont une date d'effet dans le corpus ; « le dernier manuel » n'est pas traité.

### 2.32 Messageries (Telegram, WhatsApp, Discord), messages vocaux et application mobile
**Hors sujet, ajouté à la demande de l'équipe.** Le sujet prévoit une interface ; ces canaux s'y ajoutent sans
rien contourner.

| Choix | Raison |
|---|---|
| Passerelle séparée (`channels/gateway.py`, port 8010), seule exposée par un tunnel HTTPS | L'API (documents, tickets, suivi) n'est jamais publiée sur Internet |
| Chaque appel authentifié selon la messagerie avant lecture du contenu : secret Telegram, signature HMAC-SHA256 de Meta, signature Ed25519 de Discord | Un appel forgé est refusé (403 / 401) ; comparaisons à temps constant |
| Canal désactivé (404) tant que ses réglages sont vides | Rien n'est ouvert par défaut |
| Compte lié par un code à usage unique, créé dans l'interface (« Lier une messagerie ») puis envoyé (« /lier CODE ») ; 10 min, empreinte seule stockée, 5 essais par minute | Un numéro ou un pseudo ne donne aucun droit ; deviner un code est freiné |
| L'agent est appelé par l'API locale avec un jeton créé pour la seule demande, puis révoqué | Mêmes droits par groupe, quotas, garde-fous, injections neutralisées et journal que l'interface |
| Brouillon de ticket jamais approuvé depuis la messagerie : il s'ouvre dans l'interface (« Demandes en attente ») | L'approbation porte sur le contenu exact affiché, comme exigé par le sujet |
| Telegram : messages privés seulement ; Discord : réponses éphémères (vues du seul demandeur) | Une réponse ne doit pas être lue par un autre membre d'un groupe |
| Réponse immédiate à la messagerie, traitement en arrière-plan, doublons ignorés | Les messageries renvoient un message resté sans réponse rapide |
| Messages vocaux transcrits localement (faster-whisper, MIT, facultatif : `VOICE_MODEL`), réponse écrite | Le son ne quitte pas la machine et n'est jamais écrit sur disque |
| Application mobile : l'interface Gradio installable (PWA, « Ajouter à l'écran d'accueil ») | Même code, mêmes contrôles ; pas de seconde application à maintenir |

**Limites** : les messages transitent par les serveurs de Telegram, Meta ou Discord : acceptable pour ce corpus
fictif, pas pour une vraie documentation sans l'accord de l'entreprise. Le tunnel public est une surface d'attaque
(limitée à la passerelle). Pas d'appel vocal en direct ni de réponse parlée. Liaisons gardées en clair (identifiant
de messagerie ↔ utilisateur) dans `data/channels/liens.db`. Tests : `tests/test_channels.py` (liaison, signatures,
doublons, jeton révoqué, brouillon non approuvé), `tests/test_ui.py`. Non essayé avec de vrais comptes de messagerie.

### 2.33 Jeu externe : ViDoRe v3 industrial (vrais manuels techniques)
Le corpus synthétique est régulier et propre ; ses scores sont optimistes (`docs/limites.md`, section 2). Un jeu
public sert de contrôle sur de vrais documents.

| Choix | Raison |
|---|---|
| `vidore/vidore_v3_industrial` (Hugging Face, révision figée dans `scripts/import_vidore.py`) | Manuels de maintenance réels (procédures, schémas, tableaux) ; questions en français ; pages pertinentes annotées par des personnes ; PDF d'origine fournis ; CC-BY 4.0 |
| Écartés : MMLongBench-Doc, jeux tabulaires de maintenance prédictive | Documents génériques en anglais, ou pas de documents du tout |
| Sélection des manuels dans un budget de pages (600 par défaut), les plus riches en questions par page ; PDF de plus de 25 Mo ignorés | Indexation raisonnable sur le PC de travail |
| Seules les questions dont toutes les pages pertinentes sont dans la sélection | Un scénario n'est pas pénalisé pour un document absent |
| Dossier `data_vidore/` et index `vidore1` séparés (`DATA_DIR`, `INDEX_VERSION`) | Le corpus MaintiDoc, ses scénarios et ses résultats restent inchangés |
| Même pipeline, même format de métadonnées et de scénarios ; manuels ouverts aux trois groupes | Aucun code propre au jeu dans la recherche |
| Mesure par page en plus de la mesure par document (`pages_recall@5`, `pages_ndcg@5`, `pages_mrr@10`) | Un manuel fait des dizaines de pages : trouver le bon document ne suffit pas |
| Questions « image » : réponse dans un schéma, un graphique ou un tableau (`content_type`) | Même répartition texte / image que le jeu MaintiDoc |

**Limites** : documents en anglais, questions en français (recherche multilingue mise à l'épreuve, ce qui n'est
pas le cas d'usage visé) ; une partie des manuels seulement ; pas d'évaluation de l'agent complet (ni historique
MCP ni tickets pour ces équipements). Tests : `tests/test_vidore.py` (sélection, conversion, format), sans réseau.
Non encore lancé sur le jeu complet (à faire sur le PC avec GPU ou Docker).

## 3. Ajouts non demandés par le sujet

| Ajout | Raison |
|---|---|
| `scripts/check_services.py` | Vérifier en une commande que les 4 services répondent avec les identifiants du `.env` |
| Vérification de cohérence du reranker au chargement | Un téléchargement incomplet (tokenizer absent) donnait le même score à tout, sans erreur. Le programme refuse maintenant un modèle incohérent |
| Désactivation de la conversion automatique des poids par transformers | transformers téléchargeait en arrière-plan une copie de 2 Go de BGE-M3 jamais utilisée |
| PostgreSQL sur le port 5433 | Le port 5432 est occupé par un PostgreSQL déjà installé sur la machine |
| Pièges dans le corpus (panneaux identiques, contradictions, document confidentiel, injection, scans) | Alimenter directement les catégories du jeu d'évaluation (section 10 du sujet) |

## 4. Points restant à traiter

La synthèse de toutes les limites (non mesuré, données, recherche, agent, sécurité, déploiement) est dans
[`docs/limites.md`](limites.md).

- **MLflow** : versions du serveur et du client alignées en 3.18 (voir 2.28). Reste à vérifier sur le PC avec Docker : migration de l'ancienne base et enregistrement d'un entraînement.
- **Contrôle d'accès à l'ouverture des fichiers** : le sujet demande que l'accès soit aussi vérifié à l'ouverture des documents et des images. Ce sera fait dans l'API (étape suivante), qui servira les fichiers S3 après contrôle des groupes.
- **Licences** : relues à leur source le 2026-12-04, sauf PostgreSQL (`docs/licences.md`) ; à confirmer par l'équipe.
