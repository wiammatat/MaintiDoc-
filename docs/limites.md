# Limites de MaintiDoc

Fiche de synthèse : ce que le prototype ne fait pas, ou fait mal, et ce qu'il faudrait pour un usage réel.
Chaque ligne renvoie à la section de `docs/choix_techniques.md` qui la détaille. Les limites corrigées en cours
de projet sont listées à la fin, avec la façon dont elles ont été trouvées.

## 1. Ce qui n'est pas encore mesuré

À dire en premier : ces chiffres manquent, et les conclusions qui en dépendent restent à confirmer.

| Point | État | Commande pour le mesurer |
|---|---|---|
| Agent complet (réponse, citations, tickets) avec `qwen3-vl:8b` | Non mesuré : les résultats de génération datent de Qwen2.5-VL-7B sur Kaggle (2.21) | `python -m eval.run_agent` (PC avec GPU) |
| Reranker fine-tuné | Données prêtes, pipeline essayé sur CPU (4 pas), entraînement complet non fait (2.24) | `python -m finetuning.train --mlflow` puis `finetuning.compare` |
| Échantillon de 60 triplets d'entraînement | Pas encore relu à la main (colonne `valide` vide) | `finetuning/data/echantillon_a_verifier.csv` |
| Scénarios écrits par l'équipe | 14 (HUM-001 à 014), contre 150 générés | Ajouter des questions dans `eval/scenarios_humains.yaml` |
| Effet du nombre de candidats du reranker sur la qualité | Non mesuré (20 par défaut) | `python -m eval.run_retrieval --candidats 10 20 0` |

## 2. Données et évaluation

| Limite | Effet | Ce qui la contient | En production |
|---|---|---|---|
| Corpus synthétique (42 PDF, 2 familles SAN) | Documents réguliers et propres ; les scores sont meilleurs que sur une vraie documentation | Pièges ajoutés volontairement : panneaux identiques, contradictions, scans, injection | Évaluer sur un échantillon de vrais documents |
| Questions générées par modèles de phrases (2.19) | Formulation plus facile que celle d'un technicien | Scénarios HUM écrits à la main, comptés à part | Collecter de vraies questions d'utilisateurs |
| Réponses jugées par mots attendus et interdits | Une réponse juste mais formulée autrement échoue | Relecture des échecs à la main | Juge humain sur un échantillon |
| Vérificateur des citations = même modèle que le générateur (2.5) | Il peut valider ses propres erreurs ; seules les phrases qui citent sont vérifiées | Le taux « soutenu » est rapporté, jamais utilisé comme vérité | Second modèle ou relecture humaine |
| Fine-tuning : documents des SN-200, SN-400, FL-24, FL-48 vus à l'entraînement (2.24) | Dans `eval.run_retrieval`, leur score est optimiste | Test séparé par document (SN-800, FL-96, 2 procédures) | — |
| Jeu externe ViDoRe (2.33) : manuels en anglais, questions en français, une partie des manuels | Contrôle sur de vrais documents, mais pas dans la langue du cas d'usage | Mesure par document et par page, jeu séparé | Échantillon de la documentation de l'entreprise |
| Les scénarios « approuver » créent de vrais tickets | Base MCP modifiée après une évaluation | `generate_corpus.py --mcp-only` la régénère | Base de test séparée |

## 3. Recherche

| Limite | Effet | Ce qui la contient | En production |
|---|---|---|---|
| Reranker lent sur processeur (2.19) | 29,5 s en médiane (88 s au maximum) par recherche | `RERANK_CANDIDATES=20` ; reranker sur la carte en float16 (moins d'1 s) | GPU dédié à la recherche |
| Date prise en compte pour les notes de service seulement (2.31) | « le dernier manuel » ou « la procédure en vigueur » ne sont pas triés par date | La dernière note accessible est choisie d'après sa date d'effet | Date et version sur tous les documents, filtres sur les métadonnées |
| CLIP ViT-B/32, question en français → image (2.20) | Peu fiable pour une question générale | Poids 0,5 dans la fusion | Tester ViT-L/14 ou un modèle multilingue plus grand |
| Poids de la fusion RRF fixé sur peu d'exemples (2.3) | Peut ne pas être optimal | Vérifié ensuite sur le jeu d'évaluation | Ajuster sur de vraies questions |
| Plaque signalétique sur la photo | Sans le VLM, la recherche ne lit pas le modèle écrit sur la photo | L'agent analyse la photo avant de chercher (2.16) | — |
| OCR Tesseract | Sensible à la qualité du scan, pas de mise en page complexe | Normalisation des erreurs d'OCR pour les injections (2.23) | — |

## 4. Agent et génération

| Limite | Effet | Ce qui la contient | En production |
|---|---|---|---|
| Matériel : une carte de 8 Go (2.14) | VLM quantifié ; VLM et reranker se partagent la carte | Repli : reranker sur le processeur | GPU de 24 Go prévu par le sujet |
| Au plus 2 images par question, ~300 000 pixels (2.6) | Détails fins d'une grande photo perdus | La photo de l'utilisateur garde une résolution plus élevée | — |
| Détection d'une demande de ticket par règles (2.13) | « BAIE-SN400-002 ticket » (sans verbe) n'est pas reconnu | Dans le doute, l'agent répond sans proposer de ticket (le cas sûr) | Classifieur d'intention évalué |
| Historique MCP non injecté dans la réponse documentaire | La réponse ne tient pas compte des interventions passées | L'historique est renvoyé à côté et alimente le brouillon | — |
| Neutralisation des injections par motifs (2.23) | Une formulation nouvelle peut passer | Le ticket exige toujours une approbation humaine ; le modèle n'a aucun outil d'écriture sans elle | Revue régulière des motifs, tests d'attaque |

## 5. Sécurité et exploitation

| Limite | Effet | Ce qui la contient | En production |
|---|---|---|---|
| Fichier des demandes en attente non chiffré (2.27) | La question et la photo d'une demande en attente restent jusqu'à 24 h sur disque | Effacement dès la fin de la demande ; jeton jamais écrit (testé) | Disque chiffré ou PostgreSQL protégé |
| Journal d'audit MCP chaîné par hachage (2.17) | Une modification est détectée, pas une réécriture complète du fichier | `scripts/audit_mcp.py` vérifie la chaîne | Stockage en ajout seul (WORM) ou signature du dernier hachage |
| Quotas en mémoire d'un processus (2.23) | Avec plusieurs processus, chacun compte à part ; remis à zéro au redémarrage | Un seul processus dans le prototype | Compteur partagé (Redis) |
| Révocation des jetons en mémoire (2.30) | Après un redémarrage de l'API, un jeton révoqué redevient valable jusqu'à son expiration | Jeton révoqué à la déconnexion ; durée de 60 min | Liste partagée (Redis) ou jetons courts renouvelés |
| Pas de HTTPS | Le trafic n'est pas chiffré | Ports publiés sur `127.0.0.1` seulement (2.25) | Proxy inverse avec TLS |
| Utilisateurs fictifs dans un fichier | Pas d'annuaire d'entreprise | Mots de passe hachés (PBKDF2), groupes relus à chaque requête | SSO / annuaire (LDAP, OIDC) |
| Messageries (2.32) : messages traités par Telegram, Meta ou Discord | Une vraie documentation sortirait de l'entreprise | Corpus fictif ; passerelle seule exposée ; comptes liés par code ; approbation dans l'interface | Accord de l'entreprise, ou messagerie hébergée en interne |
| Messageries non essayées avec de vrais comptes | Réglages de Meta ou Discord à valider en conditions réelles | Signatures et formats testés avec des appels simulés | Essai sur un numéro de test Meta et un bot Telegram |

## 6. Déploiement et dépendances

| Limite | Effet | Ce qui la contient | En production |
|---|---|---|---|
| VLM hors conteneur (Ollama sur le PC) (2.25) | Le déploiement n'est pas entièrement reproductible | `OLLAMA_URL` configurable | Service VLM conteneurisé avec GPU (vLLM) |
| Image Docker d'environ 4 Go, retour arrière manuel (2.29) | Mise à jour lente ; pas de retour automatique sur alerte | Une image par version (`APP_VERSION`), index, prompts et reranker versionnés | Registre d'images, déploiement progressif |
| Suivi en mémoire, sans alerte (2.29) | Compteurs perdus au redémarrage ; personne n'est prévenu d'une panne | `GET /metrics` pour les responsables | Prometheus, tableau de bord, alertes |
| CI sans index ni Docker (2.26) | Les tests de recherche réelle et de stockage ne tournent que sur les PC | 17 tests ignorés, lancés à la main | Machine de CI avec cache des modèles |
| MinIO compilé depuis le code source (2.1) | Pas de mise à jour de sécurité automatique | Version notée dans `docs/licences.md` | Image maintenue ou autre stockage S3 |
| MLflow 3.18 (serveur et client alignés, 2.28) | Pas encore essayé avec Docker ; une ancienne base 2.19 doit être migrée | Commande de migration dans le README | — |
| Repli Qwen2.5-VL-3B sous licence de recherche (`qwen-research`) | Hors usage académique, ce repli n'est pas utilisable tel quel | Le modèle utilisé (`qwen3-vl:8b`) est sous Apache 2.0 (`docs/licences.md`) | Relire chaque licence avant diffusion |
| PyMuPDF et MinIO sous AGPL | Acceptable pour un prototype académique | — | Licence commerciale ou autres composants |

## 7. Limites corrigées en cours de projet

Elles montrent comment les défauts ont été trouvés : par les tests, l'évaluation ou les questions du professeur.

| Défaut | Trouvé par | Correction |
|---|---|---|
| Le mot « ticket » seul déclenchait une demande de ticket | Questions du professeur (HUM-003 à 014) | Verbe d'action exigé (2.13) |
| Injections déformées par l'OCR non détectées (« lgnore », « instructi0ns ») | Essai de déformations typiques | Normalisation et paires de lignes (2.23) |
| Vérité attendue trop stricte (jeu v1) | Analyse des échecs de l'évaluation | Jeu v2 corrigé d'après le corpus, pas d'après les résultats (2.19) |
| Demandes en attente perdues au redémarrage de l'API | Liste des limites | Mémoire sur disque (2.27) |
| Jeton de connexion écrit en clair dans cette mémoire | Test qui cherche le jeton dans le fichier | Jeton passé à l'agent, hors de l'état (2.27) |
| bfloat16 des dizaines de fois plus lent sur ce processeur | Mesure du temps | float32 sur CPU (2.4) |
| Qdrant, PostgreSQL, MinIO et MLflow ouverts sur le réseau : Qdrant, sans clé, contournait le filtre par groupe | Relecture du fichier Compose | Tous les ports sur `127.0.0.1`, testé (2.28) |
| Fichier des demandes (questions, photos) non exclu de l'image Docker | Relecture de `.dockerignore` | `data/agent` exclu, testé (2.29) |
| Déconnexion sans effet sur le jeton : une copie restait valable 60 min | Relecture des limites de sécurité | Jeton révoqué à la déconnexion, testé (2.30) |
| « La dernière note de service » introuvable (INJ-005) | Analyse des échecs de l'évaluation | Note choisie par sa date d'effet, parmi celles que l'utilisateur peut lire (2.31) |
| Reranker téléchargé à moitié : même score pour tout, sans erreur | Contrôle des scores | Vérification de cohérence au chargement (section 3) |
