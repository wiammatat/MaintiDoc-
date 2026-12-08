"""Déploiement Docker Compose (étape 5.4) : règles de sécurité et de configuration, vérifiées sans Docker."""

from pathlib import Path

import yaml

from common.config import Settings

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
APP = ("api", "ui")


def test_qdrant_path_vide_veut_dire_serveur():
    assert Settings(qdrant_path="").qdrant_path is None
    assert Settings(qdrant_path="  ").qdrant_path is None
    assert Settings(qdrant_path="data/qdrant").qdrant_path == Path("data/qdrant")


def test_interface_sur_127_0_0_1_par_defaut():
    assert Settings(_env_file=None).ui_host == "127.0.0.1"


def test_application_dans_un_profil_separe():
    """`docker compose up -d` ne démarre que l'infrastructure, comme avant."""
    for name in APP:
        assert COMPOSE["services"][name]["profiles"] == ["app"]
    for name in ("qdrant", "postgres", "minio", "mlflow"):
        assert "profiles" not in COMPOSE["services"][name]


def test_tous_les_ports_limites_a_ce_pc():
    """Infrastructure comprise : Qdrant n'a pas de clé, ouvert sur le réseau il contournerait le filtre par groupe."""
    for name, service in COMPOSE["services"].items():
        assert all(p.startswith("127.0.0.1:") for p in service.get("ports", [])), name


def test_serveur_mlflow_de_la_version_du_client():
    lock = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    client = next(l.split("==")[1].strip() for l in lock.splitlines() if l.startswith("mlflow=="))
    mlflow = COMPOSE["services"]["mlflow"]
    assert mlflow["image"].endswith(f":v{client}")
    assert "mlflow:5000" in mlflow["command"]           # appelé par ce nom depuis le conteneur de l'API


def test_api_jointe_aux_services_par_le_reseau_docker():
    env = COMPOSE["services"]["api"]["environment"]
    assert env["QDRANT_URL"] == "http://qdrant:6333" and env["QDRANT_PATH"] == ""
    assert env["POSTGRES_HOST"] == "postgres" and env["S3_ENDPOINT"] == "http://minio:9000"
    assert COMPOSE["services"]["api"]["env_file"] == ".env"        # secrets lus au démarrage, pas dans l'image
    assert COMPOSE["services"]["ui"]["environment"]["UI_API_URL"] == "http://api:8000"
    assert "service_healthy" in str(COMPOSE["services"]["ui"]["depends_on"])


def test_aucun_secret_dans_le_compose_ni_dans_l_image():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8").upper()
    for name in APP:
        env = COMPOSE["services"][name].get("environment", {})
        assert not any(k.endswith(("SECRET", "PASSWORD", "TOKEN", "_KEY")) for k in env), name
    assert "JWT_SECRET" not in text and "APPROVAL_SECRET" not in text
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in ignored and ".git" in ignored and "volumes" in ignored
    assert "data/agent" in ignored          # demandes en attente : questions et photos des utilisateurs


def test_image_sans_droits_administrateur_et_versions_figees():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER maintidoc" in dockerfile
    assert "requirements.lock" in dockerfile and "pywin32" in dockerfile     # paquets Windows retirés
    assert "tesseract-ocr-fra" in dockerfile


def test_image_de_l_application_versionnee():
    """Retour arrière : chaque version a son image ; APP_VERSION choisit celle qui tourne."""
    for name in APP:
        assert COMPOSE["services"][name]["image"] == "maintidoc/app:${APP_VERSION:-0.1}", name
