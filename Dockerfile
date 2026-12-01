# Image de l'application MaintiDoc : API FastAPI (avec le serveur MCP lancé en sous-processus) et interface Gradio.
# Construite par docker compose (services api et ui). PyTorch CPU : le modèle vision-langage n'est pas dans
# l'image, il tourne dans Ollama (VLM_BACKEND=ollama) sur le PC équipé du GPU.
#
#   docker compose build api        # première fois : ~10 min et ~4 Go (PyTorch, transformers, gradio...)

FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf \
    TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata

# OCR local en français (Tesseract 5 de Debian bookworm)
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Versions figées du .venv (requirements.lock), sans les paquets propres à Windows.
COPY requirements.lock .
RUN grep -v -E "^(pywin32|pywinpty)==" requirements.lock > /tmp/requirements.txt \
 && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt

# Utilisateur sans droits d'administration ; cache des modèles Hugging Face dans un volume (voir docker-compose).
RUN useradd --create-home --uid 1000 maintidoc \
 && mkdir -p /models/hf && chown maintidoc /models/hf
COPY --chown=maintidoc . .
USER maintidoc

EXPOSE 8000 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
