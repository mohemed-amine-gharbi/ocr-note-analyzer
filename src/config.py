"""
config.py
---------
Configuration centralisee du pipeline 100% LOCAL (Ollama uniquement).
Aucune cle API, aucun appel cloud.
"""

from pathlib import Path

# --- URL Ollama local ---
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_ENDPOINT = f"{OLLAMA_BASE_URL}/api/tags"

# --- Modeles Ollama ---
# Modele VISION pour l'OCR (lecture d'image -> texte).
# A adapter selon ce que tu as deja tire avec `ollama pull`.
#   - "llama3.2-vision"  -> bon generaliste, correct sur manuscrit propre
#   - "minicpm-v"        -> souvent meilleur en OCR / documents
#   - "llava"            -> plus ancien, moins bon sur manuscrit mais dispo partout
OCR_MODEL = "minicpm-v:latest"


# Modele TEXTE pour l'analyse positif/negatif (texte deja propre, pas besoin de vision)
LLM_MODEL = "qwen2.5:3b"  # nom du modele Ollama (pas l'API Mistral !) ex: "llama3.1", "qwen2.5:7b"

# --- Chemins ---
BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BASE_DIR / "samples"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# --- Parametres pipeline ---
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2
REQUEST_TIMEOUT_SECONDS = 180  # les modeles vision locaux peuvent etre lents sur CPU
