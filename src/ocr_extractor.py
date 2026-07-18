"""
ocr_extractor.py
----------------
Extraction de texte a partir d'une image de note manuscrite (FR/EN)
en utilisant un modele VISION servi localement par Ollama.

Pourquoi un modele vision Ollama plutot que Tesseract/EasyOCR ?
- Tesseract/EasyOCR sont concus pour texte imprime, tres faibles sur l'ecriture
  manuscrite reelle.
- Un modele vision multimodal (llama3.2-vision, minicpm-v...) a ete entraine
  sur des images variees, y compris du texte manuscrit et des documents,
  et gere naturellement le multilingue FR/EN sans configuration specifique.

Limite honnete a connaitre :
- Les modeles vision locaux (7-11B) restent moins precis qu'un OCR cloud
  specialise sur du manuscrit tres difficile a lire. Pour ameliorer les
  resultats : scanner en bonne resolution/luminosite, et tester plusieurs
  modeles (OCR_MODEL dans config.py) pour voir lequel lit le mieux TON
  ecriture.

Pre-requis :
    ollama pull llama3.2-vision
    (ou un autre modele vision, cf. config.py)
"""

import base64
import time
from pathlib import Path

import requests

from config import (
    OCR_MODEL,
    OLLAMA_CHAT_ENDPOINT,
    MAX_RETRIES,
    RETRY_DELAY_SECONDS,
    REQUEST_TIMEOUT_SECONDS,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

OCR_PROMPT = """Tu regardes l'image d'une note manuscrite, ecrite en francais et/ou en anglais.
Transcris FIDELEMENT tout le texte que tu vois, mot pour mot, dans l'ordre de lecture naturel.
Ne resume pas, ne corrige pas le style, ne traduis pas.
Si un mot est illisible, ecris [illisible] a sa place.
Renvoie UNIQUEMENT le texte transcrit, sans commentaire ni introduction."""


def _encode_image_to_base64(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_text_from_image(image_path: str) -> str:
    """
    Envoie une image (note manuscrite) au modele vision Ollama local
    et retourne le texte transcrit.

    Args:
        image_path: chemin local vers l'image (png/jpg/jpeg/webp)

    Returns:
        Le texte extrait de l'image.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image introuvable : {image_path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Format non supporte : {path.suffix} "
            f"(formats acceptes : {SUPPORTED_EXTENSIONS}). "
            "Convertis d'abord ton PDF en image si besoin."
        )

    b64_image = _encode_image_to_base64(path)

    payload = {
        "model": OCR_MODEL,
        "messages": [
            {
                "role": "user",
                "content": OCR_PROMPT,
                "images": [b64_image],
            }
        ],
        "stream": False,
        "options": {"temperature": 0.0},  # 0 = transcription fidele, pas de creativite
    }

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(
                OLLAMA_CHAT_ENDPOINT, json=payload, timeout=REQUEST_TIMEOUT_SECONDS
            )
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001
            last_error = e
            print(f"[OCR] Tentative {attempt}/{MAX_RETRIES} echouee : {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

    raise RuntimeError(
        f"Echec de l'extraction OCR apres {MAX_RETRIES} tentatives : {last_error}\n"
        "Verifie que 'ollama serve' tourne et que le modele est bien telecharge "
        f"(ollama pull {OCR_MODEL})."
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ocr_extractor.py <chemin_image>")
        sys.exit(1)

    text = extract_text_from_image(sys.argv[1])
    print("=== TEXTE EXTRAIT ===")
    print(text)
