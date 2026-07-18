"""
llm_analyzer.py
---------------
Analyse du texte extrait (OCR) via un LLM LOCAL servi par Ollama.

Pourquoi Ollama en local ici plutot que l'API Mistral pour cette etape ?
- Gratuit et illimite (pas de cout par requete sur 130 notes x plusieurs essais).
- Pas de dependance reseau : fonctionne meme hors ligne une fois le modele telecharge.
- Donnees qui restent sur ta machine (utile si les notes contiennent des infos
  sensibles issues du stage).
- Tache ici = classification/extraction de texte deja propre (pas de manuscrit
  a lire), donc un modele local de taille moyenne (7-8B) suffit largement,
  contrairement a l'OCR qui a besoin d'un modele specialise.

Modeles Ollama recommandes (a adapter selon ta RAM/GPU) :
- "llama3.1"      -> bon compromis qualite/vitesse, tres bon en francais
- "mistral"       -> alternative solide, coherent avec l'ecosysteme Mistral du stage
- "qwen2.5:7b"    -> tres bon en extraction structuree / JSON

Pre-requis : ollama pull mistral   (ou le modele choisi, voir config.py -> LLM_MODEL)
             ollama serve          (generalement deja lance automatiquement)
"""

import json
import time
from typing import Dict

import requests

from config import MAX_RETRIES, RETRY_DELAY_SECONDS, OLLAMA_CHAT_ENDPOINT, LLM_MODEL

SYSTEM_PROMPT = """Tu es un assistant d'analyse de notes manuscrites (francais et anglais).
On te donne le texte brut extrait par OCR d'une note. Ce texte peut contenir
des fautes d'OCR mineures, ignore-les et concentre-toi sur le sens.

Ta tache : extraire UNIQUEMENT les points positifs et les points negatifs
mentionnes ou impliques dans la note.

Reponds STRICTEMENT en JSON valide, avec ce format exact, sans texte autour :
{
  "resume": "resume en 1-2 phrases du contenu de la note",
  "points_positifs": ["point 1", "point 2", ...],
  "points_negatifs": ["point 1", "point 2", ...],
  "langue_detectee": "fr" ou "en" ou "fr+en"
}

Si aucun point positif ou negatif n'est identifiable, renvoie une liste vide [].
Ne rajoute jamais de commentaire hors du JSON."""


def _call_ollama(prompt: str) -> str:
    """Appelle l'API locale Ollama (chat) et retourne la reponse texte brute."""
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "format": "json",  # force Ollama a renvoyer du JSON valide (supporte par la plupart des modeles recents)
        "options": {"temperature": 0.1},  # peu de creativite, on veut de l'extraction fiable
    }

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(OLLAMA_CHAT_ENDPOINT, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"]
        except Exception as e:  # noqa: BLE001
            last_error = e
            print(f"[LLM] Tentative {attempt}/{MAX_RETRIES} echouee : {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

    raise RuntimeError(
        f"Echec de l'appel Ollama apres {MAX_RETRIES} tentatives : {last_error}\n"
        "Verifie que 'ollama serve' tourne et que le modele est bien telecharge "
        f"(ollama pull {LLM_MODEL})."
    )


def analyze_note(ocr_text: str) -> Dict:
    """
    Analyse un texte de note (issu de l'OCR) et retourne un dict structure :
    {
        "resume": str,
        "points_positifs": List[str],
        "points_negatifs": List[str],
        "langue_detectee": str
    }
    """
    if not ocr_text.strip():
        return {
            "resume": "",
            "points_positifs": [],
            "points_negatifs": [],
            "langue_detectee": "inconnue",
        }

    raw_response = _call_ollama(ocr_text)

    try:
        result = json.loads(raw_response)
    except json.JSONDecodeError:
        # Filet de securite si le modele ne respecte pas le JSON parfait
        print("[LLM] Reponse non-JSON, tentative de nettoyage...")
        cleaned = raw_response.strip().strip("`").replace("json\n", "")
        result = json.loads(cleaned)

    # Normalisation defensive des cles attendues
    result.setdefault("resume", "")
    result.setdefault("points_positifs", [])
    result.setdefault("points_negatifs", [])
    result.setdefault("langue_detectee", "inconnue")
    return result


if __name__ == "__main__":
    # Test rapide :
    sample = """Reunion projet IoT - le capteur fonctionne bien et la latence
    est faible. Par contre la batterie se decharge trop vite et le boitier
    n'est pas etanche. The team communication was excellent this week."""
    print(json.dumps(analyze_note(sample), indent=2, ensure_ascii=False))
