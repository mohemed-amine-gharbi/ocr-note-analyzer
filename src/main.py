"""
main.py
-------
Pipeline complet 100% LOCAL : Image manuscrite -> Texte (OCR via Ollama vision)
-> Analyse positif/negatif (Ollama texte)

Aucune cle API, aucune connexion internet requise (une fois les modeles Ollama
telecharges).

Usage :
    python main.py                     # traite tout le dossier samples/
    python main.py chemin/vers/une.jpg # traite une seule image

Sortie :
    - output/results.json  -> resultats structures pour toutes les notes
    - output/results.csv   -> vue tabulaire (pratique pour Excel/rapport de stage)
"""

import csv
import json
import sys
from pathlib import Path

import requests

from config import SAMPLES_DIR, OUTPUT_DIR, OLLAMA_TAGS_ENDPOINT, OCR_MODEL, LLM_MODEL
from ocr_extractor import extract_text_from_image, SUPPORTED_EXTENSIONS
from llm_analyzer import analyze_note


def check_ollama_ready() -> None:
    """Verifie qu'Ollama tourne et que les modeles necessaires sont bien telecharges."""
    try:
        resp = requests.get(OLLAMA_TAGS_ENDPOINT, timeout=5)
        resp.raise_for_status()
    except Exception:
        print("ERREUR : impossible de contacter Ollama sur http://localhost:11434")
        print("Verifie que 'ollama serve' tourne (generalement lance automatiquement).")
        sys.exit(1)

    available = {m["name"].split(":")[0] for m in resp.json().get("models", [])}
    missing = []
    if OCR_MODEL.split(":")[0] not in available:
        missing.append(OCR_MODEL)
    if LLM_MODEL.split(":")[0] not in available:
        missing.append(LLM_MODEL)

    if missing:
        print("ERREUR : modele(s) Ollama manquant(s) :", ", ".join(missing))
        for m in missing:
            print(f"  -> lance : ollama pull {m}")
        sys.exit(1)


def process_single_image(image_path: Path) -> dict:
    """Traite une image : OCR local puis analyse LLM locale."""
    print(f"\n--- Traitement : {image_path.name} ---")

    print(f"[1/2] Extraction OCR (Ollama / {OCR_MODEL})...")
    ocr_text = extract_text_from_image(str(image_path))
    print(f"      -> {len(ocr_text)} caracteres extraits")

    print(f"[2/2] Analyse LLM (Ollama / {LLM_MODEL})...")
    analysis = analyze_note(ocr_text)
    print(f"      -> {len(analysis['points_positifs'])} points positifs, "
          f"{len(analysis['points_negatifs'])} points negatifs")

    return {
        "fichier": image_path.name,
        "texte_ocr": ocr_text,
        **analysis,
    }


def save_results(results: list) -> None:
    json_path = OUTPUT_DIR / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] Resultats JSON -> {json_path}")

    csv_path = OUTPUT_DIR / "results.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fichier", "langue", "resume", "points_positifs", "points_negatifs"])
        for r in results:
            writer.writerow([
                r["fichier"],
                r.get("langue_detectee", ""),
                r.get("resume", ""),
                " | ".join(r.get("points_positifs", [])),
                " | ".join(r.get("points_negatifs", [])),
            ])
    print(f"[OK] Resultats CSV  -> {csv_path}")


def main():
    check_ollama_ready()

    if len(sys.argv) > 1:
        images = [Path(sys.argv[1])]
    else:
        images = sorted(
            p for p in SAMPLES_DIR.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    if not images:
        print(f"Aucune image trouvee dans {SAMPLES_DIR}. "
              "Depose tes notes scannees (.jpg/.png/.webp) dans ce dossier.\n"
              "(Si tes notes sont en PDF, convertis-les d'abord en image.)")
        sys.exit(0)

    print(f"{len(images)} note(s) a traiter.")

    results = []
    for img in images:
        try:
            results.append(process_single_image(img))
        except Exception as e:  # noqa: BLE001
            print(f"[ERREUR] {img.name} ignore : {e}")
            results.append({
                "fichier": img.name,
                "erreur": str(e),
                "texte_ocr": "",
                "resume": "",
                "points_positifs": [],
                "points_negatifs": [],
                "langue_detectee": "erreur",
            })

    save_results(results)
    print("\nPipeline termine.")


if __name__ == "__main__":
    main()
