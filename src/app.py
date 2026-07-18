"""
app.py
------
Interface Streamlit pour le pipeline OCR + analyse (100% local, Ollama).

Lancement :
    cd src
    streamlit run app.py
"""

import sys
import tempfile
from pathlib import Path

import streamlit as st

# Permet d'importer les modules du dossier src/ quel que soit le repertoire d'appel
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_extractor import extract_text_from_image, SUPPORTED_EXTENSIONS
from llm_analyzer import analyze_note
from config import OCR_MODEL, LLM_MODEL

st.set_page_config(
    page_title="OCR Notes manuscrites - FR/EN",
    page_icon="📝",
    layout="wide",
)

st.title("📝 Analyse de notes manuscrites (FR/EN)")
st.caption(
    f"Pipeline 100% local via Ollama — OCR : `{OCR_MODEL}` · Analyse : `{LLM_MODEL}`"
)

# --- Etat de session (pour ne pas relancer le pipeline a chaque interaction UI) ---
if "results" not in st.session_state:
    st.session_state.results = {}  # {nom_fichier: {texte_ocr, resume, points_positifs, points_negatifs, langue}}

# --- Zone d'upload ---
uploaded_files = st.file_uploader(
    "Dépose une ou plusieurs notes manuscrites (image)",
    type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
    accept_multiple_files=True,
)

col_a, col_b = st.columns([1, 4])
with col_a:
    lancer = st.button("🚀 Lancer l'analyse", type="primary", disabled=not uploaded_files)
with col_b:
    if uploaded_files:
        st.write(f"{len(uploaded_files)} fichier(s) prêt(s) à traiter.")

# --- Traitement ---
if lancer and uploaded_files:
    progress = st.progress(0.0, text="Démarrage...")

    for i, uploaded_file in enumerate(uploaded_files):
        progress.progress(
            i / len(uploaded_files),
            text=f"Traitement de {uploaded_file.name} ({i + 1}/{len(uploaded_files)})",
        )

        # Sauvegarde temporaire du fichier uploadé (l'OCR a besoin d'un chemin disque)
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        try:
            with st.spinner(f"[1/2] Extraction OCR de {uploaded_file.name}..."):
                ocr_text = extract_text_from_image(tmp_path)

            with st.spinner(f"[2/2] Analyse de {uploaded_file.name}..."):
                analysis = analyze_note(ocr_text)

            st.session_state.results[uploaded_file.name] = {
                "texte_ocr": ocr_text,
                **analysis,
            }
        except Exception as e:  # noqa: BLE001
            st.session_state.results[uploaded_file.name] = {
                "erreur": str(e),
                "texte_ocr": "",
                "resume": "",
                "points_positifs": [],
                "points_negatifs": [],
                "langue_detectee": "erreur",
            }
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    progress.progress(1.0, text="Terminé !")
    st.success(f"{len(uploaded_files)} note(s) traitée(s).")

# --- Affichage des resultats ---
if st.session_state.results:
    st.divider()
    st.subheader("Résultats")

    noms_fichiers = list(st.session_state.results.keys())
    onglets = st.tabs(noms_fichiers)

    for nom, onglet in zip(noms_fichiers, onglets):
        data = st.session_state.results[nom]

        with onglet:
            if data.get("erreur"):
                st.error(f"Erreur lors du traitement : {data['erreur']}")
                continue

            langue = data.get("langue_detectee", "inconnue")
            st.markdown(f"**Langue détectée :** `{langue}`")

            if data.get("resume"):
                st.markdown("### Résumé")
                st.write(data["resume"])

            col_pos, col_neg = st.columns(2)

            with col_pos:
                st.markdown("### ✅ Points positifs")
                positifs = data.get("points_positifs", [])
                if positifs:
                    for p in positifs:
                        st.markdown(f"- {p}")
                else:
                    st.caption("Aucun point positif identifié.")

            with col_neg:
                st.markdown("### ⚠️ Points négatifs")
                negatifs = data.get("points_negatifs", [])
                if negatifs:
                    for p in negatifs:
                        st.markdown(f"- {p}")
                else:
                    st.caption("Aucun point négatif identifié.")

            with st.expander("📄 Texte brut extrait (OCR)"):
                st.text(data.get("texte_ocr", ""))

    # --- Export global ---
    st.divider()
    import json

    export_data = [
        {"fichier": nom, **data} for nom, data in st.session_state.results.items()
    ]
    st.download_button(
        "⬇️ Télécharger tous les résultats (JSON)",
        data=json.dumps(export_data, ensure_ascii=False, indent=2),
        file_name="resultats_notes.json",
        mime="application/json",
    )
else:
    st.info("Dépose une ou plusieurs images de notes manuscrites pour commencer.")
