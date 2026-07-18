# OCR Note Analyzer — 100% Local (Ollama)

Pipeline complet **sans aucune API cloud** : image de note manuscrite (FR/EN)
→ texte extrait (OCR via modèle vision local) → analyse LLM locale
(points positifs / négatifs). Tout tourne sur ta machine via Ollama.

## Architecture

```
[ Image note manuscrite FR/EN ]
            │
            ▼
  ┌───────────────────────────┐
  │  Ollama (local)           │  <- OCR : modele vision
  │  modele: minicpm-v:latest │     (llama3.2-vision / minicpm-v / llava)
  └───────────────────────────┘
            │  texte transcrit
            ▼
  ┌───────────────────────────┐
  │  Ollama (local)           │  <- Analyse semantique
  │  modele: qwen2.5:3b       │     (texte -> JSON structure)
  └───────────────────────────┘
            │
            ▼
  { resume, points_positifs[], points_negatifs[], langue }
            │
            ▼
   output/results.json + results.csv
```

**Aucune clé API, aucune connexion internet requise** une fois les modèles
téléchargés. Tout le traitement (image + texte) reste sur ta machine.

## Pourquoi cette architecture ?

### OCR : modèle vision Ollama (et non Tesseract/EasyOCR)

Tesseract/EasyOCR sont conçus pour du texte imprimé et donnent des résultats
très faibles sur l'écriture manuscrite réelle. Un modèle vision multimodal
(`llama3.2-vision`, `minicpm-v`) a été entraîné sur des images variées,
y compris du texte manuscrit, et gère le FR/EN sans configuration spécifique
par langue.

**Limite honnête à connaître** : un modèle vision local (7-11B) est moins
précis qu'un OCR cloud spécialisé sur du manuscrit très difficile à lire.
Deux leviers pour améliorer les résultats :
1. Scanner les notes en bonne résolution/luminosité.
2. Tester plusieurs modèles (`OCR_MODEL` dans `config.py`) — certains lisent
   mieux une écriture donnée que d'autres. `minicpm-v` est souvent un cran
   au-dessus sur les documents/texte.

### Analyse (positif/négatif) : modèle texte Ollama

Le texte à ce stade est déjà propre (sortie de l'OCR), donc un modèle 7-8B
local suffit largement — pas besoin de vision ici. Le prompt système force
une sortie JSON stricte pour permettre l'exploitation automatique (CSV,
tableau de bord) sans parsing fragile de texte libre.

## Installation (VS Code)

1. **Environnement virtuel** :
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

2. **Dépendances** (une seule : `requests`) :
   ```bash
   pip install -r requirements.txt
   ```

3. **Télécharger les modèles Ollama nécessaires** :
   ```bash
   ollama pull llama3.2-vision
   ollama pull mistral
   ```
   > Si `llama3.2-vision` est trop lourd pour ta machine (RAM/GPU), essaie
   > `ollama pull minicpm-v` ou `ollama pull llava`, puis change `OCR_MODEL`
   > dans `src/config.py`.

4. **Vérifier qu'Ollama tourne** :
   ```bash
   ollama serve
   ```
   (généralement déjà lancé automatiquement en arrière-plan sous Windows/Mac)

5. **Déposer tes notes scannées** (`.jpg`, `.png`, `.webp`) dans `samples/`.
   > Les PDF ne sont pas supportés directement dans cette version — convertis-les
   > d'abord en image (ex: avec un outil en ligne, ou `pip install pdf2image`
   > si tu veux que j'ajoute la conversion automatique).

6. **Lancer le pipeline** :

   **Option A — en ligne de commande** (traite tout le dossier `samples/`) :
   ```bash
   cd src
   python main.py
   ```
   Ou pour une seule image :
   ```bash
   python main.py ../samples/note1.jpg
   ```

   **Option B — interface Streamlit** (upload interactif, plus pratique pour
   tester note par note ou faire une démo) :
   ```bash
   cd src
   streamlit run app.py
   ```
   Une page s'ouvre dans le navigateur (`http://localhost:8501`) où tu peux :
   - déposer une ou plusieurs images directement (drag & drop),
   - voir le texte extrait par l'OCR,
   - voir les points positifs / négatifs par note (un onglet par fichier),
   - télécharger tous les résultats en JSON.

Le script vérifie automatiquement au démarrage qu'Ollama tourne et que les
modèles nécessaires sont bien téléchargés (sinon il te dit exactement quoi
lancer). Cette vérification n'est faite que côté `main.py` — si `streamlit
run app.py` échoue avec une erreur de connexion, vérifie manuellement que
`ollama serve` tourne et que les modèles sont bien tirés.

## Résultats

- `output/results.json` : détail complet par note (texte OCR + analyse)
- `output/results.csv` : vue synthétique exploitable dans Excel pour ton
  rapport de stage

## Structure du projet

```
ocr-note-analyzer/
├── src/
│   ├── config.py          # configuration centralisee (modeles, chemins)
│   ├── ocr_extractor.py   # extraction de texte via modele vision Ollama
│   ├── llm_analyzer.py    # analyse positif/negatif via Ollama texte
│   ├── main.py             # orchestrateur CLI (traite tout un dossier)
│   └── app.py              # interface Streamlit (upload + affichage)
├── samples/                # <- depose tes images de notes ici
├── output/                  # resultats generes (json + csv, via main.py)
├── requirements.txt
└── README.md
```

## Ajuster les modèles

Tout se change dans `src/config.py` :

```python
OCR_MODEL = "minicpm-v:latest"   # modele vision pour l'OCR
LLM_MODEL = "qwen2.5:3b"           # modele texte pour l'analyse
```

Modèles vision Ollama à tester pour l'OCR (du plus léger au plus lourd) :
- `llava` — le plus répandu, correct
- `llama3.2-vision` — bon compromis
- `minicpm-v` — souvent le meilleur en lecture de documents/manuscrit

Modèles texte pour l'analyse (tous suffisants pour cette tâche) :
- `mistral`, `llama3.1`, `qwen2.5:7b`

## Évolution possible : RAG sur les 130 notes

Une fois `results.json` généré pour l'ensemble des notes, les résumés et
textes peuvent être vectorisés (embeddings locaux + FAISS) pour permettre
une recherche/question-réponse transverse sur l'ensemble du corpus — utile
pour la suite du stage RAG, toujours en gardant une architecture 100% locale.
