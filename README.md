# Automated Multi-Document Text Summarization System (Projet 2 — N° 18)

Application Streamlit modulaire, objective et déployable sur **Streamlit Community Cloud** permettant de résumer un ou plusieurs documents (`.txt`, `.pdf` ou texte collé), comparer plusieurs stratégies NLP/LLM côte à côte, évaluer automatiquement la qualité (ROUGE, BLEU, BERTScore, concision), auditer la fidélité factuelle (détection heuristique d'hallucinations) et collecter du feedback structuré.

Dépôt GitHub : https://github.com/dhia430/Automated-Multi-Document-Text-Summarization-System

---

## Architecture du projet

```text
├── app.py                         # Interface Streamlit multi-onglets
├── requirements.txt               # Dépendances Python & Streamlit Cloud
├── .streamlit/
│   ├── config.toml                # Thème & limite d'upload (25 Mo)
│   └── secrets.toml.example       # Modèle de secrets (jamais de clés en dur)
├── data/
│   └── sample_texts.json          # Jeu de textes tests (FR/EN, actualité & technique)
├── src/
│   ├── __init__.py
│   ├── summarizers.py             # TF-IDF, TextRank, Hugging Face, LLM API, Map-Reduce
│   ├── metrics.py                 # ROUGE-1/2/L, BLEU, BERTScore, ratios de concision
│   ├── faithfulness.py            # Ancrage lexical/entités & alerte hallucinations
│   ├── feedback.py                # Persistance abstraite (CSV/JSONL + Webhook / HF Hub)
│   └── utils.py                   # Extraction TXT/PDF, fusion multi-docs, exports JSON/MD
└── tests/
    └── test_core.py               # Tests unitaires (pipelines, métriques, audit, feedback)
```

---

## Fonctionnalités clés

1. **Playground & Comparaison**
   - Saisie directe, jeu de textes tests FR/EN, ou upload mono/multi-documents `.txt` / `.pdf`.
   - Stratégies disponibles :
     - **Extractif** : `TF-IDF` (`scikit-learn`) et `TextRank` (`NetworkX`).
     - **Génératif Hugging Face** : `sshleifer/distilbart-cnn-12-6`, `facebook/bart-large-cnn`, `google/flan-t5-base` avec chargement paresseux `@st.cache_resource` et `device_map="auto"` / fallback CPU.
     - **LLM API (optionnel)** : Gemini ou OpenAI via `st.secrets` (mode Démo sans clé si absent).
   - **Chunking Map-Reduce avec overlap** pour les documents longs dépassant la fenêtre de contexte.
   - Barres de progression, latence par modèle et export **JSON / Markdown**.

2. **Évaluation Automatique**
   - **ROUGE-1, ROUGE-2, ROUGE-L** (`rouge-score`).
   - **BLEU** (`sacrebleu` avec fallback `nltk`).
   - **BERTScore** (`bert-score`) avec gestion gracieuse hors-ligne / timeout.
   - **Concision** : taux de compression (%), ratio de mots et ratio de phrases.

3. **Audit Hallucinations & Concision**
   - Score composite de fidélité (`/100`) basé sur l'ancrage lexical, les bigrammes et les entités.
   - Détection heuristique des chiffres, dates et noms propres absents du texte source.
   - Surlignage HTML phrase par phrase selon le niveau de risque (`LOW`, `MEDIUM`, `HIGH`).

4. **Feedback Utilisateur**
   - Formulaire structuré (fidélité, concision, fluidité 1–5, hallucination oui/non, commentaire).
   - Persistance locale (`data/feedback.jsonl` et `data/feedback.csv`) + connecteurs distants optionnels (`FEEDBACK_WEBHOOK_URL` ou `HF_TOKEN` + `HF_FEEDBACK_REPO`).

---

## Installation & Exécution locale

```bash
# 1. Cloner le dépôt
git clone https://github.com/dhia430/Automated-Multi-Document-Text-Summarization-System.git
cd Automated-Multi-Document-Text-Summarization-System

# 2. Créer un environnement virtuel et installer les dépendances
python -m venv .venv
# Windows PowerShell :
.venv\Scripts\Activate.ps1
# Linux / macOS :
# source .venv/bin/activate

pip install -r requirements.txt

# 3. (Optionnel) Configurer les secrets locaux
cp .streamlit/secrets.toml.example .streamlit/secrets.toml

# 4. Lancer l'application
streamlit run app.py
```

### Lancer les tests unitaires

```bash
python -m unittest discover -s tests -v
```

---

## Déploiement sur Streamlit Community Cloud

1. Pousser ce code sur le dépôt GitHub `dhia430/Automated-Multi-Document-Text-Summarization-System`.
2. Aller sur [share.streamlit.io](https://share.streamlit.io/) et cliquer sur **New app**.
3. Sélectionner le dépôt, la branche (`main`) et le fichier principal `app.py`.
4. *(Optionnel)* Dans **Advanced settings → Secrets**, ajouter vos clés si vous souhaitez activer le LLM API ou la persistance distante des feedbacks :
   ```toml
   GEMINI_API_KEY = "..."
   # ou OPENAI_API_KEY = "..."
   FEEDBACK_WEBHOOK_URL = "https://..."
   ```
5. Cliquer sur **Deploy**. Sans aucune clé configurée, l'application démarre en **Mode Démo** avec les modèles extractifs et Hugging Face locaux.
