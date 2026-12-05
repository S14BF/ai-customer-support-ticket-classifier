# AI Customer Support Ticket Classifier

An end-to-end **AI-powered Customer Support Ticket Classification & Triage System** built with **Python 3.11**, **Scikit-learn**, **FastAPI**, **SQLite / SQLAlchemy**, and **Streamlit**.

Given a raw customer banking message (for example, *"I was charged twice for the same transaction."*), the system predicts the top 3 banking intents using an NLP pipeline trained on the real **BANKING77** dataset, flags low-confidence predictions for human review, assigns a transparent **rule-based priority recommendation**, explains which terms influenced the prediction, persists tickets to SQLite, and visualizes analytics on an interactive Streamlit dashboard.

---

## Problem Statement

Customer support teams in fintech and retail banking handle thousands of daily queries across card issues, ATM failures, transfers, fees, and fraud alerts. Manual triage is slow and inconsistent, especially when urgent security tickets (e.g., stolen cards or unrecognized withdrawals) sit behind routine fee questions.

## Solution

This project provides a modular, explainable decision-support pipeline:
1. **Intent Classification (ML):** Classifies messages into **77 fine-grained retail banking intents** using TF-IDF (unigrams + bigrams) and a calibrated Linear SVM selected via validation Macro F1.
2. **Confidence Gate:** Displays Top-3 candidate intents and automatically warns `"Low-confidence prediction — human review recommended."` when confidence falls below a configurable threshold (`0.55`).
3. **Rule-Based Priority Triage (Non-ML):** Assigns `HIGH`, `MEDIUM`, or `LOW` priority transparently using configurable domain rules and clearly labels it as non-ML.
4. **Agent Explainability:** Surfaces the highest-contributing TF-IDF n-grams in the customer's message and recommends a concrete next action.
5. **Human-in-the-Loop Feedback:** Logs agent confirmations and corrections in SQLite for scheduled offline retraining.

---

## Features

- Real **BANKING77** dataset download & exploratory data analysis (`notebooks/01_eda_banking77.ipynb`)
- Leakage-free Scikit-learn `Pipeline` (`SupportTextCleaner` + `TfidfVectorizer` fitted strictly on training data)
- Head-to-head comparison of **Multinomial Naive Bayes**, **Logistic Regression**, and **Linear SVM (Calibrated)**
- Top-3 intent predictions, confidence scores, and plain-English term explanations
- Configurable, transparent rule-based priority engine (`src/prediction/priority_rules.py`)
- REST API built with **FastAPI**, **Pydantic v2**, and automatic Swagger/OpenAPI docs (`/docs`)
- Persistent **SQLite + SQLAlchemy** storage (`tickets`, `predictions`, `feedback`)
- Multi-page **Streamlit** dashboard with interactive **Plotly** charts, ticket history filtering, and human-in-the-loop feedback
- Comprehensive **pytest** test suite (20 unit & API integration tests)

---

## Demo & UI Screenshots

| Overview Dashboard | Ticket Classifier |
| :---: | :---: |
| ![Dashboard](screenshots/dashboard.png) | ![Ticket Classifier](screenshots/ticket_classifier.png) |

| Ticket History & Feedback | Model Benchmark |
| :---: | :---: |
| ![Ticket History](screenshots/ticket_history.png) | ![Model Info](screenshots/model_info.png) |

---

## Architecture

```text
Streamlit UI (frontend/streamlit_app.py)
   │  HTTP / JSON (no ML or DB code inside UI)
   ▼
FastAPI Backend (api/main.py, api/routes/*, api/schemas/*)
   ├──▶ Prediction & Rules Engine (src/prediction/predictor.py, priority_rules.py)
   │       └── Loads Joblib Pipeline (SupportTextCleaner + TF-IDF + Calibrated LinearSVC)
   └──▶ Repository Layer (src/database/repository.py)
           └── SQLAlchemy ORM -> SQLite (tickets, predictions, feedback)
```

---

## Tech Stack

- **Language:** Python 3.11
- **Machine Learning & NLP:** Scikit-learn, Pandas, NumPy, Joblib, TF-IDF (1–2 grams)
- **Database:** SQLite, SQLAlchemy 2.0
- **Backend API:** FastAPI, Uvicorn, Pydantic v2
- **Frontend & Visualization:** Streamlit, Plotly, Matplotlib, Seaborn
- **Testing:** pytest, httpx

---

## Dataset

This project uses the real **BANKING77** dataset published by **PolyAI**:
- **Source:** [https://huggingface.co/datasets/PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77)
- **Original Repository & Paper:** [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets) — *Efficient Intent Detection with Dual Sentence Encoders* (Casanueva et al., 2020)
- **Scale:** **13,083** English banking customer support queries (**10,003** train / **3,080** test) across **77 fine-grained intents**.
- **License & Redistribution:** Raw dataset files (`data/raw/`) are **excluded from Git** via `.gitignore` in accordance with good data governance and upstream dataset terms. Run `python scripts/download_dataset.py` to fetch the official dataset locally.
- **Important Note on Priority:** BANKING77 provides intent labels only and does **not** include priority (`HIGH` / `MEDIUM` / `LOW`) labels. Priority in this app is generated by transparent rules (`src/prediction/priority_rules.py`) and is never presented as an ML prediction.

---

## Machine Learning Approach

```text
Customer Message
   ──▶ Gentle Normalization (lowercase, preserve negations & currency symbols)
   ──▶ TF-IDF Vectorizer (unigrams + bigrams, sublinear TF, fitted on train split only)
   ──▶ Candidate Classifiers (Multinomial NB, Logistic Regression, Calibrated Linear SVM)
   ──▶ Top-3 Intents + Confidence + Contributing Terms + Rule-Based Priority
```

### Model Comparison (Real BANKING77 Results)

Models were compared using a stratified 85/15 train/validation split (`8,502` train / `1,501` validation) and evaluated on the official `3,080`-sample held-out test set. **Linear SVM (Calibrated)** achieved the highest validation Macro F1 (`0.8891`) and was selected and refitted on all `10,003` training queries:

| Model | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 | Test Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | 0.8488 | 0.8377 | 0.8292 | 0.8245 | 0.8245 |
| Logistic Regression | 0.8807 | 0.8812 | 0.8841 | 0.8846 | 0.8846 |
| **Linear SVM (Calibrated)** *(Selected)* | **0.8881** | **0.8891** | 0.8808 | 0.8813 | 0.8813 |

*After refitting the selected **Linear SVM (Calibrated)** architecture on the full `10,003` training split, held-out test performance reached **89.09% Accuracy** and **89.13% Macro F1** across 77 classes.*

---

## API Documentation

Interactive Swagger UI is automatically served at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns API, ML model, and database health status |
| `GET` | `/model-info` | Returns trained model benchmark metrics and all 77 intent classes |
| `POST` | `/predict` | Classifies a customer message without saving to SQLite |
| `POST` | `/tickets` | Classifies a message and persists ticket + top-3 predictions |
| `GET` | `/tickets` | Lists saved tickets with optional `search`, `intent`, `priority`, and date filters |
| `GET` | `/tickets/{id}` | Returns full details, top predictions, and feedback for one ticket |
| `POST` | `/feedback` | Saves agent confirmation or intent correction for offline retraining |
| `GET` | `/analytics` | Returns aggregate ticket counts, priority breakdown, and confidence scores |

---

## Database Design

SQLite (`tickets.db`) managed through SQLAlchemy ORM (`src/database/models.py`):

1. **`tickets`**: `id`, `customer_message`, `predicted_intent`, `confidence`, `priority`, `priority_source`, `low_confidence`, `explanation`, `recommended_next_action`, `status`, `created_at`
2. **`predictions`**: `id`, `ticket_id` (FK -> `tickets.id`), `intent`, `confidence`, `rank`
3. **`feedback`**: `id`, `ticket_id` (FK -> `tickets.id`), `actual_intent`, `agent_feedback`, `created_at`

---

## Installation

```bash
# 1. Clone your repository
git clone https://github.com/S14BF/ai-customer-support-ticket-classifier.git
cd ai-customer-support-ticket-classifier

# 2. Create and activate a Python 3.11 virtual environment
python3.11 -m venv .venv
# On macOS/Linux:
source .venv/bin/activate
# On Windows (PowerShell):
# .venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment defaults
cp .env.example .env

# 5. Download the official BANKING77 dataset and train/evaluate models
python scripts/download_dataset.py
python scripts/train_model.py
```

---

## Running the Project

Open **two terminals** inside `ai-customer-support-ticket-classifier/` with `.venv` activated:

**Terminal 1 — FastAPI Backend:**
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Streamlit Dashboard:**
```bash
streamlit run frontend/streamlit_app.py
```

Then visit:
- **Streamlit UI:** `http://localhost:8501`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

---

## Testing

Run the full automated `pytest` suite (20 tests covering preprocessing, priority rules, prediction edge cases, database failure handling, and all API routes):

```bash
pytest -v
```

---

## Future Improvements

- **Transformer-based Models:** Fine-tune DistilBERT / DeBERTa-v3 for semantic understanding on paraphrased or multi-intent tickets and benchmark latency vs. accuracy against Linear SVM.
- **Multilingual Support:** Add multilingual embeddings (e.g., XLM-RoBERTa) or translation preprocessing for non-English support queues.
- **LLM-based Explanations & Draft Replies:** Optionally generate empathetic draft agent responses grounded in bank policy documents.
- **Continuous Offline Retraining Workflow:** Automate periodic validation of `scripts/retrain_from_feedback.py` using human-verified feedback data with regression gates before model promotion.
- **Cloud Deployment & Monitoring:** Containerize FastAPI + Streamlit with Docker, migrate SQLite to managed PostgreSQL if scaling multi-worker writes, add authentication/RBAC, and monitor confidence drift.
