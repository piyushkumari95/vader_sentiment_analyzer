# 💬 VADER Powered Sentiment Analyzer

A clean, deployable **Streamlit** app that classifies text as **Positive**,
**Negative**, or **Neutral** using the rule-based
[VADER](https://github.com/cjhutto/vaderSentiment) model
(*Valence Aware Dictionary and sEntiment Reasoner*). It analyses single snippets
of text *and* whole CSV files, and ships with an offline evaluation script that
scores VADER against a labeled dataset using `scikit-learn`.

VADER is lightweight and needs **no training** — it uses a human-curated lexicon
plus grammatical rules that understand negation ("not good"), intensity
("AMAZING!!!"), and emoticons (`:)`), which makes it a great fit for short,
informal text like reviews and social posts.

---

## ✨ Features

- **Single-text tab** — paste text, click **Analyze**, and get a colour-coded
  label (green / red / gray) plus the four VADER scores as metrics.
- **Batch CSV tab** — upload a CSV with a `text` column, score every row, view a
  results table and a sentiment bar chart, and download the scored CSV.
- **`test_vader.py`** — a standalone sanity check over hand-picked sentences
  (including negation and punctuation-heavy examples) to validate the logic.
- **`evaluate.py`** — computes accuracy, precision, a per-class report, and a
  confusion matrix against a labeled dataset (scales to 5,000+ rows).

### Classification rule

The label is derived from VADER's **compound** score:

| Compound score        | Label      |
| --------------------- | ---------- |
| `>= 0.05`             | Positive   |
| `<= -0.05`            | Negative   |
| everything in between | Neutral    |

---

## 📁 Project structure

```
vader-sentiment-analyzer/
├── app.py                    # Streamlit UI (single-text + batch-CSV tabs)
├── sentiment.py              # Shared VADER logic used by every script
├── test_vader.py             # Quick sanity check on sample sentences
├── evaluate.py               # Accuracy/precision report on a labeled dataset
├── requirements.txt          # Dependencies (Streamlit Cloud compatible)
├── README.md                 # This file
└── data/
    ├── sample_reviews.csv    # Example CSV (text column) for the batch tab
    └── sample_labeled.csv    # Example labeled data (text + true_label)
```

The core logic lives in **`sentiment.py`** so the app, the test, and the
evaluator all share exactly the same behaviour.

---

## 🚀 Run locally

Requires **Python 3.9+**.

```bash
# 1. (Optional) create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

Streamlit will open the app in your browser (default: http://localhost:8501).

### Run the helper scripts

```bash
# Validate the core logic on sample sentences
python test_vader.py

# Evaluate VADER on the bundled labeled sample (330 rows)
python evaluate.py

# Or evaluate on your own dataset (needs 'text' and 'true_label' columns)
python evaluate.py path/to/your_dataset.csv
```

---

## ☁️ Deploy to Streamlit Community Cloud

1. Push this project to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   GitHub.
3. Click **New app**, pick your repo/branch, and set the main file to `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` automatically
   and gives you a shareable public URL.

All dependencies are pure-Python wheels with **no OS-specific or heavy build
requirements**, so deployment works out of the box.

---

## 📊 A note on accuracy

On the bundled clean sample, VADER scores very high (~90%+). On **real, noisy**
social-media or review data, rule-based VADER typically lands around
**60–75% accuracy** on a 3-class task — strong for a zero-training model, but not
a substitute for a fine-tuned transformer. The `evaluate.py` report makes these
trade-offs easy to measure on any dataset you choose.

Public datasets you can point `evaluate.py` at (add a `true_label` column if
needed): IMDB reviews, Sentiment140, or the Twitter/airline sentiment sets.

---

## 🛠️ Built with

- [Streamlit](https://streamlit.io/) — UI
- [vaderSentiment](https://github.com/cjhutto/vaderSentiment) — sentiment model
- [pandas](https://pandas.pydata.org/) — data handling
- [scikit-learn](https://scikit-learn.org/) — evaluation metrics
