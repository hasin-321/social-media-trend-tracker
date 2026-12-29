# Social Media Trend Tracker

NLP sentiment analysis and keyword trend tracking pipeline using **Reddit API data**, **TextBlob**, **TF-IDF + SMOTE + Logistic Regression**, and an interactive **Streamlit + Plotly** dashboard.

## Architecture

```mermaid
flowchart TD
    API["Reddit34 RapidAPI<br/>(via RAPIDAPI_KEY env var)"] --> CSV["reddit_dataset.csv<br/>(or 15-post Demo Mode)"]
    CSV --> CLEAN["clean_text()<br/>(Strip URLs, mentions, non-alpha chars)"]
    CLEAN --> TB["TextBlob Polarity<br/>(Positive / Neutral / Negative)"]
    CLEAN --> KW["Top Keywords & Mean TF-IDF<br/>(unigrams + bigrams)"]
    TB --> ML["Notebook ML Pipeline<br/>(TfidfVectorizer → SMOTE → LogisticRegression + GridSearchCV)"]
    TB --> UI["Streamlit + Plotly Dashboard<br/>(app.py + Live Sentiment Tester)"]
    KW --> UI
```

## Features

- **Data Collection (`social_media_trend_tracker.ipynb`):** Fetches Reddit comments via RapidAPI using the `RAPIDAPI_KEY` environment variable (no hardcoded secrets) and caches to `reddit_dataset.csv`.
- **Text Cleaning:** Strips URLs, `@`/`u/` mentions, punctuation, and English stop words before frequency analysis and modeling.
- **Sentiment & Modeling:** TextBlob polarity scoring, stratified train/test split, and a `scikit-learn` / `imbalanced-learn` pipeline (`TfidfVectorizer` → `SMOTE` → `LogisticRegression`) tuned with `GridSearchCV`.
- **Feature Explainability:** Prints the top weighted unigrams/bigrams per sentiment class.
- **Interactive Dashboard (`app.py`):** Dynamically computes sentiment distribution, polarity histograms, keyword frequency, mean TF-IDF charts, and includes a live text sentiment tester. Automatically falls back to a clearly labeled **Demo Mode** (15 built-in sample posts) when `reddit_dataset.csv` is not present.

## Project Structure

- `social_media_trend_tracker.ipynb` — Collection, cleaning, trend analysis, and ML pipeline.
- `app.py` — Streamlit + Plotly interactive analytics dashboard.
- `requirements.txt` — Python dependencies.
- `.env.example` — Template for `RAPIDAPI_KEY`.

## Setup & Run

```bash
pip install -r requirements.txt
```

### 1. Run the Dashboard (Instant Demo Mode or With Your CSV)

```bash
streamlit run app.py
```

### 2. Collect Live Reddit Data (Optional)

Set your RapidAPI key in the environment (copy `.env.example` for reference — never commit real keys):

```powershell
# PowerShell
$env:RAPIDAPI_KEY="your_rapidapi_key_here"
jupyter notebook social_media_trend_tracker.ipynb
```

Once `reddit_dataset.csv` is generated, relaunch `streamlit run app.py` and the dashboard switches from Demo Mode to your collected dataset automatically.

## Note on Evaluation

The notebook prototype pseudo-labels comments with TextBlob polarity and evaluates a Logistic Regression baseline trained on those labels. Replacing pseudo-labels with human-annotated data and collecting more negative examples is recommended before production use.

## Optional Deployment

You can deploy `app.py` for free on [Streamlit Community Cloud](https://share.streamlit.io/) directly from this repository (add `RAPIDAPI_KEY` in Secrets only if extending the app to fetch live API data).
