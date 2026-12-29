import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from textblob import TextBlob

URL_RE = re.compile(r"http\S+|www\.\S+")
MENTION_RE = re.compile(r"[@u]/[A-Za-z0-9_-]+|@[A-Za-z0-9_]+")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")

SENTIMENT_COLORS = {
    "Positive": "#2E8B57",
    "Negative": "#DC143C",
    "Neutral": "#4682B4",
}

DEMO_POSTS = [
    {"post_id": "demo-1", "text": "Open source AI tools are making machine learning super easy and exciting to build with!"},
    {"post_id": "demo-2", "text": "Love how clean the new Python release notes are, great performance improvements."},
    {"post_id": "demo-3", "text": "Mod tools keep breaking after the latest update, very frustrating experience."},
    {"post_id": "demo-4", "text": "Documentation for the new API endpoint has been published for developers."},
    {"post_id": "demo-5", "text": "Amazing community turnout at the data science meetup this weekend!"},
    {"post_id": "demo-6", "text": "Server outage delayed our deployment pipeline for hours today. Terrible downtime."},
    {"post_id": "demo-7", "text": "Comparing TF-IDF with transformer embeddings for short social media comments."},
    {"post_id": "demo-8", "text": "Great tutorial on handling imbalanced datasets using SMOTE and stratified splits."},
    {"post_id": "demo-9", "text": "Pricing changes are disappointing and hurt small independent developers."},
    {"post_id": "demo-10", "text": "Weekly engineering thread is now open for questions and project feedback."},
    {"post_id": "demo-11", "text": "Fast search indexing and cleaner UI make the dashboard genuinely pleasant to use."},
    {"post_id": "demo-12", "text": "Confusing error messages make debugging harder than it needs to be."},
    {"post_id": "demo-13", "text": "New benchmark results evaluate accuracy, precision, and macro F1 across models."},
    {"post_id": "demo-14", "text": "Really impressed by how reliably the automated pipeline processes daily updates!"},
    {"post_id": "demo-15", "text": "No major changes announced in this week's maintenance release."},
]


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = URL_RE.sub(" ", text)
    cleaned = MENTION_RE.sub(" ", cleaned)
    cleaned = NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def analyze_sentiment(text: str) -> tuple[str, float]:
    polarity = float(TextBlob(text).sentiment.polarity)
    if polarity > 0.1:
        return "Positive", polarity
    if polarity < -0.1:
        return "Negative", polarity
    return "Neutral", polarity


def load_dataset(csv_path: Path = Path("reddit_dataset.csv")) -> tuple[pd.DataFrame, bool]:
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "text" not in df.columns:
            raise ValueError(f"{csv_path} must contain a 'text' column.")
        is_demo = False
    else:
        df = pd.DataFrame(DEMO_POSTS)
        is_demo = True

    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["cleaned_text"] = df["text"].map(clean_text)
    df = df[df["cleaned_text"].str.len() > 0].reset_index(drop=True)

    results = df["cleaned_text"].map(analyze_sentiment)
    df["sentiment"] = results.map(lambda r: r[0])
    df["polarity"] = results.map(lambda r: r[1])
    return df, is_demo


def compute_top_keywords(texts: pd.Series, top_n: int = 12) -> pd.DataFrame:
    tokens = []
    for line in texts:
        for word in line.split():
            if len(word) > 2 and word not in ENGLISH_STOP_WORDS:
                tokens.append(word)
    if not tokens:
        return pd.DataFrame(columns=["keyword", "count"])
    counts = pd.Series(tokens).value_counts().head(top_n).reset_index()
    counts.columns = ["keyword", "count"]
    return counts


def compute_tfidf_terms(texts: pd.Series, top_n: int = 12) -> pd.DataFrame:
    if len(texts) < 2:
        return pd.DataFrame(columns=["term", "mean_tfidf"])
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2000)
    matrix = vectorizer.fit_transform(texts)
    scores = matrix.mean(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    top_df = (
        pd.DataFrame({"term": terms, "mean_tfidf": scores})
        .sort_values("mean_tfidf", ascending=False)
        .head(top_n)
    )
    return top_df


def main() -> None:
    st.set_page_config(page_title="Social Media Trend Tracker", layout="wide")
    st.title("Social Media Trend Tracker")
    st.caption("NLP sentiment analysis, keyword trends, and TF-IDF insights")

    df, is_demo = load_dataset()
    if is_demo:
        st.info(
            "**Demo Mode:** `reddit_dataset.csv` was not found, so the dashboard is running on "
            "15 built-in sample posts. Run `social_media_trend_tracker.ipynb` with your "
            "`RAPIDAPI_KEY` to generate `reddit_dataset.csv` and analyze live Reddit data."
        )

    st.sidebar.header("Navigation")
    view = st.sidebar.radio(
        "Choose View",
        ["Overview", "Trending Keywords", "Live Sentiment Tester", "Dataset"],
    )

    if view == "Overview":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Posts", len(df))
        c2.metric("Positive", int((df["sentiment"] == "Positive").sum()))
        c3.metric("Neutral", int((df["sentiment"] == "Neutral").sum()))
        c4.metric("Negative", int((df["sentiment"] == "Negative").sum()))

        col1, col2 = st.columns(2)
        with col1:
            counts = df["sentiment"].value_counts().reset_index()
            counts.columns = ["sentiment", "count"]
            fig = px.pie(
                counts,
                values="count",
                names="sentiment",
                title="Sentiment Distribution (TextBlob)",
                color="sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                hole=0.4,
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig_hist = px.histogram(
                df,
                x="polarity",
                nbins=15,
                color="sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                title="Polarity Score Distribution",
            )
            fig_hist.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_hist, use_container_width=True)

    elif view == "Trending Keywords":
        col1, col2 = st.columns(2)
        with col1:
            kw_df = compute_top_keywords(df["cleaned_text"])
            fig_kw = px.bar(
                kw_df.sort_values("count"),
                x="count",
                y="keyword",
                orientation="h",
                title="Top Keywords (Frequency)",
                color="count",
                color_continuous_scale="Teal",
            )
            fig_kw.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_kw, use_container_width=True)

        with col2:
            tfidf_df = compute_tfidf_terms(df["cleaned_text"])
            fig_tfidf = px.bar(
                tfidf_df.sort_values("mean_tfidf"),
                x="mean_tfidf",
                y="term",
                orientation="h",
                title="Top Unigrams & Bigrams (Mean TF-IDF)",
                color="mean_tfidf",
                color_continuous_scale="Viridis",
            )
            fig_tfidf.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_tfidf, use_container_width=True)

    elif view == "Live Sentiment Tester":
        st.subheader("Test Custom Text")
        user_text = st.text_area(
            "Enter a social media post or comment:",
            "Open source AI tools are making analytics much faster and easier!",
        )
        if user_text.strip():
            cleaned = clean_text(user_text)
            label, polarity = analyze_sentiment(cleaned)
            st.metric("Predicted Sentiment", label, f"Polarity: {polarity:.3f}")
            st.caption(f"Cleaned text: `{cleaned}`")

    else:
        st.subheader("Processed Posts")
        st.dataframe(
            df[["post_id", "text", "sentiment", "polarity"]] if "post_id" in df.columns else df,
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
