"""VADER Powered Sentiment Analyzer -- Streamlit UI.

Run locally with::

    streamlit run app.py

Tab 1 analyzes a single piece of text and shows a colour-coded label plus the
four VADER scores as metrics. Tab 2 accepts a CSV upload (with a ``text``
column), scores every row, shows a results table and a summary bar chart, and
lets you download the scored CSV.
"""

import pandas as pd
import streamlit as st

from sentiment import analyze_sentiment

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VADER Sentiment Analyzer",
    page_icon="💬",
    layout="centered",
)

st.title("💬 VADER Powered Sentiment Analyzer")
st.caption(
    "Rule-based sentiment analysis with VADER "
    "(Valence Aware Dictionary and sEntiment Reasoner)."
)

# Colours used to highlight the predicted label (green / red / gray).
LABEL_COLORS = {
    "Positive": "#1a9850",
    "Negative": "#d73027",
    "Neutral": "#6c757d",
}


def show_score_metrics(scores):
    """Display the four VADER scores as a row of Streamlit metrics."""
    col_pos, col_neu, col_neg, col_comp = st.columns(4)
    col_pos.metric("Positive", f"{scores['pos']:.3f}")
    col_neu.metric("Neutral", f"{scores['neu']:.3f}")
    col_neg.metric("Negative", f"{scores['neg']:.3f}")
    col_comp.metric("Compound", f"{scores['compound']:.3f}")


def show_label_banner(label):
    """Render a large, colour-coded banner for the predicted label."""
    color = LABEL_COLORS[label]
    st.markdown(
        f"""
        <div style="background-color:{color};padding:16px;border-radius:8px;
                    text-align:center;margin-bottom:8px;">
            <span style="color:white;font-size:26px;font-weight:700;">{label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_single, tab_batch = st.tabs(["✍️ Single Text", "📄 Batch CSV"])

# --- Tab 1: single text ----------------------------------------------------
with tab_single:
    st.subheader("Analyze a single piece of text")

    user_text = st.text_area(
        "Enter or paste text below:",
        height=160,
        placeholder="e.g. I absolutely love this product, it works great!",
    )

    if st.button("Analyze", type="primary"):
        if not user_text.strip():
            st.warning("Please enter some text to analyze.")
        else:
            scores = analyze_sentiment(user_text)
            show_label_banner(scores["label"])
            show_score_metrics(scores)

            with st.expander("What do these scores mean?"):
                st.markdown(
                    "- **pos / neu / neg** are the proportions of the text that "
                    "VADER judged positive, neutral, and negative (they sum to 1).\n"
                    "- **compound** is a single normalised score from -1 (most "
                    "negative) to +1 (most positive).\n"
                    "- Label rule: **compound ≥ 0.05 → Positive**, "
                    "**≤ -0.05 → Negative**, otherwise **Neutral**."
                )

# --- Tab 2: batch CSV ------------------------------------------------------
with tab_batch:
    st.subheader("Analyze a CSV file")
    st.write(
        "Upload a CSV that contains a **`text`** column. "
        "Every row will be scored, summarised, and made available to download."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        # Read the upload defensively so a malformed file gives a clear message.
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as exc:  # noqa: BLE001 - surface any parse error to the user
            st.error(f"Could not read the CSV file: {exc}")
            df = None

        if df is not None and "text" not in df.columns:
            st.error("The CSV must contain a column named 'text'.")
        elif df is not None:
            # Score every row. Each call returns a dict; build a tidy frame.
            score_rows = df["text"].apply(analyze_sentiment)
            scores_df = pd.DataFrame(list(score_rows))

            # Join the original columns with the new scores and label.
            results_df = pd.concat(
                [df.reset_index(drop=True), scores_df], axis=1
            )

            st.success(f"Analyzed {len(results_df):,} rows.")
            st.dataframe(results_df, use_container_width=True)

            # Summary bar chart of sentiment counts (fixed, readable ordering).
            st.subheader("Sentiment distribution")
            counts = (
                results_df["label"]
                .value_counts()
                .reindex(["Positive", "Neutral", "Negative"])
                .fillna(0)
                .astype(int)
            )
            st.bar_chart(counts)

            # Let the user download the scored results.
            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download results as CSV",
                data=csv_bytes,
                file_name="sentiment_results.csv",
                mime="text/csv",
            )
    else:
        st.info("Tip: try the included `data/sample_reviews.csv` to see it in action.")
