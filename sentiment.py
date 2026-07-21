"""Core VADER sentiment logic.

This single module holds the classification logic so that the Streamlit app
(``app.py``), the quick test script (``test_vader.py``), and the evaluation
script (``evaluate.py``) all share exactly the same behaviour. Keeping the
logic in one place is standard good practice: fix a rule once, and every part
of the project stays in sync.
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Creating the analyzer loads VADER's lexicon from disk, which is relatively
# expensive. We build it once at import time and reuse it for every call.
_analyzer = SentimentIntensityAnalyzer()

# Thresholds recommended by the VADER authors for the "compound" score.
# See: https://github.com/cjhutto/vaderSentiment#about-the-scoring
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05


def classify_compound(compound):
    """Turn a single compound score into a human-readable label.

    Args:
        compound: The VADER compound score, a float in the range [-1, 1].

    Returns:
        One of the strings "Positive", "Negative", or "Neutral".
    """
    if compound >= POSITIVE_THRESHOLD:
        return "Positive"
    if compound <= NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"


def analyze_sentiment(text):
    """Score a single piece of text with VADER.

    Args:
        text: The text to analyze. Non-string values (e.g. NaN from a CSV)
            are coerced to a string so the function never crashes on messy data.

    Returns:
        A dict with the four raw VADER scores plus the derived label::

            {
                "neg":      float,   # proportion of negative content
                "neu":      float,   # proportion of neutral content
                "pos":      float,   # proportion of positive content
                "compound": float,   # overall score in [-1, 1]
                "label":    str,     # "Positive" / "Negative" / "Neutral"
            }
    """
    # Guard against None / NaN / numbers so batch CSV processing is robust.
    text = "" if text is None else str(text)

    scores = _analyzer.polarity_scores(text)
    scores["label"] = classify_compound(scores["compound"])
    return scores
