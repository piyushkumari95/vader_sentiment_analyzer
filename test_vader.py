"""Quick, standalone sanity check for the VADER sentiment logic.

Run it with::

    python test_vader.py

The goal is to confirm the core classification behaves sensibly *before*
wiring it into the Streamlit UI. The sample sentences deliberately include
cases VADER is specifically built to handle:

  * negation            -> "not good", "isn't bad"
  * punctuation / caps  -> "AMAZING!!!", exclamation-driven intensity
  * emoticons / slang   -> ":)", which VADER understands out of the box

Each line prints the raw scores and the predicted label next to a
human-expected label, so any surprising result is easy to spot.
"""

from sentiment import analyze_sentiment

# (sentence, expected_label) pairs. The expected label is what a reasonable
# person would assign; VADER should agree on these clear-cut examples.
SAMPLES = [
    ("I love this product, it works great!", "Positive"),
    ("This is the worst experience I have ever had.", "Negative"),
    ("The package arrived on Tuesday afternoon.", "Neutral"),
    ("The movie was not good at all.", "Negative"),            # negation
    ("OMG this is AMAZING!!! :)", "Positive"),                 # caps + punctuation + emoticon
    ("Honestly, it isn't bad, but it isn't great either.", "Neutral"),  # double negation
    ("Terrible service, I am never coming back!!!", "Negative"),        # punctuation-heavy
]


def main():
    print("=" * 72)
    print("VADER sentiment quick test")
    print("=" * 72)

    passed = 0
    for text, expected in SAMPLES:
        scores = analyze_sentiment(text)
        predicted = scores["label"]
        match = predicted == expected
        passed += int(match)

        print(f"\nText      : {text}")
        print(
            "Scores    : "
            f"neg={scores['neg']:.3f}  "
            f"neu={scores['neu']:.3f}  "
            f"pos={scores['pos']:.3f}  "
            f"compound={scores['compound']:.3f}"
        )
        marker = "[MATCH]" if match else "[REVIEW]"
        print(f"Predicted : {predicted}  (expected {expected})  {marker}")

    print("\n" + "-" * 72)
    print(f"{passed}/{len(SAMPLES)} predictions matched the expected label.")
    print(
        "VADER is rule-based, so a '[REVIEW]' is a judgment call to inspect, "
        "not a program error."
    )


if __name__ == "__main__":
    main()
