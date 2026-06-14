"""
SentimentForge — Streamlit Deployment
Run: streamlit run app/app.py
"""

import re
import joblib
import nltk
import streamlit as st
import numpy as np

nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Constants ────────────────────────────────────────────────────────────────
MODEL_PATH  = "models/saved/lr_model.pkl"
TFIDF_PATH  = "models/saved/tfidf.pkl"
STOP_WORDS  = set(stopwords.words("english"))
LEMMATIZER  = WordNetLemmatizer()

EXAMPLE_REVIEWS = {
    "Positive — Clear":
        "This movie was absolutely wonderful. The acting was superb and the story kept me engaged throughout. Highly recommended!",
    "Negative — Clear":
        "Terrible film. Boring plot, awful acting, and a complete waste of time. I regret watching it.",
    "Negative — Sarcasm":
        "Oh great, another predictable superhero movie. Because we definitely needed the 15th one of those.",
    "Positive — Mixed":
        "The first half was slow and a bit confusing, but the second half completely redeemed it. Overall a solid watch.",
}

# ── Load Pipeline ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)
    return model, tfidf

# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)

# ── Prediction ────────────────────────────────────────────────────────────────
def predict(text: str, model, tfidf) -> tuple:
    cleaned  = preprocess(text)
    vector   = tfidf.transform([cleaned])
    prob     = model.predict_proba(vector)[0]
    label    = "Positive 😊" if prob[1] >= 0.5 else "Negative 😞"
    confidence = max(prob) * 100
    return label, confidence, prob[1]

# ── UI ────────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="SentimentForge",
        page_icon="🎬",
        layout="wide"
    )

    model, tfidf = load_pipeline()

    # Header
    st.title("🎬 SentimentForge")
    st.markdown("**Sentiment Analysis on Movie Reviews** — Powered by Logistic Regression + TF-IDF")
    st.divider()

    # Layout
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Analyze a Review")

        # Example selector
        example_choice = st.selectbox(
            "Load an example review (optional):",
            options=["— type your own —"] + list(EXAMPLE_REVIEWS.keys())
        )

        default_text = EXAMPLE_REVIEWS.get(example_choice, "")
        review_input = st.text_area(
            "Enter a movie review:",
            value=default_text,
            height=180,
            placeholder="Type or paste a movie review here..."
        )

        analyze_btn = st.button("Analyze Sentiment", type="primary")

        if analyze_btn:
            if not review_input.strip():
                st.warning("Please enter a review before analyzing.")
            elif len(review_input.strip().split()) < 3:
                st.warning("Review is too short. Please enter at least a few words.")
            else:
                try:
                    label, confidence, pos_prob = predict(review_input, model, tfidf)

                    st.divider()
                    res_col1, res_col2 = st.columns(2)

                    with res_col1:
                        color = "green" if "Positive" in label else "red"
                        st.markdown(f"### Prediction: :{color}[{label}]")

                    with res_col2:
                        st.metric("Confidence", f"{confidence:.1f}%")

                    # Confidence bar
                    st.markdown("**Sentiment Probability**")
                    prob_col1, prob_col2 = st.columns(2)
                    prob_col1.progress(float(pos_prob),          text=f"Positive: {pos_prob*100:.1f}%")
                    prob_col2.progress(float(1 - pos_prob),      text=f"Negative: {(1-pos_prob)*100:.1f}%")

                    # Confidence note
                    if confidence < 65:
                        st.info("⚠️ Low confidence — review may contain mixed or sarcastic sentiment.")

                except Exception as e:
                    st.error(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()