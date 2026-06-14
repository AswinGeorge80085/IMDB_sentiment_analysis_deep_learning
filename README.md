# 🎬 SentimentForge — Sentiment Analysis using Deep Learning

A production-quality NLP project performing binary sentiment classification
on the IMDB Movie Reviews dataset, comparing classical ML and deep learning approaches.

---

## Features

- End-to-end text preprocessing pipeline (HTML removal, lemmatization, stopword filtering)
- TF-IDF feature extraction with unigrams and bigrams (50,000 features)
- Pretrained GloVe 100D word embeddings — **99.2% vocab coverage**
- Logistic Regression baseline — **90.56% accuracy, 0.9657 ROC-AUC**
- Deep learning models: LSTM and BiLSTM with frozen GloVe embeddings
- Statistical model comparison via **McNemar's Hypothesis Test**
- Comprehensive evaluation: Accuracy, Precision, Recall, F1, ROC-AUC
- Error analysis: False positives, false negatives, sarcasm & negation patterns
- Model optimization via joblib serialization — sub-millisecond inference, no GPU required
- Interactive **Streamlit** web application for real-time sentiment prediction

---

## Project Structure

```
imdb main/
├── data/
│   ├── glove.6B.100d.txt
│   └── IMDB Dataset.csv
├── models/
│   └── saved/
│       ├── bilstm_best.keras
│       ├── lstm_best.keras
│       ├── lr_model.pkl
│       └── tfidf.pkl
├── senti_env/
├── app.py
├── main.ipynb
├── README.md
└── requirements.txt
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/SentimentForge.git
cd SentimentForge

# 2. Create and activate virtual environment
python -m venv senti_env
source senti_env/bin/activate        # Linux/Mac
senti_env\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK data (run once)
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"

# 5. Place data files in data/
#    - IMDB Dataset.csv      → https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
#    - glove.6B.100d.txt     → https://nlp.stanford.edu/projects/glove/
```

---

## Usage

### Run the Notebook
Open `main.ipynb` in PyCharm or Jupyter and run cells top to bottom.

### Launch Web App
```bash
streamlit run app.py
```
Navigate to `http://localhost:8501`

---

## Dataset Overview

| Property          | Value                         |
|-------------------|-------------------------------|
| Total Samples     | 50,000                        |
| After Dedup       | 49,582                        |
| Classes           | Positive / Negative           |
| Class Balance     | 50% / 50% (perfectly balanced)|
| Avg Review Length | ~230 words                    |
| Missing Values    | None                          |

---

## Preprocessing Pipeline

Steps applied in order:

1. Remove HTML tags (`<br />`, etc.)
2. Remove URLs
3. Lowercase all text
4. Remove punctuation and numbers
5. Tokenize on whitespace
6. Remove NLTK English stopwords
7. Lemmatize with `WordNetLemmatizer`
8. Filter tokens shorter than 3 characters

**Library choice:** NLTK over SpaCy — faster on 50K records, no runtime model download required.

**Dataset Splits:**

| Split      | Size   | Percentage |
|------------|--------|------------|
| Train      | 34,707 | 70%        |
| Validation |  7,438 | 15%        |
| Test       |  7,437 | 15%        |

All splits stratified on `sentiment`.

---

## Feature Engineering

### TF-IDF
- 50,000 features, unigrams + bigrams, sublinear TF scaling
- Fitted on training set only — no data leakage
- Used exclusively for Logistic Regression baseline

### GloVe Embeddings
- Pretrained on 6B tokens, 100-dimensional vectors
- Vocabulary: 20,000 tokens, max sequence length: 200
- Coverage: **99.2%** of training vocabulary mapped to GloVe vectors (19,835 hits / 164 misses)
- Used for LSTM and BiLSTM sequence models

---

## Models

### Logistic Regression (Baseline)
- Solver: `saga` — efficient on large sparse TF-IDF matrices
- Hyperparameter tuning: GridSearchCV over `C ∈ {0.01, 0.1, 1, 10}`, 5-fold CV, F1 scoring

### LSTM
- Architecture: Embedding (GloVe, frozen) → SpatialDropout(0.2) → LSTM(128) → Dense(64, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
- Trainable params: 125,569 | Non-trainable: 2,000,000

### BiLSTM
- Architecture: Embedding (GloVe, frozen) → SpatialDropout(0.2) → BiLSTM(64×2) → Dense(64, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
- Trainable params: 92,801 | Non-trainable: 2,000,000

### Training Strategy (LSTM & BiLSTM)
- Optimizer: Adam | Batch size: 64 | Max epochs: 10
- EarlyStopping (patience=3, restores best weights)
- ReduceLROnPlateau (factor=0.5, patience=2, min_lr=1e-6)
- ModelCheckpoint (saves best val_loss epoch)

---

## Results

| Model               | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---------------------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9056   | 0.8966    | 0.9178 | 0.9071   | 0.9657  |
| LSTM                | 0.8256   | 0.7555    | 0.6798 | 0.7179   | 0.7578  |
| BiLSTM              | 0.8635   | 0.8312    | 0.9097 | 0.8606   | 0.9496  |


---

## Error Analysis

Evaluated on BiLSTM predictions:

| Metric                    | Value |
|---------------------------|-------|
| Total test samples        | 7,438 |
| Correctly classified      | 6,413 |
| False Positives           | 688   |
| False Negatives           | 337   |
| High-confidence FP (≥80%) | 312   |
| High-confidence FN (≥80%) | 161   |

**Key findings:**
- FP > FN — model has a slight optimism bias; more likely to incorrectly predict *positive*
- Negation rate (~91%) is uniform across FP, FN, and correct — not a strong error differentiator
- Sarcasm rate higher in FN (15.1% vs 10.3%) — sarcastic positive reviews are the hardest failure mode
- 312 high-confidence FPs indicate overconfidence on a meaningful subset of negative reviews

---

## Hypothesis Testing — McNemar's Test

| Comparison     | Chi-Squared | p-value  | Significant | Winner              |
|----------------|-------------|----------|-------------|---------------------|
| LR vs BiLSTM   | 121.5102    | 0.000000 | Yes         | Logistic Regression |
| LR vs LSTM     | 173.1687    | 0.000000 | Yes         | Logistic Regression |
| LSTM vs BiLSTM | 12.4261     | 0.000423 | Yes         | BiLSTM              |

All three comparisons are statistically significant (α = 0.05).
**Logistic Regression is the statistically confirmed best model.**
BiLSTM is statistically better than LSTM.

---

## Model Comparison

| Rank | Model               | Accuracy | Size    | Inference  | Interpretable |
|------|---------------------|----------|---------|------------|---------------|
| 🥇 1st | Logistic Regression | 90.56%   | ~35 MB  | < 1 ms     | Yes           |
| 🥈 2nd | BiLSTM              | 86.35%   | ~8 MB   | moderate   | No            |
| 🥉 3rd | LSTM                | 81.45%   | ~8 MB   | moderate   | No            |

---

## Optimization

- Logistic Regression pipeline serialized via `joblib` (`lr_model.pkl` + `tfidf.pkl`)
- Sub-millisecond inference per sample on CPU
- Lossless serialization — predictions match original exactly
- No GPU required for deployment

---

## Deployment

Interactive Streamlit application (`app.py`):

- Real-time sentiment prediction with confidence score
- Dual probability bar (positive / negative)
- 4 curated example reviews: clear positive, clear negative, sarcasm, mixed sentiment
- Low-confidence warning for ambiguous predictions (< 65%)
- Model information and project info panel

```bash
streamlit run app.py
```

---

## Conclusion

SentimentForge demonstrates that for binary sentiment classification on clean, balanced data,
a well-tuned classical ML pipeline (TF-IDF + Logistic Regression) can match or outperform
deep learning models while being significantly faster and more deployable.

McNemar's test statistically confirms Logistic Regression as the superior model (p ≈ 0.000
vs both LSTM and BiLSTM). Deep learning models underperform likely due to training set size
(~35K samples) and frozen embeddings. A fine-tuned transformer (DistilBERT / RoBERTa) would
likely push accuracy to 93–95% and reverse this trend.

---

## Future Work

- Fine-tune **DistilBERT** or **RoBERTa** — expected to push accuracy to 93–95%
- **Temperature scaling** for confidence calibration — reduce overconfident wrong predictions
- **Multi-class extension** — predict 1–5 star ratings instead of binary labels
- **Sarcasm-aware training** — augment dataset with sarcasm-labeled examples
- **Deploy to Hugging Face Spaces** for public portfolio access

---

## Dataset

[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) — Kaggle, Lakshmi Prasanna

---
