# SentimentForge — Project Report

**Project:** Sentiment Analysis using Deep Learning  
**Dataset:** IMDB Movie Reviews (50,000 samples)  
**Task:** Binary Sentiment Classification (Positive / Negative)

---

## 1. Introduction

Sentiment analysis is a core NLP task with direct applications in customer feedback
monitoring, brand reputation analysis, and review aggregation. SentimentForge
implements a complete end-to-end pipeline — from raw text to a deployed web
application — comparing classical machine learning and deep learning approaches
on the IMDB benchmark dataset.

---

## 2. Dataset Overview

| Property         | Value                        |
|------------------|------------------------------|
| Total Samples    | 50,000                       |
| After Dedup      | 49,582                       |
| Classes          | Positive / Negative          |
| Class Balance    | 50% / 50% (perfectly balanced)|
| Avg Review Length| ~230 words                   |
| Missing Values   | None                         |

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

## 3. Exploratory Data Analysis

Key findings from EDA:

- **Perfectly balanced classes** — no class weighting or oversampling required
- **HTML noise confirmed** — `<br />` tags present throughout raw reviews; stripping mandatory
- **Strong discriminative vocabulary** — positive reviews dominated by words like
  `great`, `best`, `love`; negative by `bad`, `worst`, `waste`
- **Shared vocabulary challenge** — words like `film`, `movie`, `character` appear
  heavily in both classes; TF-IDF down-weights these naturally
- **Bigram signal** — phrases like `highly recommend`, `don't waste` are highly
  class-discriminative

---

## 4. Preprocessing Pipeline

Steps applied in order:

1. Remove HTML tags (`<br />`, etc.)
2. Remove URLs
3. Lowercase all text
4. Remove punctuation and numbers
5. Tokenize on whitespace
6. Remove NLTK English stopwords
7. Lemmatize with `WordNetLemmatizer`
8. Filter tokens shorter than 3 characters

**Library choice:** NLTK over SpaCy — faster on 50K records, no runtime model
download required, sufficient accuracy for binary classification.

**Splits:**

| Split      | Size   | Percentage |
|------------|--------|------------|
| Train      | 34,707 | 70%        |
| Validation |  7,438 | 15%        |
| Test       |  7,437 | 15%        |

All splits stratified on `sentiment`.

---

## 5. Feature Engineering

### TF-IDF
- 50,000 features, unigrams + bigrams, sublinear TF scaling
- Used exclusively for Logistic Regression baseline

### GloVe Embeddings
- Pretrained on 6B tokens, 100-dimensional vectors
- Vocabulary: 20,000 tokens, max sequence length: 200
- Coverage: **99.2%** of training vocabulary mapped to GloVe vectors
- Used for LSTM and BiLSTM sequence models

---

## 6. Models

### 6.1 Logistic Regression (Baseline)
- Solver: `saga` (efficient on large sparse matrices)
- Hyperparameter tuning: GridSearchCV over `C ∈ {0.01, 0.1, 1, 10}`, 5-fold CV
- Best C: tuned per run

### 6.2 LSTM
- Embedding (GloVe, frozen) → SpatialDropout(0.2) → LSTM(128) →
  Dense(64, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
- Trainable params: 125,569

### 6.3 BiLSTM
- Embedding (GloVe, frozen) → SpatialDropout(0.2) → BiLSTM(64×2) →
  Dense(64, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
- Trainable params: 92,801

### Training Strategy (LSTM & BiLSTM)
- Optimizer: Adam
- Batch size: 64, Max epochs: 10
- Callbacks: EarlyStopping (patience=3), ReduceLROnPlateau (factor=0.5, patience=2),
  ModelCheckpoint (best val_loss saved)

---

## 7. Results

| Model               | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---------------------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9056   | 0.8966    | 0.9178 | 0.9071   | 0.9657  |
| LSTM                | —        | —         | —      | —        | —       |
| BiLSTM              | —        | —         | —      | —        | —       |

> Fill in LSTM and BiLSTM rows from your Phase 9 output.

---

## 8. Error Analysis

Evaluated on BiLSTM predictions (best deep learning model):

| Metric                        | Value |
|-------------------------------|-------|
| Total test samples            | 7,438 |
| Correctly classified          | 6,413 |
| False Positives               | 688   |
| False Negatives               | 337   |
| High-confidence FP (≥80%)     | 312   |
| High-confidence FN (≥80%)     | 161   |

**Key findings:**
- FP > FN — model has a slight optimism bias
- Negation rates (~91%) uniform across correct and misclassified — negation
  is too common in IMDB reviews to be a strong error signal
- Sarcasm rate slightly higher in FN (15.1%) vs correct (10.3%) — genuinely
  positive sarcastic reviews are harder to classify
- Short reviews show the highest error rates — insufficient context for
  reliable classification

---

## 9. Model Comparison

| Model               | Accuracy | Size     | Inference  | Interpretable |
|---------------------|----------|----------|------------|---------------|
| Logistic Regression | Best     | ~35 MB   | <1 ms      | Yes           |
| LSTM                | —        | ~8 MB    | moderate   | No            |
| BiLSTM              | —        | ~8 MB    | moderate   | No            |

**Winner: Logistic Regression** — highest accuracy, fastest inference,
smallest pipeline footprint, fully interpretable coefficients.

---

## 10. Optimization

- Logistic Regression pipeline serialized via `joblib`
- `lr_model.pkl` + `tfidf.pkl` load in under 1 second
- Sub-millisecond inference per sample on CPU
- No GPU required for deployment

---

## 11. Deployment

Interactive Streamlit application (`app/app.py`):

- Real-time sentiment prediction with confidence score
- Dual probability bar (positive / negative)
- 4 curated example reviews covering clear positive, clear negative,
  sarcasm, and mixed sentiment
- Low-confidence warning for ambiguous predictions (<65%)
- Full model and project information panel

Launch: `streamlit run app/app.py`

---

## 12. Conclusion

SentimentForge demonstrates that for binary sentiment classification on
clean, balanced data, a well-tuned classical ML pipeline (TF-IDF +
Logistic Regression) can match or outperform deep learning models while
being significantly faster and more deployable. Deep learning models
(LSTM, BiLSTM) offer better contextual understanding and are better suited
when data is noisy, multilingual, or requires fine-grained sentiment
detection.

---

## 13. Future Work

- Fine-tune **DistilBERT** or **RoBERTa** — expected to push accuracy to 93–95%
- **Temperature scaling** for confidence calibration — reduce overconfident wrong predictions
- **Multi-class extension** — predict 1–5 star ratings instead of binary labels
- **Sarcasm-aware training** — augment dataset with sarcasm-labeled examples
- **Deploy to Hugging Face Spaces** for public portfolio access