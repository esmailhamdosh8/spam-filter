# SMS Spam Filter

A small, end-to-end spam classifier for text messages, built on the Kaggle [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset). It cleans the data, compares three TF-IDF models with cross-validation, evaluates the best one on a held-out test set, and exposes a validated `SpamFilter` class for predictions.

## Features

- **Careful data cleaning**: drops empty rows, removes texts that appear with conflicting labels, and de-duplicates the rest.
- **Spam-aware text normalization**: URLs, currency symbols and long numbers (phone numbers, shortcodes) become `urltoken`, `moneytoken` and `longnumbertoken`, so the model can learn them as signals.
- **TF-IDF features** with unigrams and bigrams, `min_df=2` and sublinear term frequency.
- **Three candidate models**, compared fairly with stratified 5-fold cross-validation:
  | Model | Notes |
  |---|---|
  | Multinomial Naive Bayes | `alpha=0.1` |
  | Logistic Regression | `C=10`, `class_weight="balanced"` |
  | Linear SVM | `C=0.5`, `class_weight="balanced"`, wrapped in `CalibratedClassifierCV` for probabilities |
- **Leak-free evaluation**: the model is chosen on the training split only; the test split is used once. The saved model is then retrained on all data.
- **Safe inference API** with input validation and a configurable decision threshold.

## Project structure

```
.
├── spamfilter/
│   ├── __init__.py       # exports SpamFilter
│   ├── data.py           # load_raw, clean, load_dataset
│   ├── model.py          # normalize_text, make_vectorizer, build_candidates
│   ├── train.py          # train(): CV, model selection, test evaluation, saving
│   └── classifier.py     # SpamFilter: load, predict, predict_many
├── data/raw/spam.csv     # Kaggle dataset (not included)
├── models/               # created by training: model.joblib, metrics.json
├── demo.py               # script demo of every function
```

## Setup

pip3 install -r requirements.txt

Download `spam.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place it at `data/raw/spam.csv`. Both the Kaggle layout (`v1`/`v2` columns) and a plain `label`/`text` layout are accepted.

## Train

```python
from spamfilter.train import train

train(
    csv_path="data/raw/spam.csv",
    out_dir="models",
    model_file_name="model.joblib",
    metrics_file_name="metrics.json",
    threshold=0.5,   # spam if P(spam) >= threshold
    test_size=0.2,
    cv_folds=5,
    seed=42,
)
```

This writes the trained model bundle to `models/model.joblib` and the cross-validation and test metrics (precision, recall, F1, average precision, confusion matrix) to `models/metrics.json`.

## Predict

```python
from spamfilter import SpamFilter

sf = SpamFilter.load("models/model.joblib")

sf.predict("URGENT! Call 09061234567 to collect your free holiday")
# {'label': 'spam', 'is_spam': True, 'spam_probability': 0.99}

sf.predict_many(["Running late, see you at 7", "You won a £500 gift card!"])
```

Each result contains `label`, `is_spam` and `spam_probability`. Inputs are validated: empty or whitespace-only text, non-strings, and texts over 5,000 characters raise a `ValueError`.

## How it works

1. **Clean**: normalize labels and whitespace, drop empty texts, drop texts with conflicting labels, then remove exact duplicates.
2. **Normalize**: lowercase, then replace URLs, currency symbols and 5+ digit numbers with placeholder tokens.
3. **Vectorize**: TF-IDF over unigrams and bigrams, fitted inside each pipeline so no information leaks from validation or test data.
4. **Select**: stratified 5-fold cross-validation on the training split; the best model by F1 wins.
5. **Evaluate**: fit on the training split, score once on the test split.
6. **Ship**: retrain the winner on all data and save it together with its threshold and metrics.

## Notes

- `class_weight="balanced"` raises recall on the rarer spam class and shifts probabilities upward, so the best threshold may not be 0.5. Tune it on validation data if false positives (real messages flagged as spam) matter more to you than missed spam.
- Models are saved with `joblib` (pickle). Only load model files you trust, and load them with the same scikit-learn version used for training.

## Dataset

[SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (UCI / Kaggle): a labelled set of roughly 5,500 English SMS messages, about 13% of them spam.
