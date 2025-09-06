# Spam Email/SMS Classifier (NLP + ML)

A clean, beginner-friendly project to classify **Spam** vs **Ham** messages using NLP and classic machine learning.

## Dataset Options
- **Recommended**: *SMS Spam Collection* (UCI / Kaggle).
  - UCI: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
  - Kaggle: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
- Or use any CSV with two columns:
  - `label` → values: `spam` or `ham`
  - `message` → the text

> A tiny demo file is included at `data/sample_data.csv` so you can run the pipeline immediately.

## Project Structure
```
spam_email_classifier/
├─ spam_classifier.py        # Main script (train + evaluate + visualize)
├─ requirements.txt          # Python dependencies
├─ README.md                 # This file
├─ data/
│  └─ sample_data.csv        # Tiny sample to test the pipeline
└─ outputs/                  # Saved figures & reports will appear here after running
```

## Quickstart

1) **Create a virtual environment (recommended)**
```
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

2) **Install dependencies**
```
pip install -r requirements.txt
```

3) **Run with the sample data**
```
python spam_classifier.py --data data/sample_data.csv
```

4) **Run with the UCI dataset**
- Download the `SMSSpamCollection` file and convert it to CSV (or load with the script's `--uci` flag).
- Example (auto-download + convert via the script):
```
python spam_classifier.py --uci
```

## What the script does
- **Preprocessing**: lowercase, URL/email/number/punctuation cleanup, tokenization, stopword removal.
- **Vectorization**: TF-IDF (default). You may choose CountVectorizer with a flag.
- **Models**: trains 4 models (MultinomialNB, Logistic Regression, Linear SVM, Random Forest).
- **Evaluation**: accuracy, precision, recall, F1-score; picks the **best by F1**.
- **Visualization**:
  - Word clouds for **spam** vs **ham** (falls back to top-word bar charts if `wordcloud` is unavailable).
  - Confusion matrix for the **best model**.
- **Artifacts** (saved to `outputs/`):
  - `spam_wordcloud.png`, `ham_wordcloud.png` (or bar charts)
  - `best_model_confusion_matrix.png`
  - `metrics_table.csv`

## Command Options
```
python spam_classifier.py --help
```
Key flags:
- `--data PATH` : path to CSV with `label,message` columns (default: `data/sample_data.csv`)
- `--uci` : auto-download and parse the UCI SMS Spam dataset
- `--vectorizer {tfidf,count}` : choose vectorizer (default: tfidf)
- `--test_size 0.2` : test split size (default 0.2)
- `--random_state 42` : reproducibility seed
- `--max_features 5000` : vocabulary size (default 5000)

## Results & Conclusions (with sample data)
The sample dataset is tiny and only for sanity checks. On a **real dataset** like UCI SMS Spam, you should see:
- **Strong performance** from **Linear SVM** or **Logistic Regression** with TF-IDF.
- **Naive Bayes** often competitive and very fast.
- **Random Forest** may lag slightly on sparse text features.

> Inspect `outputs/metrics_table.csv` and `outputs/best_model_confusion_matrix.png` after training to compare models and see error patterns.
