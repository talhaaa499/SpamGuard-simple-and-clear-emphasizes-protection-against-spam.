#!/usr/bin/env python3
import argparse, os, re, sys, csv, io, zipfile, urllib.request, ssl, warnings
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")

# Optional: NLTK stopwords
STOPWORDS = set()
try:
    import nltk
    from nltk.corpus import stopwords
    try:
        STOPWORDS = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords")
        STOPWORDS = set(stopwords.words("english"))
except Exception:
    # Fallback minimal stopword list
    STOPWORDS = {"the","a","an","and","or","in","on","at","for","to","from","of","is","are","be","this","that","it","as","with","by","you","your"}

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        s = str(s)
    s = s.lower()
    # remove URLs and emails
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"\S+@\S+\.\S+", " ", s)
    # remove numbers
    s = re.sub(r"\d+", " ", s)
    # remove punctuation and non-letters
    s = re.sub(r"[^a-z\s]", " ", s)
    # tokenize + stopwords
    tokens = [t for t in s.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize columns
    cols = [c.strip().lower() for c in df.columns]
    df.columns = cols
    if "label" not in df.columns or "message" not in df.columns:
        raise ValueError("CSV must contain 'label' and 'message' columns")
    # normalize label values
    df["label"] = df["label"].str.strip().str.lower().map({"spam":"spam","ham":"ham","0":"ham","1":"spam"}).fillna(df["label"].str.strip().str.lower())
    return df[["label","message"]]

def download_uci_sms_dataset(out_csv_path: str) -> pd.DataFrame:
    """
    Downloads the UCI SMS Spam Collection and writes a normalized CSV to out_csv_path.
    """
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    print("Downloading UCI SMS Spam Collection...")
    # Some environments need an unverified context
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    response = urllib.request.urlopen(url, context=ctx)
    data = response.read()
    zf = zipfile.ZipFile(io.BytesIO(data))
    # file inside the zip
    raw_txt = zf.read("smsspamcollection/SMSSpamCollection").decode("utf-8", errors="ignore")
    # convert to csv
    rows = []
    for line in raw_txt.splitlines():
        parts = line.split("\t", 1)
        if len(parts) == 2:
            label, msg = parts
            rows.append({"label":label, "message":msg})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv_path, index=False)
    print(f"Saved normalized CSV to {out_csv_path} (rows={len(df)})")
    return df

def build_vectorizer(kind="tfidf", max_features=5000):
    if kind == "count":
        return CountVectorizer(max_features=max_features, ngram_range=(1,2))
    return TfidfVectorizer(max_features=max_features, ngram_range=(1,2))

def evaluate_models(X_train, X_test, y_train, y_test):
    models = {
        "MultinomialNB": MultinomialNB(),
        "LogisticRegression": LogisticRegression(max_iter=1000, n_jobs=None),
        "LinearSVM": LinearSVC(),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    }
    rows = []
    preds = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label="spam")
        rec = recall_score(y_test, y_pred, pos_label="spam")
        f1 = f1_score(y_test, y_pred, pos_label="spam")
        rows.append({"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})
        preds[name] = (model, y_pred)
    metrics_df = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    best_name = metrics_df.iloc[0]["model"]
    best_model, best_pred = preds[best_name]
    return metrics_df, best_name, best_model, best_pred

def plot_confusion_matrix(y_true, y_pred, outpath):
    cm = confusion_matrix(y_true, y_pred, labels=["ham","spam"])
    fig = plt.figure(figsize=(5,4))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.xticks([0,1], ["ham","spam"])
    plt.yticks([0,1], ["ham","spam"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)

def make_word_visuals(df, outdir, vectorizer_kind="tfidf"):
    # Try wordcloud; if not available, fall back to bar charts
    try:
        from wordcloud import WordCloud
        def wc(text, outpath, title):
            wc = WordCloud(width=800, height=400, background_color="white").generate(text)
            fig = plt.figure(figsize=(8,4))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.title(title)
            fig.savefig(outpath, dpi=150, bbox_inches="tight")
            plt.close(fig)
        spam_text = " ".join(df[df.label=="spam"].message.astype(str).tolist())
        ham_text  = " ".join(df[df.label=="ham"].message.astype(str).tolist())
        wc(spam_text, os.path.join(outdir,"spam_wordcloud.png"), "Spam Word Cloud")
        wc(ham_text,  os.path.join(outdir,"ham_wordcloud.png"),  "Ham Word Cloud")
        return ["spam_wordcloud.png","ham_wordcloud.png"]
    except Exception:
        # Fallback: show top weighted terms using vectorizer on each class
        print("wordcloud unavailable; falling back to bar charts of top terms.")
        vec = build_vectorizer(vectorizer_kind, max_features=5000)
        # Build tfidf on entire corpus to get vocabulary
        X = vec.fit_transform(df["message"].astype(str).tolist())
        vocab = np.array(vec.get_feature_names_out())
        # compute class-wise mean weights
        spam_mask = (df["label"].values == "spam")
        ham_mask  = (df["label"].values == "ham")
        spam_mean = X[spam_mask].mean(axis=0).A1
        ham_mean  = X[ham_mask].mean(axis=0).A1
        def bar_top(weights, title, outname):
            idx = np.argsort(weights)[-30:][::-1]
            terms = vocab[idx]
            vals = weights[idx]
            fig = plt.figure(figsize=(8,5))
            plt.barh(range(len(terms)), vals)
            plt.yticks(range(len(terms)), terms)
            plt.gca().invert_yaxis()
            plt.title(title)
            plt.tight_layout()
            fig.savefig(os.path.join(outdir, outname), dpi=150, bbox_inches="tight")
            plt.close(fig)
        bar_top(spam_mean, "Top Spam Terms", "spam_top_terms.png")
        bar_top(ham_mean, "Top Ham Terms",  "ham_top_terms.png")
        return ["spam_top_terms.png","ham_top_terms.png"]

def main():
    ap = argparse.ArgumentParser(description="Spam Email/SMS Classifier (NLP + ML)")
    ap.add_argument("--data", type=str, default="data/sample_data.csv", help="CSV with columns: label,message")
    ap.add_argument("--uci", action="store_true", help="Auto-download UCI SMS Spam dataset")
    ap.add_argument("--vectorizer", type=str, default="tfidf", choices=["tfidf","count"], help="Vectorizer type")
    ap.add_argument("--test_size", type=float, default=0.2, help="Test split size")
    ap.add_argument("--random_state", type=int, default=42, help="Random seed")
    ap.add_argument("--max_features", type=int, default=5000, help="Vocabulary size")
    args = ap.parse_args()

    outdir = "outputs"
    os.makedirs(outdir, exist_ok=True)

    # Load data
    if args.uci:
        os.makedirs("data", exist_ok=True)
        data_path = "data/uci_sms_spam.csv"
        if not os.path.exists(data_path):
            df = download_uci_sms_dataset(data_path)
        else:
            df = pd.read_csv(data_path)
    else:
        df = load_csv(args.data)

    # Clean text
    df["message"] = df["message"].astype(str).apply(clean_text)
    # Filter empty after cleaning
    df = df[df["message"].str.strip().astype(bool)].reset_index(drop=True)

    # Split
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=args.test_size, random_state=args.random_state, stratify=df["label"]
    )

    # Vectorize
    vectorizer = build_vectorizer(args.vectorizer, max_features=args.max_features)
    X_train = vectorizer.fit_transform(X_train_text.tolist())
    X_test  = vectorizer.transform(X_test_text.tolist())

    # Train & evaluate
    metrics_df, best_name, best_model, best_pred = evaluate_models(X_train, X_test, y_train.values, y_test.values)
    metrics_df.to_csv(os.path.join(outdir,"metrics_table.csv"), index=False)
    print("Model comparison:\n", metrics_df)

    # Confusion Matrix for best model
    cm_path = os.path.join(outdir,"best_model_confusion_matrix.png")
    plot_confusion_matrix(y_test.values, best_pred, cm_path)
    print(f"Saved confusion matrix to {cm_path}")

    # Word visuals
    vis_files = make_word_visuals(df, outdir, vectorizer_kind=args.vectorizer)
    print("Saved word visuals:", ", ".join(vis_files))

    # Print quick classification report for best model
    print("\nBest model:", best_name)
    print(classification_report(y_test.values, best_pred, digits=4))

if __name__ == "__main__":
    main()
