import os
import re
import joblib
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


def ensure_nltk_resources():
    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for path, pkg in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


ensure_nltk_resources()
LEMMATIZER = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words("english"))


def initialize_environment():
    print("[*] Environment Initialization Check:")
    try:
        import sklearn
        print(f"    - NumPy version: {np.__version__}")
        print(f"    - Pandas version: {pd.__version__}")
        print(f"    - Scikit-Learn version: {sklearn.__version__}")
    except ImportError:
        pass

    try:
        import torch
        print(f"    - PyTorch version: {torch.__version__}")
    except ImportError:
        print("    - PyTorch: Not installed (skipping)")

    try:
        import transformers
        print(f"    - Transformers version: {transformers.__version__}\n")
    except ImportError:
        print("    - Transformers: Not installed (skipping)\n")


def load_corpus(csv_path=None):
    if csv_path and os.path.exists(csv_path):
        print(f"[*] Loading corpus from {csv_path}...")
        df = pd.read_csv(csv_path)[["log_text", "label"]].dropna()
        print(f"    - Loaded {len(df)} log records successfully.\n")
        return df.reset_index(drop=True)

    print("[*] Corpus Acquisition & Mock Data Loading...")
    data = {
        "log_text": [
            "CRITICAL: Unauthorized exfiltration attempt detected via outbound SSH tunnel on port 22.",
            "WARNING: Potential privilege escalation observed. User 'admin_guest' executed sudo commands.",
            "INFO: Normal heartbeat connection established successfully from internal gateway.",
            "ERROR: Denial of Service (DoS) attack signature matched. High packet rate flood on port 80.",
            "CRITICAL: Sensitive data dump initiated from database server to external IP."
        ],
        "label": ["Exfiltration", "Privilege Escalation", "Benign", "Denial of Service", "Exfiltration"]
    }
    df = pd.DataFrame(data)
    print(f"    - Loaded {len(df)} sample log records successfully.\n")
    return df


def perform_eda(df):
    print("[*] Exploratory Data Analysis (EDA):")
    missing_counts = df.isnull().sum().sum()
    print(f"    - Missing values count: {missing_counts}")

    word_counts = df["log_text"].apply(lambda x: len(str(x).split()))
    print(f"    - Average sequence length: {word_counts.mean():.2f} words")

    class_counts = df["label"].value_counts()
    print("    - Class distribution:")
    for label, count in class_counts.items():
        print(f"        * {label}: {count} instance(s)")
    print()


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9._:/-]+\s*|\s+[^a-z0-9._:/-]+", " ", text)
    text = re.sub(r"[^\w./:-]+", " ", text)

    tokens = text.split()
    cleaned_tokens = [
        LEMMATIZER.lemmatize(token)
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]
    return " ".join(cleaned_tokens)


def run_feature_extraction(df):
    print("[*] Text Preprocessing & Feature Extraction Pipeline:")
    df["cleaned_text"] = df["log_text"].apply(preprocess_text)

    for orig, cleaned in zip(df["log_text"], df["cleaned_text"]):
        print(f"    RAW:     {orig}")
        print(f"    CLEANED: {cleaned}\n")

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(df["cleaned_text"])

    print(f"    - TF-IDF Matrix generated with shape: {tfidf_matrix.shape}")
    print(f"    - Vocabulary size: {len(vectorizer.get_feature_names_out())}\n")
    return tfidf_matrix, vectorizer


def train_classifier(df, tfidf_matrix):
    print("[*] Model Training & Evaluation Pipeline:")
    X = tfidf_matrix
    y = df["label"]

    test_size = 0.2 if len(df) >= 5 else 0.5
    stratify_target = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify_target
    )

    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("    - Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return model


def save_artifacts(model, vectorizer, model_path="model.pkl", vec_path="vectorizer.pkl"):
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)
    print(f"[*] Artifacts saved successfully to {model_path} and {vec_path}")


def load_artifacts(model_path="model.pkl", vec_path="vectorizer.pkl"):
    return joblib.load(model_path), joblib.load(vec_path)


def predict_threat(new_log, model, vectorizer):
    cleaned = preprocess_text(new_log)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)
    confidence = float(np.max(probabilities))
    return prediction, confidence


if __name__ == "__main__":
    initialize_environment()
    df_corpus = load_corpus()
    perform_eda(df_corpus)

    tfidf_matrix, vectorizer = run_feature_extraction(df_corpus)
    trained_model = train_classifier(df_corpus, tfidf_matrix)
    save_artifacts(trained_model, vectorizer)

    model_loaded, vec_loaded = load_artifacts()
    test_log = "CRITICAL: External IP attempting rapid connection flood on port 443."
    pred_label, conf = predict_threat(test_log, model_loaded, vec_loaded)
    print("[*] Test Inference:")
    print(f"    - Log: {test_log}")
    print(f"    - Prediction: {pred_label} (Confidence: {conf:.2f})")
