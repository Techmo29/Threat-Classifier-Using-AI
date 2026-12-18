import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer


def ensure_nltk_data():
    for path, pkg in [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


class TextPreprocessingPipeline(BaseEstimator, TransformerMixin):
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        ensure_nltk_data()
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
        )

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", " ipaddr ", text)
        text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
        tokens = text.split()
        processed = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 1
        ]
        return " ".join(processed)

    def fit(self, corpus, y=None):
        cleaned = [self.clean_text(doc) for doc in corpus]
        self.vectorizer.fit(cleaned)
        return self

    def transform(self, corpus):
        cleaned = [self.clean_text(doc) for doc in corpus]
        return self.vectorizer.transform(cleaned)

    def fit_transform(self, corpus, y=None):
        cleaned = [self.clean_text(doc) for doc in corpus]
        return self.vectorizer.fit_transform(cleaned)


if __name__ == "__main__":
    sample_logs = [
        "CRITICAL: Unauthorized root access detected via SSH brute-force attack!",
        "Warning: Port scanning activity logged from suspicious IP address 192.168.1.50.",
    ]
    pipeline = TextPreprocessingPipeline(max_features=100)
    features = pipeline.fit_transform(sample_logs)
    print(pipeline.vectorizer.get_feature_names_out())
    print(features.shape)
