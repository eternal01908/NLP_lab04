from typing import List, Dict
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import numpy as np
from .text_classifier import TextClassifier


class TextClassifierImproved(TextClassifier):
    """
    Phiên bản cải tiến của TextClassifier:
    - Hỗ trợ TF-IDF thay cho CountVectorizer
    - Hỗ trợ Word2Vec làm đặc trưng
    - Hỗ trợ chọn mô hình Naive Bayes hoặc Logistic Regression
    """

    def __init__(self, vectorizer=None, mode="tfidf", model_type="logistic"):
        super().__init__(vectorizer)
        self.mode = mode
        self.model_type = model_type
        self.word2vec = None

    def _vectorize(self, texts: List[str]):
        """Hàm mở rộng để xử lý thêm TF-IDF và Word2Vec"""
        if self.mode == "tfidf":
            if self.vectorizer is None:
                self.vectorizer = TfidfVectorizer(max_features=5000)
                return self.vectorizer.fit_transform(texts)
            return self.vectorizer.transform(texts)

        elif self.mode == "word2vec":
            tokenized = [word_tokenize(t.lower()) for t in texts]
            if self.word2vec is None:
                self.word2vec = Word2Vec(sentences=tokenized, vector_size=100, window=5, min_count=1, workers=4)
            vectors = [
                np.mean([self.word2vec.wv[w] for w in words if w in self.word2vec.wv] or [np.zeros(100)], axis=0)
                for words in tokenized
            ]
            return np.array(vectors)
        else:
            raise ValueError("Unknown mode: choose 'tfidf' or 'word2vec'")

    def fit(self, texts: List[str], labels: List[int]):
        """Huấn luyện mô hình cải tiến"""
        X = self._vectorize(texts)
        if self.model_type == "naive_bayes":
            self._model = MultinomialNB()
        else:
            self._model = LogisticRegression(max_iter=1000)
        self._model.fit(X, labels)

    def predict(self, texts: List[str]) -> List[int]:
        X = self._vectorize(texts)
        return self._model.predict(X)

    def evaluate(self, y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
        """Thêm average='weighted' để hỗ trợ multi-class"""
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="weighted"),
            "recall": recall_score(y_true, y_pred, average="weighted"),
            "f1_score": f1_score(y_true, y_pred, average="weighted"),
        }
