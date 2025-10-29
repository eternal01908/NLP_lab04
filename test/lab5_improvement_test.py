import unittest
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from src.models.text_classifier import TextClassifier
from src.models.text_classifier_improved import TextClassifierImproved


class TestModelImprovement(unittest.TestCase):
    def setUp(self):
        # Đọc dữ liệu thực tế
        df_train = pd.read_csv("data/sent_train.csv", sep="\t")
        df_valid = pd.read_csv("data/sent_valid.csv", sep="\t")

        self.texts_train, self.labels_train = df_train["text"], df_train["label"]
        self.texts_valid, self.labels_valid = df_valid["text"], df_valid["label"]

    def test_model_improvements(self):
        print("\n=== 🔹 Base Model (CountVectorizer + Logistic Regression) ===")
        base = TextClassifier(CountVectorizer(max_features=5000))
        base.fit(self.texts_train, self.labels_train)
        y_pred_base = base.predict(self.texts_valid)
        print(base.evaluate(self.labels_valid, y_pred_base))

        print("\n=== 🔹 Improved Model 1: TF-IDF + Logistic Regression ===")
        model_tfidf = TextClassifierImproved(mode="tfidf", model_type="logistic")
        model_tfidf.fit(self.texts_train, self.labels_train)
        y_pred_tfidf = model_tfidf.predict(self.texts_valid)
        print(model_tfidf.evaluate(self.labels_valid, y_pred_tfidf))

        print("\n=== 🔹 Improved Model 2: TF-IDF + Naive Bayes ===")
        model_nb = TextClassifierImproved(mode="tfidf", model_type="naive_bayes")
        model_nb.fit(self.texts_train, self.labels_train)
        y_pred_nb = model_nb.predict(self.texts_valid)
        print(model_nb.evaluate(self.labels_valid, y_pred_nb))

        print("\n=== 🔹 Improved Model 3: Word2Vec + Logistic Regression ===")
        model_w2v = TextClassifierImproved(mode="word2vec", model_type="logistic")
        model_w2v.fit(self.texts_train, self.labels_train)
        y_pred_w2v = model_w2v.predict(self.texts_valid)
        print(model_w2v.evaluate(self.labels_valid, y_pred_w2v))


if __name__ == "__main__":
    unittest.main()
