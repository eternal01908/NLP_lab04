import unittest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from src.models.text_classifier import TextClassifier


class TestTextClassifier(unittest.TestCase):
    def setUp(self):
        """Chuẩn bị dữ liệu trước mỗi test"""
        self.texts = [
            "This movie is fantastic and I love it!",
            "I hate this film, it's terrible.",
            "The acting was superb, a truly great experience.",
            "What a waste of time, absolutely boring.",
            "Highly recommend this, a masterpiece.",
            "Could not finish watching, so bad."
        ]
        self.labels = [1, 0, 1, 0, 1, 0]  # 1: positive, 0: negative

        # Chia dữ liệu train/test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.texts, self.labels, test_size=0.2, random_state=42
        )

        # Khởi tạo vectorizer và model
        self.vectorizer = TfidfVectorizer()
        self.classifier = TextClassifier(self.vectorizer)

    def test_full_pipeline(self):
        """Kiểm thử toàn bộ quy trình: train → predict → evaluate"""
        # Huấn luyện mô hình
        self.classifier.fit(self.X_train, self.y_train)

        # Dự đoán
        y_pred = self.classifier.predict(self.X_test)

        # Đánh giá
        metrics = self.classifier.evaluate(self.y_test, y_pred)
        print("Evaluation:", metrics)

        # Kiểm tra tính hợp lệ của kết quả
        self.assertIn("accuracy", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("f1_score", metrics)

        # Đảm bảo mô hình chạy mà không lỗi
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
    