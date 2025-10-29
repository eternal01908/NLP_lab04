from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ==============================
# 1️⃣ Khởi tạo Spark Session
# ==============================
spark = SparkSession.builder.appName("FinancialNewsSentimentAnalysis").getOrCreate()

# ==============================
# 2️⃣ Đọc dữ liệu train/test
# ==============================
train_path = "data/sent_train.csv"
test_path = "data/sent_valid.csv"

train_df = spark.read.csv(train_path, header=True, inferSchema=True)
test_df = spark.read.csv(test_path, header=True, inferSchema=True)

print("📊 Số dòng ban đầu:")
print(f"👉 Train: {train_df.count()} dòng")
print(f"👉 Test:  {test_df.count()} dòng")

print("📊 Dữ liệu huấn luyện:")
train_df.show(5, truncate=False)
print("📊 Dữ liệu kiểm thử:")
test_df.show(5, truncate=False)

# ==============================
# 3️⃣ Chuẩn hóa dữ liệu
# ==============================
# Ép kiểu label sang numeric (integer hoặc double)
from pyspark.sql.functions import col

def clean_label(df):
    # Giữ lại các dòng có label dạng số
    df = df.filter(col("label").rlike("^[0-9]+$"))
    # Ép kiểu sau khi lọc
    df = df.withColumn("label", col("label").cast("double"))
    return df

train_df = clean_label(train_df)
test_df = clean_label(test_df)

# Loại bỏ null
train_df = train_df.dropna(subset=["text", "label"])
test_df = test_df.dropna(subset=["text", "label"])

print("\n📉 Sau khi làm sạch dữ liệu:")
print(f"👉 Train: {train_df.count()} dòng hợp lệ")
print(f"👉 Test:  {test_df.count()} dòng hợp lệ")

# ==============================
# 4️⃣ Xây dựng pipeline xử lý văn bản
# ==============================
tokenizer = Tokenizer(inputCol="text", outputCol="words")
stopwords_remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
hashing_tf = HashingTF(inputCol="filtered_words", outputCol="raw_features", numFeatures=10000)
idf = IDF(inputCol="raw_features", outputCol="features")

# ==============================
# 5️⃣ Logistic Regression
# ==============================
lr = LogisticRegression(maxIter=20, regParam=0.01, featuresCol="features", labelCol="label")

# Kết hợp pipeline
pipeline = Pipeline(stages=[tokenizer, stopwords_remover, hashing_tf, idf, lr])

# ==============================
# 6️⃣ Huấn luyện mô hình
# ==============================
print("🚀 Bắt đầu huấn luyện mô hình ...")
model = pipeline.fit(train_df)

# ==============================
# 7️⃣ Dự đoán và đánh giá
# ==============================
predictions = model.transform(test_df)

print("📈 Kết quả dự đoán:")
predictions.select("text", "label", "prediction").show(10, truncate=False)

# ==============================
# 8️⃣ Đánh giá mô hình
# ==============================
evaluator_acc = MulticlassClassificationEvaluator(metricName="accuracy", labelCol="label", predictionCol="prediction")
evaluator_f1 = MulticlassClassificationEvaluator(metricName="f1", labelCol="label", predictionCol="prediction")

accuracy = evaluator_acc.evaluate(predictions)
f1_score = evaluator_f1.evaluate(predictions)

print(f"✅ Accuracy = {accuracy:.4f}")
print(f"✅ F1-score = {f1_score:.4f}")

spark.stop()
