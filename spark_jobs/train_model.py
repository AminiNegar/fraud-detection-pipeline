from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml import Pipeline
from pyspark.sql.functions import col
import time

spark = SparkSession.builder \
    .appName("FraudDetection-ML") \
    .config("spark.jars.packages", "io.delta:delta-core_2.12:2.4.0") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("Spark started!")

print("\nLoading dataset...")
df = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .csv("/workspaces/fraud-detection-pipeline/data/creditcard.csv")

print(f"Total rows: {df.count():,}")
print(f"Fraud cases: {df.filter('Class = 1').count()}")
print(f"Normal cases: {df.filter('Class = 0').count()}")

train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
print(f"\nTrain size: {train_df.count():,}")
print(f"Test size:  {test_df.count():,}")

fraud_count  = train_df.filter("Class = 1").count()
normal_count = train_df.filter("Class = 0").count()
ratio = normal_count / fraud_count

print(f"\nImbalance ratio: 1:{ratio:.0f}")
print(f"Applying class weights: fraud={ratio:.1f}, normal=1.0")

train_df = train_df.withColumn(
    "classWeight",
    col("Class") * ratio + (1 - col("Class")) * 1.0
)

feature_cols = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features"
)

rf = RandomForestClassifier(
    labelCol="Class",
    featuresCol="features",
    numTrees=100,
    seed=42,
    weightCol="classWeight"
)

pipeline = Pipeline(stages=[assembler, rf])

print("\nTraining Random Forest (100 trees)...")
start_time = time.time()
model = pipeline.fit(train_df)
train_time = time.time() - start_time
print(f"Training done in {train_time:.1f}s")

model_path = "/workspaces/fraud-detection-pipeline/data/models/rf_model"
model.write().overwrite().save(model_path)
print(f"Model saved to {model_path}")

print("\nEvaluating model...")
predictions = model.transform(test_df)

# ROC-AUC
roc_evaluator = BinaryClassificationEvaluator(
    labelCol="Class",
    metricName="areaUnderROC"
)
roc_auc = roc_evaluator.evaluate(predictions)

# Precision
precision_evaluator = MulticlassClassificationEvaluator(
    labelCol="Class",
    predictionCol="prediction",
    metricName="precisionByLabel"
)
precision = precision_evaluator.evaluate(predictions)

# Recall
recall_evaluator = MulticlassClassificationEvaluator(
    labelCol="Class",
    predictionCol="prediction",
    metricName="recallByLabel"
)
recall = recall_evaluator.evaluate(predictions)

# F1
f1_evaluator = MulticlassClassificationEvaluator(
    labelCol="Class",
    predictionCol="prediction",
    metricName="f1"
)
f1 = f1_evaluator.evaluate(predictions)

print("\n" + "=" * 50)
print("MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"{'Metric':<15} {'Base Paper':<15} {'Our Pipeline':<15}")
print("-" * 50)
print(f"{'Precision':<15} {'0.34':<15} {precision:<15.4f}")
print(f"{'Recall':<15} {'0.88':<15} {recall:<15.4f}")
print(f"{'F1-Score':<15} {'0.49':<15} {f1:<15.4f}")
print(f"{'ROC-AUC':<15} {'0.94':<15} {roc_auc:<15.4f}")
print("=" * 50)


print("\nSample predictions (fraud cases):")
predictions.filter("Class = 1") \
    .select("Class", "prediction", "probability") \
    .show(5, truncate=False)

spark.stop()
print("\nML Training complete!")