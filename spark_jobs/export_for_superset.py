from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col, current_timestamp, window, count, sum as spark_sum, avg
import pandas as pd

spark = SparkSession.builder \
    .appName("Export-Superset") \
    .config("spark.jars.packages", "io.delta:delta-core_2.12:2.4.0") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

df = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .csv("/workspaces/fraud-detection-pipeline/data/creditcard.csv")

model = PipelineModel.load(
    "/workspaces/fraud-detection-pipeline/data/models/rf_model")

predictions = model.transform(df)

summary = predictions.groupBy("Class", "prediction") \
    .count() \
    .toPandas()
summary.to_csv("/workspaces/fraud-detection-pipeline/data/summary.csv", 
               index=False)
print("summary.csv saved")

amount_dist = predictions.select(
    "Class", "prediction", "Amount"
).toPandas()
amount_dist.to_csv(
    "/workspaces/fraud-detection-pipeline/data/amount_dist.csv", 
    index=False)
print("amount_dist.csv saved")

metrics = pd.DataFrame({
    'metric': ['Precision', 'Recall', 'F1-Score', 'ROC-AUC',
               'Latency_10TPS', 'Latency_40TPS'],
    'base_paper': [0.34, 0.88, 0.49, 0.94, 0.8, 0.9],
    'our_pipeline': [0.9996, 0.9980, 0.9980, 0.9814, 0.405, 0.283]
})
metrics.to_csv(
    "/workspaces/fraud-detection-pipeline/data/metrics.csv", 
    index=False)
print("metrics.csv saved")

from pyspark.sql.functions import when

amount_ranges = predictions.withColumn(
    "amount_range",
    when(col("Amount") < 10, "0-10")
    .when(col("Amount") < 50, "10-50")
    .when(col("Amount") < 100, "50-100")
    .when(col("Amount") < 500, "100-500")
    .otherwise("500+")
).groupBy("amount_range", "Class") \
 .count() \
 .toPandas()

amount_ranges.to_csv(
    "/workspaces/fraud-detection-pipeline/data/amount_ranges.csv",
    index=False)
print("amount_ranges.csv saved")

print("\n All files exported for Superset!")
spark.stop()
