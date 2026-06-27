from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col, current_timestamp, unix_timestamp
from pyspark.sql.types import *
import time
import json
from datetime import datetime
from kafka import KafkaProducer, KafkaConsumer
import threading
import pandas as pd

spark = SparkSession.builder \
    .appName("FraudDetection-Latency") \
    .config("spark.jars.packages",
            "io.delta:delta-core_2.12:2.4.0,"
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1") \
    .config("spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("Spark started!")

model_path = "/workspaces/fraud-detection-pipeline/data/models/rf_model"
model = PipelineModel.load(model_path)
print("Model loaded!")


df = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .csv("/workspaces/fraud-detection-pipeline/data/creditcard.csv")

# baseline article analysis latency in test set (20%)
_, test_df = df.randomSplit([0.8, 0.2], seed=42)
test_pandas = test_df.limit(500).toPandas()
print(f"✅ Test set loaded: {len(test_pandas)} rows")

def measure_latency(tps, num_records=200):
    print(f"\n{'='*50}")
    print(f"Measuring Latency @ {tps} TPS")
    print(f"{'='*50}")

    latencies = []
    interval = 1.0 / tps

    for i in range(num_records):
        row = test_pandas.iloc[i % len(test_pandas)]

        
        record = {col: float(row[col]) for col in test_pandas.columns if col != 'Class'}
        record['Class'] = int(row['Class'])

        t_start = time.time()

        
        spark_row = spark.createDataFrame([record])

        
        prediction = model.transform(spark_row)
        prediction.collect()  # force execution

        t_end = time.time()
        latency = (t_end - t_start) * 1000  

        latencies.append(latency)

        
        time.sleep(max(0, interval - (t_end - t_start)))

        if (i + 1) % 50 == 0:
            avg = sum(latencies[-50:]) / 50
            print(f"  Progress: {i+1}/{num_records} | Avg Latency (last 50): {avg:.0f}ms")

    
    avg_latency = sum(latencies) / len(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)
    p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]

    print(f"\n  Results @ {tps} TPS:")
    print(f"  Avg Latency: {avg_latency:.0f}ms ({avg_latency/1000:.2f}s)")
    print(f"  Min Latency: {min_latency:.0f}ms")
    print(f"  Max Latency: {max_latency:.0f}ms")
    print(f"  P95 Latency: {p95_latency:.0f}ms")

    return avg_latency / 1000  

print("\nStarting Latency Evaluation...")
print("(Based on Baseline paper: evaluation on test set only)")

# tps = 10
avg_10 = measure_latency(tps=10, num_records=100)

# tps = 40
avg_40 = measure_latency(tps=40, num_records=100)

print("\n" + "=" * 65)
print("LATENCY EVALUATION RESULTS")
print("=" * 65)
print(f"{'Metric':<25} {'Base Paper':<15} {'Our Pipeline':<15} {'Diff':<10}")
print("-" * 65)
print(f"{'Avg Latency @ 10 TPS':<25} {'0.8s':<15} {avg_10:<15.3f} {avg_10-0.8:<10.3f}")
print(f"{'Avg Latency @ 40 TPS':<25} {'0.9s':<15} {avg_40:<15.3f} {avg_40-0.9:<10.3f}")
print("=" * 65)

spark.stop()
print("Latency evaluation complete!")
