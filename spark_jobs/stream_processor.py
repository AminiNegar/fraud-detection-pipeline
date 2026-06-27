from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, window, count, sum as spark_sum
from pyspark.sql.types import *
import time

spark = SparkSession.builder \
    .appName("FraudDetection-Streaming") \
    .config("spark.jars.packages", 
            "io.delta:delta-core_2.12:2.4.0,"
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1") \
    .config("spark.sql.extensions", 
            "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", 
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.driver.memory", "1g") \
    .config("spark.executor.memory", "1g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("Spark started!")

schema = StructType([
    StructField("event_timestamp", StringType(), True),
    StructField("Time", DoubleType(), True),
    StructField("Amount", DoubleType(), True),
    StructField("Class", IntegerType(), True),
] + [StructField(f"V{i}", DoubleType(), True) for i in range(1, 29)])

print("Reading from Kafka...")
df_raw = spark \
    .readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "fraud-transactions") \
    .option("startingOffsets", "earliest") \
    .load()

df_parsed = df_raw \
    .select(from_json(col("value").cast("string"), schema).alias("data")) \
    .select("data.*") \
    .withColumn("event_timestamp", 
                col("event_timestamp").cast("timestamp"))

df_with_watermark = df_parsed \
    .withWatermark("event_timestamp", "10 seconds")

df_windowed = df_with_watermark \
    .groupBy(
        window(col("event_timestamp"), "1 minute", "30 seconds")
    ) \
    .agg(
        count("*").alias("total_transactions"),
        spark_sum("Amount").alias("total_amount"),
        spark_sum(col("Class").cast("integer")).alias("fraud_count")
    )

print("Writing to Delta Lake...")
query_main = df_parsed \
    .writeStream \
    .format("delta") \
    .option("checkpointLocation", 
            "/workspaces/fraud-detection-pipeline/checkpoints/main/") \
    .outputMode("append") \
    .start("/workspaces/fraud-detection-pipeline/data/delta/transactions/")

query_window = df_windowed \
    .writeStream \
    .format("delta") \
    .option("checkpointLocation",
            "/workspaces/fraud-detection-pipeline/checkpoints/window/") \
    .outputMode("complete") \
    .start("/workspaces/fraud-detection-pipeline/data/delta/window_stats/")

print("Streaming started!")
print("Waiting for data from Kafka...")

time.sleep(180)

query_main.stop()
query_window.stop()
print("Streaming stopped!")
