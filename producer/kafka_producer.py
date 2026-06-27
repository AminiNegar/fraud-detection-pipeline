import pandas as pd
import json
import time
from datetime import datetime
from kafka import KafkaProducer
import argparse

KAFKA_BROKER = 'localhost:9092'
TOPIC = 'fraud-transactions'
CSV_PATH = '/workspaces/fraud-detection-pipeline/data/creditcard.csv'

def create_producer():
    return KafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        value_serializer=lambda x: json.dumps(x).encode('utf-8'),
        acks='all'
    )

def send_transactions(tps=10, limit=1000):
    print(f"Loading dataset...")
    df = pd.read_csv(CSV_PATH)
    df = df.head(limit)  # فقط limit تا رکورد
    print(f"Sending {len(df):,} transactions at {tps} TPS...")

    producer = create_producer()
    interval = 1.0 / tps

    sent = 0
    fraud_count = 0
    start_time = time.time()

    for _, row in df.iterrows():
        message = {
            "event_timestamp": datetime.utcnow().isoformat(),
            "Time": row['Time'],
            "Amount": row['Amount'],
            "Class": int(row['Class']),
        }
        for i in range(1, 29):
            message[f'V{i}'] = row[f'V{i}']

        producer.send(TOPIC, value=message)
        sent += 1
        if row['Class'] == 1:
            fraud_count += 1

        if sent % 100 == 0:
            elapsed = time.time() - start_time
            actual_tps = sent / elapsed
            print(f"Sent: {sent:,} | Fraud: {fraud_count} | TPS: {actual_tps:.1f}")

        time.sleep(interval)

    producer.flush()
    elapsed = time.time() - start_time
    print(f"\n Done! Sent {sent:,} transactions in {elapsed:.1f}s")
    print(f"Fraud sent: {fraud_count}")
    print(f"Actual TPS: {sent/elapsed:.1f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--tps', type=int, default=10)
    parser.add_argument('--limit', type=int, default=1000)
    args = parser.parse_args()
    send_transactions(tps=args.tps, limit=args.limit)
