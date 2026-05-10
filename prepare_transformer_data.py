from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = SparkSession.builder \
    .appName("PrepareTransformerData") \
    .getOrCreate()

INPUT_PATH = "hdfs://localhost:9000/shenhaiqiang/lenta_clean"
OUTPUT_PATH = "/home/guest/shenhaiqiang/transformer_train.csv"

df = spark.read.parquet(INPUT_PATH)

df = df.select("full_text", "topic").dropna()


df = df.limit(30000)

pdf = df.toPandas()
pdf.to_csv(OUTPUT_PATH, index=False)

print("Saved training data to:", OUTPUT_PATH)
print("Rows:", len(pdf))
print(pdf.head())

spark.stop()
