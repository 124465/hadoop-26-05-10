from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    concat_ws,
    lower,
    regexp_replace
)

spark = SparkSession.builder \
    .appName("LentaPreprocess") \
    .getOrCreate()

df = spark.read.csv(
    "hdfs://localhost:9000/datasets/news_lenta.csv",
    header=True,
    inferSchema=True,
    multiLine=True,
    escape='"'
)

print("===== SCHEMA =====")
df.printSchema()

print("===== SAMPLE =====")
df.show(5)

df = df.select(
    col("title"),
    col("text"),
    col("topic")
).dropna()

df = df.withColumn(
    "full_text",
    lower(
        concat_ws(
            " ",
            col("title"),
            col("text")
        )
    )
)


df = df.withColumn(
    "full_text",
    regexp_replace(
        col("full_text"),
        "[^а-яa-z0-9\\s]",
        " "
    )
)

print("===== CLEAN SAMPLE =====")
df.select("topic", "full_text").show(5, truncate=100)

df.write.mode("overwrite").parquet(
   "hdfs://localhost:9000/shenhaiqiang/lenta_clean"
)

print("Saved to HDFS: /shenhaiqiang/lenta_clean")

spark.stop()
