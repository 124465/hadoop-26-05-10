# -*- coding: utf-8 -*-

import math
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    monotonically_increasing_id,
    explode,
    split,
    regexp_replace,
    lower,
    count,
    countDistinct,
    collect_list,
    struct,
    log
)

spark = SparkSession.builder \
    .appName("BuildLentaInvertedIndex") \
    .getOrCreate()

INPUT_PATH = "hdfs://localhost:9000/shenhaiqiang/lenta_clean"
DOC_TABLE_PATH = "hdfs://localhost:9000/shenhaiqiang/search_doc_table"
INDEX_PATH = "hdfs://localhost:9000/shenhaiqiang/search_inverted_index"

df = spark.read.parquet(INPUT_PATH)

df = df.select(
    "title",
    "topic",
    "full_text"
).dropna()

df = df.withColumn(
    "doc_id",
    monotonically_increasing_id()
)

doc_table = df.select(
    "doc_id",
    "title",
    "topic",
    "full_text"
)

doc_table.write.mode("overwrite").parquet(DOC_TABLE_PATH)

print("Saved doc table:", DOC_TABLE_PATH)

cleaned = df.withColumn(
    "clean_text",
    lower(
        regexp_replace(
            col("full_text"),
            "[^а-яa-z0-9\\s]",
            " "
        )
    )
)

words = cleaned.select(
    "doc_id",
    explode(split(col("clean_text"), "\\s+")).alias("term")
)

words = words.filter(
    (col("term") != "") &
    (col("term").isNotNull())
)

# term frequency
tf = words.groupBy(
    "term",
    "doc_id"
).agg(
    count("*").alias("tf")
)

# document frequency
df_count = tf.groupBy(
    "term"
).agg(
    countDistinct("doc_id").alias("df")
)

total_docs = doc_table.count()

print("Total documents:", total_docs)

tfidf = tf.join(
    df_count,
    on="term",
    how="inner"
)

tfidf = tfidf.withColumn(
    "idf",
    log((col("df") + 1.0) / (col("df") + 1.0)) + log(total_docs / (col("df") + 1.0))
)

tfidf = tfidf.withColumn(
    "score",
    col("tf") * col("idf")
)

index = tfidf.groupBy(
    "term"
).agg(
    collect_list(
        struct(
            col("doc_id"),
            col("score")
        )
    ).alias("postings")
)

index.write.mode("overwrite").parquet(INDEX_PATH)

print("Saved inverted index:", INDEX_PATH)

spark.stop()
