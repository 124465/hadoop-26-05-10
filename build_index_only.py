# -*- coding: utf-8 -*-

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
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
    .appName("BuildIndexOnly") \
    .getOrCreate()

DOC_TABLE_PATH = "hdfs://localhost:9000/shenhaiqiang/search_doc_table"
INDEX_PATH = "hdfs://localhost:9000/shenhaiqiang/search_inverted_index"

doc_table = spark.read.parquet(DOC_TABLE_PATH)

total_docs = doc_table.count()

print("Total documents:", total_docs)

cleaned = doc_table.withColumn(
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
    (col("term").isNotNull()) &
    (col("term").rlike("^[а-яa-z0-9]+$"))
)

tf = words.groupBy(
    "term",
    "doc_id"
).agg(
    count("*").alias("tf")
)

df_count = tf.groupBy(
    "term"
).agg(
    countDistinct("doc_id").alias("df")
)

tfidf = tf.join(
    df_count,
    on="term",
    how="inner"
)

tfidf = tfidf.withColumn(
    "idf",
    log(total_docs / (col("df") + 1.0))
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
