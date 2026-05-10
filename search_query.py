# -*- coding: utf-8 -*-

import re
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode, sum as spark_sum

spark = SparkSession.builder \
    .appName("SearchQueryTop10") \
    .getOrCreate()

INDEX_PATH = "hdfs://localhost:9000/shenhaiqiang/search_inverted_index"
DOC_TABLE_PATH = "hdfs://localhost:9000/shenhaiqiang/search_doc_table"

with open("/home/guest/shenhaiqiang/query.txt", "r", encoding="utf-8") as f:
    query = f.read().strip()

query_terms = re.findall(
    r"[а-яa-z0-9]+",
    query.lower()
)

print("QUERY:", query)
print("TERMS:", query_terms)

index = spark.read.parquet(INDEX_PATH)

matched = index.filter(
    col("term").isin(query_terms)
)

postings = matched.select(
    explode(col("postings")).alias("p")
).select(
    col("p.doc_id").alias("doc_id"),
    col("p.score").alias("score")
)

scores = postings.groupBy(
    "doc_id"
).agg(
    spark_sum("score").alias("match_score")
)

top_docs = scores.orderBy(
    col("match_score").desc()
).limit(10)

docs = spark.read.parquet(DOC_TABLE_PATH)

result = top_docs.join(
    docs,
    on="doc_id",
    how="inner"
).select(
    "match_score",
    "topic",
    "title"
).orderBy(
    col("match_score").desc()
)

result.show(
    10,
    truncate=False
)

spark.stop()
