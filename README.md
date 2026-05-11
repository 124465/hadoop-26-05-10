# 数据集

该项目使用的数据集来源于俄罗斯新闻网站 Lenta.ru，共约 70 万篇新闻文章。

数据集存储路径：

```bash
hdfs://bigdata:9000/datasets/news_lenta.csv
```

---

# process.py

运行命令：

```bash
spark-submit process.py
```

该程序通过 Spark 读取原始新闻数据，并完成数据预处理。

处理后的数据保存到：

```bash
hdfs://bigdata:9000/datasets/lenta_clean
```

检查处理结果：

```bash
hdfs dfs -ls /shenhaiqiang/lenta_clean
```

---

# prepare_transformer_data.py

该程序从 HDFS 中的 `lenta_clean` 数据集中进行抽样，并生成用于 Transformer 模型训练的本地 CSV 文件。

生成文件：

```bash
transformer_train.csv
```

运行命令：

```bash
spark-submit prepare_transformer_data.py
```

执行完成后检查文件：

```bash
ls -lh transformer_train.csv
```

---

# train_transformer_distributed.py

该阶段主要解决的问题是 PyTorch 以及相关深度学习依赖包在 Spark 分布式环境中的配置问题。

初步实验中，使用 5000 条数据、训练 2 个 epoch，已经能够成功验证：

- Spark + TorchDistributor 分布式训练
- Transformer 模型训练
- 模型保存

运行命令：

```bash
spark-submit train_transformer_distributed.py
```

训练完成后会生成模型文件：

```bash
transformer_news.pt
```

---

# spark_predict.py

该阶段的目标是将已经训练好的 Transformer 模型分发到 Spark Executor 中，在各个分区内完成预测并输出结果。

本阶段遇到的主要问题是：

Spark Executor 所使用的 Python 环境中缺少 `torch` 依赖。

解决方案：

- 将 `torch` 的导入语句
- 以及模型定义类

全部移动到预测函数内部，从而避免 Executor 启动时报错。

运行命令：

```bash
spark-submit --files /home/guest/shenhaiqiang/transformer_news.pt spark_predict.py
```

---

# 搜索引擎架构

系统采用“离线构建倒排索引 + 在线查询”的架构。

首先离线建立倒排索引并保存到 HDFS，后续查询程序仅负责读取索引并执行搜索。

---

## build_index.py

运行命令：

```bash
spark-submit build_index.py
```

该程序用于：

- 构建文档表（Document Table）
- 构建倒排索引（Inverted Index）

由于 70 万条数据规模较大，完整构建过程耗时较长，因此未能完全执行完成。

目前仅完成了文档表的构建。

---

## build_index_only.py

运行命令：

```bash
spark-submit build_index_only.py
```

该程序专门用于构建倒排索引。

---

## 检查索引结果

检查倒排索引：

```bash
hdfs dfs -ls /shenhaiqiang/search_inverted_index
```

检查文档表：

```bash
hdfs dfs -ls /shenhaiqiang/search_doc_table
```

---

# search_query.py

该程序是真正执行搜索查询的部分。

运行过程中遇到的主要问题是：

由于 UTF-8 编码问题，直接输入俄语查询时会出现乱码，从而导致搜索失败。

解决方案：

通过 `echo` 命令先将俄语查询写入 `query.txt` 文件，再由程序读取文件内容进行搜索。

示例：

```bash
echo "футбол чемпионат мира" > query.txt
```

运行搜索：

```bash
spark-submit search_query.py
```

后续只需要修改 `query.txt` 文件内容即可完成不同关键词的查询。
