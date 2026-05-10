  # 数据集
  该项数据是从 Lenta Ru 收集的 70 万篇俄罗斯新闻文章。
  数据集位置为
  hdfs://bigdata:9000/datasets/news_lenta.csv
  # process.py
  运行命令
  spark-submit process.py
  通过spark读取数据并对数据进行预处理。   
  处理后的数据保存位置
  hdfs://bigdata:9000/datasets/news_lenta.csv
  检查数据位置命令
  hdfs dfs -ls /shenhaiqiang/lenta_clean
  # prepare_transformer_data
  这个文件从先从 HDFS 的 lenta_clean 中抽样，生成 Transformer 训练用的本地 CSV。
  生成文件在transformer_train.csv
  运行命令
  spark-submit prepare_transformer_data.py
  成功后检查
  ls -lh transformer_train.csv
  # train_transformer_distributed
  这里遇到的最大的问题是pytorch以及其他训练神经网络是包的配置问题
  初步处理使用5000条数据 2个epoch来郑敏spark+torchdistributor + transformer 训练+保存模型是能完整跑通的
  训练代码
  spark-submit train_transformer_distributed.py
  训练出的模型即为.pt文件
  # spark_predict
  这阶段是要把已经巽寮好的transformer模型分发给spark executor，在分区里做预测并输出结果
  这阶段遇到的最大的问题时spark excutor 用的python环境里没有torch ——解决办法是将torch的导入和模型class整个移动到预测函数里面
  运行命令
  spark-submit --files /home/guest/shenhaiqiang/transformer_news.pt spark_predict.py
  # 搜索引擎架构
  先离线建立倒排索引并保存到 HDFS；后面查询程序只读取索引
  ##build_index.py
  运行命令
  spark-submit build_index.py
  这个文件对70万的数据量处理时间过长导致并不能完全完成处理，在这里只玩成了对于table的构建对于index构建通过下面的文件完成
  ## build_index_only.py
  运行命令
  spark-submit build_index_only.py
  上面两个验证代码h
  dfs dfs -ls /shenhaiqiang/search_inverted_index
  hdfs dfs -ls /shenhaiqiang/search_doc_table
  # search_query
  这里是真正的查询程序
  在这里遇到的最大问题是使用utf-8导致输入的俄语变为乱码，进而完全不能执行搜索查询的任务 ———— 解决办法：通过echo "футбол чемпионат мира" > query.txt向query.txt文件里面输入，然后再search文件里面直接读取query.txt文件内容提供
  执行命令
  spark-submit search_query.py
  后续查询通过
  echo "футбол чемпионат мира" > query.txt
  直接覆盖query文件内容然后再执行search的代码即可
  
  
  
  
