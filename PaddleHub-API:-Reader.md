# Reader

PaddleHub的数据预处理模块Reader对常见的NLP和CV任务进行了抽象。

## NLPReader

### hub.reader.ClassifyReader

#### Class `ClassifyReader`
适用于Transformer预训练模型(ERNIE/BERT)的数据预处理器。

**参数:**
* `dataset`: hub.dataset中的数据集
* `vocab_path`: 模型词表路径
* `max_seq_len`: 最大序列长度
* `do_lower_case`: 是否讲所有字符中的大写字符转为小写字符
* `random_seed`: 随机种子，默认为None

------

### hub.reader.LACClassifyReader
#### Class `LACClassifyReader`
以LAC模块为分词基础的预处理模块，适用于Senta等需要以词粒度分词的任务。

**参数:**
* `TDB`:
*

------

### hub.reader.SequenceLabelReader
#### Class `SequenceLabelReader`
适用于Transformer类模型(ERNIE/BERT)的序列标注预处理器。

**参数:**
* `TBD`:
*

## CVReader