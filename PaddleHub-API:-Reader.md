# Reader

PaddleHub的数据预处理模块Reader对常见的NLP和CV任务进行了抽象。

## NLPReader

### hub.reader.ClassifyReader
#### Class `ClassifyReader`

**参数:**
* `dataset`: hub.dataset中的数据集
* `vocab_path`: 模型词表路径
* `max_seq_len`: 最大序列长度
* `do_lower_case`: 是否讲所有字符中的大写字符转为小写字符
* `random_seed`: 随机种子，默认为None

### `class paddlehub.reader.ClassifyReader()`

### `class paddlehub.reader.LACClassifyReader()`

### `class paddlehub.reader.SequenceLabelReader()`

## CVReader