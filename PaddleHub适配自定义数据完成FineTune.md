训练一个新任务时，如果从零开始训练时，这将是一个耗时的过程，并且效果可能达不到理想的效果，此时您可以利用PaddleHub提供的预训练模型进行具体任务的FineTune。您只需要对自定义数据进行相应的预处理，随后输入预训练模型中，即可得到相应的结果。


# 一、NLP类任务如何自定义数据

本文以预训练模型ERNIE对文本分类任务进行FineTune为例，说明如何利用PaddleHub适配自定义数据完成FineTune。

## 数据准备

> * train.tsv 训练集
> * dev.tsv 验证集
> * test.tsv 测试集

相应的数据格式为第一列是文本的编号（guid），第二列为文本内容，第三列为另一文本内容，第四列为标签，列与列之间以Tab键分隔。
**NOTE:** 若是单文本分类任务，则第三列相应内容为空。

```
9566	挺无聊的一本书。内容很贴近生活，可能是因为太贴近生活了，反而没什么可看的了。	None	0
9529	内存数量配置偏低 内存插槽于掌托下，需拆卸安装，不方便 蓝牙模块采用软件控制	None	0
9544	这本书看得我实在是没什么感觉。作者说的很抽象，我感觉挺空洞的，没什么意思。有点后悔买这本书。	None	0
```

## 自定义数据预处理
在源码paddlehub/dataset下自定义demodataset.py，便于数据预处理。

**示例**
```python
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from collections import namedtuple
import codecs
import os
import csv

from paddlehub.dataset import InputExample, HubDataset

class DemoDataset(HubDataset):
    """DemoDataset"""
    def __init__(self):
        self.dataset_dir = "path/to/dataset"

        self._load_train_examples()
        self._load_test_examples()
        self._load_dev_examples()

    def _load_train_examples(self):
        self.train_file = os.path.join(self.dataset_dir, "train.tsv")
        self.train_examples = self._read_tsv(self.train_file)

    def _load_dev_examples(self):
        self.dev_file = os.path.join(self.dataset_dir, "dev.tsv")
        self.dev_examples = self._read_tsv(self.dev_file)

    def _load_test_examples(self):
        self.test_file = os.path.join(self.dataset_dir, "test.tsv")
        self.test_examples = self._read_tsv(self.test_file)

    def get_train_examples(self):
        return self.train_examples

    def get_dev_examples(self):
        return self.dev_examples

    def get_test_examples(self):
        return self.test_examples

    def get_labels(self):
        """define it according the real dataset"""
        return ["0", "1"]

    @property
    def num_labels(self):
        """
        Return the number of labels in the dataset.
        """
        return len(self.get_labels())

    def _read_tsv(self, input_file, quotechar=None):
        """Reads a tab separated value file."""
        with codecs.open(input_file, "r", encoding="UTF-8") as f:
            reader = csv.reader(f, delimiter="\t", quotechar=quotechar)
            examples = []
            seq_id = 0
            header = next(reader)  # skip header
            for line in reader:
                example = InputExample(
                    guid=seq_id, label=line[0], text_a=line[1])
                seq_id += 1
                examples.append(example)

            return examples
```
***

之后，您就可以通过hub.dataset.DemoDataset()获取自定义数据集了。进而配合ClassifyReader以及预训练模型如ERNIE完成文本分类任务。


# 二、CV类任务如何自定义数据		

 利用PaddleHub迁移CV类任务使用自定义数据时，我们需要自己切分数据集，将数据集且分为训练集、验证集和测试集。	

 同时使用三个文本文件来记录对应的图片路径和标签，此外还需要一个标签文件用于记录标签的名称。	
```	
├─data: 数据目录	
  ├─train_list.txt：训练集数据列表	
  ├─test_list.txt：测试集数据列表	
  ├─validate_list.txt：验证集数据列表	
  ├─label_list.txt：标签列表	
  └─……	
```	
训练/验证/测试集的数据列表文件的格式如下	
```	
图片1路径 图片1标签	
图片2路径 图片2标签	
...	
```	
标签列表文件的格式如下	
```	
分类1名称	
分类2名称	
...	
```	
使用如下的方式进行加载数据，生成数据集对象	

 `注意事项`：	
1. num_labels要填写实际的分类数量，如猫狗分类该字段值为2，food101该字段值为101，下文以`2`为例子	
2. base_path为数据集实际路径，需要填写全路径，下文以`/test/data`为例子	
3. 训练/验证/测试集的数据列表文件中的图片路径需要相对于base_path的相对路径，例如图片的实际位置为`/test/data/dog/dog1.jpg`，base_path为`/test/data`，则文件中填写的路径应该为`dog/dog1.jpg`	

 ```python	
## 使用本地数据集	
class MyDataSet(hub.dataset.base_cv_dataset.ImageClassificationDataset):	
    def __init__(self):	
        self.base_path = "/test/data"	
        self.train_list_file = "train_list.txt"	
        self.test_list_file = "test_list.txt"	
        self.validate_list_file = "validate_list.txt"	
        self.label_list_file = "label_list.txt"	
        self.label_list = None	
        self.num_labels = 2	
 dataset = MyDataSet()
