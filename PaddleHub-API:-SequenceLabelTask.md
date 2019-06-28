# Class `hub.SequenceLabelTask`
序列标注Task，继承自[BasicTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-BasicTask)，该Task基于输入的特征，添加一个全连接层来创建一个序列标注任务用于finetune，度量指标为F1，损失函数为交叉熵Loss。
```python
hub.SequenceLabelTask(
    feature,
    max_seq_len,
    num_classes,
    feed_list,
    data_reader,
    startup_program=None,
    config=None):
```

**参数**
> * feature (fluid.Variable): 
> * num_classes (int): 分类任务的类别数量
> * feed_list (list): 待feed变量的名字列表
> * data_reader: 提供数据的Reader
> * startup_program (fluid.Program): 存储了模型参数初始化op的Program，如果未提供，则使用fluid.default_startup_program()
> * config ([RunConfig](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-RunConfig)): 运行配置

**返回**

`SequenceLabelTask`

**示例**

[序列标注](https://github.com/PaddlePaddle/PaddleHub/blob/develop/release/v1.0.0/sequence-labeling/sequence_label.py)
