# Class `hub.TextClassifierTask`
文本分类任务Task，继承自[BasicTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-BasicTask)，该Task基于输入的特征，添加一个Dropout层，以及一个或多个全连接层来创建一个文本分类任务用于finetune，度量指标为准确率，损失函数为交叉熵Loss。
```python
hub.TextClassifierTask(
    feature,
    num_classes,
    feed_list,
    data_reader,
    startup_program=None,
    config=None,
    hidden_units=None):
```

**参数**
> * feature (fluid.Variable): 
> * num_classes (int): 分类任务的类别数量
> * feed_list (list): 待feed变量的名字列表
> * data_reader: 提供数据的Reader
> * startup_program (fluid.Program): 存储了模型参数初始化op的Program，如果未提供，则使用fluid.default_startup_program()
> * config ([RunConfig](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-RunConfig)): 运行配置
> * hidden_units (list): 所有隐藏单元使用ReLU激活函数

**返回**

`TextClassifierTask`

**示例**

[文本分类](https://github.com/PaddlePaddle/PaddleHub/blob/develop/release/v1.0.0/text-classification/text_classifier.py)