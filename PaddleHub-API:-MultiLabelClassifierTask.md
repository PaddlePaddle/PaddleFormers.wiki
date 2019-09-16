# Class `hub.MultiLabelClassifierTask`
多标签分类Task，继承自[BasicTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-BasicTask)，该Task基于输入的特征，添加一个或多个全连接层来创建一个多标签分类任务用于finetune，度量指标为多个标签的平均AUC，损失函数为多个标签的平均交叉熵。
```python
hub.MultiLabelClassifierTask(
    feature,
    num_classes,
    feed_list,
    data_reader,
    startup_program=None,
    config=None,
    hidden_units=None,
    metrics_choices="default"):
```

**参数**
> * feature (fluid.Variable): 
> * num_classes (int): 分类任务的类别数量
> * feed_list (list): 待feed变量的名字列表
> * data_reader: 提供数据的Reader
> * startup_program (fluid.Program): 存储了模型参数初始化op的Program，如果未提供，则使用fluid.default_startup_program()
> * config ([RunConfig](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-RunConfig)): 运行配置
> * metrics_choices("default" or list $\subset$ ["precision","recall","f1"]): 任务训练过程中需要计算的评估指标，默认为“default”，此时等效于["f1", "precision", "recall"]。metrics_choices支持训练过程中同时评估多个指标，其中指定的第一个指标将被作为主指标用于判断当前得分是否为最佳分值，例如["f1", "precision"]，"f1"将作为主指标，参与最佳模型的判断中；"precision"只计算并输出，不参与最佳模型的判断。

**返回**

`MultiLabelClassifierTask`

**示例**

[多标签分类](https://github.com/PaddlePaddle/PaddleHub/blob/release/v1.1.0/demo/multi-label-classification/multi_label_classifier.py)