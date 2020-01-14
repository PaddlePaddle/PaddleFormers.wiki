# Task

在PaddleHub中，Task代表了一个Fine-tune的任务。任务中包含了执行该任务相关的Program、数据Reader、运行配置等内容。

## 基本概念

关于Task的基本方法和属性，请参考[BaseTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-BaseTask)进行了解。

## 预置Task

PaddleHub预置了常见任务的Task，每种Task都有自己特有的应用场景以及提供了对应的度量指标，用于适应用户的不同需求。预置的任务类型如下：

* 图像分类任务
[ImageClassifierTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-ImageClassifierTask)
* 文本分类任务
[TextClassifierTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-TextClassifierTask)
* 序列标注任务
[SequenceLabelTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-SequenceLabelTask)
* 多标签分类任务
[MultiLabelClassifierTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-MultiLabelClassifierTask)
* 回归任务
[RegressionTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-RegressionTask)
* 阅读理解任务
[ReadingComprehensionTask](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API-:-ReadingComprehensionTask)

## 自定义Task

如果这些Task不支持您的特定需求，您也可以通过继承BasicTask来实现自己的任务，具体实现细节参见[自定义Task](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub:-%E8%87%AA%E5%AE%9A%E4%B9%89Task)

## 改写Task内置方法

如果Task内置方法不满足您的需求，您可以通过Task支持的Hook机制改写方法实现，详细信息参见[Hook机制改写Task内置方法](https://github.com/PaddlePaddle/PaddleHub/wiki/%E4%BA%8B%E4%BB%B6%E5%9B%9E%E8%B0%83Hook%E6%9C%BA%E5%88%B6%E6%94%AF%E6%8C%81%E8%87%AA%E5%AE%9A%E4%B9%89%E6%94%B9%E5%86%99Task%E5%86%85%E7%BD%AE%E6%96%B9%E6%B3%95)
