# 如何使用PaddleHub进行图像分类迁移

Fine-tune是迁移学习中使用得最多的方式之一。

其主要思想是通过对预训练模型进行结构和参数的 **微调**  来实现模型迁移，从而达到模型适应新领域(Domain)数据的目的。

本文以Kaggle的猫狗分类数据集为例子，详细了介绍如何在PaddleHub中进行CV方向的finetune。

## 一、准备工作

在开始进行fine-tune前，我们需要完成以下工作准备：

### 1. 安装PaddlePaddle

PaddleHub是基于PaddlePaddle的预训练模型管理框架，使用PaddleHub前需要先安装PaddlePaddle，如果您本地已经安装了CPU或者GPU版本的PaddlePaddle，那么可以跳过以下安装步骤。

```shell
# 安装cpu版本的PaddlePaddle
$ pip install paddlepaddle
```

我们推荐您使用大于1.4.0版本的PaddlePaddle，如果您本地版本较低，使用如下命令进行升级
```shell
$ pip install --upgrade paddlepaddle
```

在安装过程中如果遇到问题，您可以到[Paddle官方网站](http://www.paddlepaddle.org/)上查看解决方案

### 2. 安装PaddleHub

通过以下命令来安装PaddleHub

```shell
$ pip install paddlehub
```

如果在安装过程中遇到问题，您可以查看下[FAQ](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-FAQ)来查找问题解决方案，如果无法解决，请在[Issue](https://github.com/PaddlePaddle/PaddleHub/issues)中反馈问题，我们会尽快分析解决

## 二、选择合适的模型

首先导入必要的python包

```python
# -*- coding: utf8 -*-
import paddlehub as hub
import paddle.fluid as fluid
```

接下来我们要在PaddleHub中选择合适的预训练模型来Finetune，由于猫狗分类是一个图像分类任务，因此我们使用经典的ResNet-50作为预训练模型。PaddleHub提供了丰富的图像分类预训练模型，包括了最新的神经网络架构搜索类的PNASNet，我们推荐您尝试不同的预训练模型来获得更好的性能。

```python
module_map = {
    "resnet50": "resnet_v2_50_imagenet",
    "resnet101": "resnet_v2_101_imagenet",
    "resnet152": "resnet_v2_152_imagenet",
    "mobilenet": "mobilenet_v2_imagenet",
    "nasnet": "nasnet_imagenet",
    "pnasnet": "pnasnet_imagenet"
}

module_name = module_map["resnet50"]
module = hub.Module(name = module_name)
```

## 三、数据准备

接着需要加载图片数据集。为了快速体验，我们直接加载paddlehub提供的猫狗分类数据集，如果想要使用自定义的数据进行体验，请查看`自定义数据`

```python
# 直接用PaddleHub提供的数据集
dataset = hub.dataset.DogCat()
```
## 四、生成Reader

接着生成一个图像分类的reader，reader负责将dataset的数据进行预处理，接着以特定格式组织并输入给模型进行训练。

当我们生成一个图像分类的reader时，需要指定输入图片的大小

```python
data_reader = hub.reader.ImageClassificationReader(
    image_width=module.get_expected_image_width(),
    image_height=module.get_expected_image_height(),
    images_mean=module.get_pretrained_images_mean(),
    images_std=module.get_pretrained_images_std(),
    dataset=dataset)
```

## 五、选择运行时配置

在进行Finetune前，我们可以设置一些运行时的配置，例如如下代码中的配置，表示：

> `use_cuda`：设置为False表示使用CPU进行训练。如果您本机支持GPU，且安装的是GPU版本的PaddlePaddle，我们建议您将这个选项设置为True；
>
> `epoch`：要求Finetune的任务只遍历1次训练集；
>
> `batch_size`：每次训练的时候，给模型输入的每批数据大小为32，模型训练时能够并行处理批数据，因此batch_size越大，训练的效率越高，但是同时带来了内存的负荷，过大的batch_size可能导致内存不足而无法训练，因此选择一个合适的batch_size是很重要的一步；
>
> `log_interval`：每隔10 step打印一次训练日志；
>
> `eval_interval`：每隔50 step在验证集上进行一次性能评估；
>
> `checkpoint_dir`：将训练的参数和数据保存到cv_finetune_turtorial_demo目录中；
>
> `strategy`：使用DefaultFinetuneStrategy策略进行finetune；

更多运行配置，请查看[RunConfig](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub-API:-RunConfig)

```python
config = hub.RunConfig(
    use_cuda=False,
    num_epoch=1,
    checkpoint_dir="cv_finetune_turtorial_demo",
    batch_size=32,
    log_interval=10,
    eval_interval=50,
    strategy=hub.finetune.strategy.DefaultFinetuneStrategy())
```

## 六、组建Finetune Task

完成上述准备工作后，我们开始组建一个Task。

由于猫狗分类是一个二分类的任务，而我们下载的分类module是在ImageNet数据集上训练的千分类模型，所以我们需要对模型进行简单的微调，把模型改造为一个二分类模型：

1. 获取module的上下文环境，包括输入和输出的变量，以及Paddle Program；
2. 从输出变量中找到特征图提取层feature_map；
3. 在feature_map后面接入一个全连接层，生成Task；

```python
input_dict, output_dict, program = module.context(trainable=True)

img = input_dict["image"]
feature_map = output_dict["feature_map"]

feed_list = [img.name]

task = hub.ImageClassifierTask(
        data_reader=data_reader,
        feed_list=feed_list,
        feature=feature_map,
        num_classes=dataset.num_labels,
        config=config)
```

## 七、开始Finetune

我们选择`finetune_and_eval`接口来进行模型训练，这个接口在finetune的过程中，会周期性的进行模型效果的评估，以便我们了解整个训练过程的性能变化。

```python
task.finetune_and_eval()
```

## 九、查看训练过程的效果

训练过程中的性能数据会被记录到本地，我们可以通过[tb-paddle](https://github.com/linshuliang/tb-paddle)来可视化这些数据。

我们在shell中输入以下命令来启动tb-paddle，其中`${HOST_IP}`为本机IP，需要用户自行指定，单机运行时可以指定为“0.0.0.0”。${PORT}为tb-paddle启动端口,单机运行时，指定为6***(例如6969)； 在服务器上运行时，指定为8***（例如8989）。
```shell
$ tensorboard --logdir ./cv_finetune_turtorial_demo/visualization --host ${HOST_IP} --port ${PORT}
```

启动服务后，我们使用浏览器访问`${HOST_IP}:${PORT}`，可以看到训练以及预测的loss曲线和accuracy曲线
<div align=center><img src="https://github.com/PaddlePaddle/PaddleHub/wiki/images/imgcls.png" width="100%" height="100%"></div>

## 八、使用模型进行预测

当Finetune完成后，我们使用模型来进行预测，整个预测流程可以复用训练流程的大部分代码，唯一需要修改的，就是调用task的predic接口进行预测

通过以下命令来获取测试的图片
`注意`：以下示例仍然以猫狗分类为例子，其他数据集所用的测试图片请自行准备
```shell
$ wget --no-check-certificate https://paddlehub.bj.bcebos.com/resources/test_img_cat.jpg
$ wget --no-check-certificate https://paddlehub.bj.bcebos.com/resources/test_img_dog.jpg
```

预测代码如下：
```python
data = ["./test/test_img_daisy.jpg", "./test/test_img_roses.jpg"]
label_map = dataset.label_dict()
index = 0
# get classification result
run_states = task.predict(data=data)
results = [run_state.run_results for run_state in run_states]
for batch_result in results:
    # get predict index
    batch_result = np.argmax(batch_result, axis=2)[0]
    for result in batch_result:
        index += 1
        result = label_map[result]
        print("input %i is %s, and the predict result is %s" %
              (index, data[index - 1], result))
```
