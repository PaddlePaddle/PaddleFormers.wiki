# 问题一

**现象**

使用`pip install paddlehub`时提示`Could not find a version that satisfies the requirement paddlehub (from versions: )`

**原因**

这可能是因为pip指向了一个pypi的镜像源，该镜像源没有及时同步paddlehub版本导致

**解决方法**

使用如下命令来安装

```shell
$ pip install -i https://pypi.org/simple/ paddlehub
```
# 问题二

**现象**

使用paddlehub时，提示`ModuleNotFoundError: No module named 'paddle'`

**原因**

这是因为PaddleHub依赖于PaddlePaddle，用户需要自行安装合适的PaddlePaddle版本

**解决方法**

如果机器不支持GPU，那么使用如下命令来安装PaddlePaddle的CPU版本
```shell
$ pip install paddlepaddle
```

如果机器支持GPU，则使用如下命令来安装PaddlePaddle的GPU版本
```shell
$ pip install paddlepaddle-gpu
```

# 问题三

**现象**

利用PaddleHub ernie/bert进行Finetune时，提示`paddle.fluid.core_avx.EnforceNotMet: Input ShapeTensor cannot be found in Op reshape2`等信息

**原因**

这是因为ernie/bert module的创建时和此时运行环境中PaddlePaddle版本不对应。

**解决方法**

首先将PaddlePaddle和PaddleHub升级至最新版本，同时将ernie卸载。

如果机器不支持GPU，那么使用如下命令来安装PaddlePaddle的CPU版本
```shell
$ pip install --upgrade paddlepaddle
$ pip install --upgrade paddlehub
$ hub uninstall ernie
```

如果机器支持GPU，则使用如下命令来安装PaddlePaddle的GPU版本
```shell
$ pip install --upgrade paddlepaddle-gpu
$ pip install --upgrade paddlehub
$ hub uninstall ernie
```

# 问题四

**现象**

使用paddlehub时，无法下载预置数据集、module的等现象

**原因**

PaddleHub中的预训练模型和预置数据集都需要通过服务端进行下载，因此Paddle Hub默认用户访问外网权限。
可以通过以下命令确认是否可以访问外网。

```python
import requests

res = requests.get('http://paddlepaddle.org.cn/paddlehub/search', {'word': 'ernie', 'type': 'Module'})
print(res)

# the common result is like this:
# <Response [200]>
```

# 问题五

**问题**

PaddleHub Module是否支持多线程，如何加快Module训练或预测的速度。

**回复**

PaddleHub Module不支持多线程，可以通过使用GPU、加大batch_size等措施加速训练或者预测。
以下示例为加速LAC Module分词的方法：

```python
results = lac.lexical_analysis(data=inputs, use_gpu=True, batch_size=10)
```

# 问题六

**问题**

如何获取输入句子经过ERNIE编码后的句子表示Embedding？

**回复**

参考以下示例代码：



```python
import os
import argparse
import paddle.fluid as fluid
import paddlehub as hub

# yapf: disable
parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--max_seq_len", type=int, default=512, help="Number of words of the longest seqence.")
parser.add_argument("--model_path", type=str, default=None, help="pretrained model")
args = parser.parse_args()
# yapf: enable.

if __name__ == '__main__':
    # Step1: load Paddlehub ERNIE pretrained model
    module = hub.Module(name="ernie")
    
    inputs, outputs, program = module.context(
        trainable=True, max_seq_len=args.max_seq_len)

    # Step2: download dataset and use ClassifyReader to read dataset
    dataset = hub.dataset.MSRA_NER()
    reader = hub.reader.SequenceLabelReader(
        dataset=dataset,
        vocab_path=module.get_vocab_path(),
        max_seq_len=args.max_seq_len)

    # Step3: fetch the sentence embeddings
    with fluid.program_guard(program):
        label = fluid.layers.data(name="label", shape=[1], dtype='int64')
        seq_len = fluid.layers.data(
            name="seq_len", shape=[1], dtype='int64')

        # Use "sequence_output" for token-level output.
        pooled_output = outputs["pooled_output"]
        place = fluid.CUDAPlace(0)
        exe = fluid.Executor(place=place)
        def if_exist(var):
            path = os.path.join(args.model_path, var.name)
            return os.path.exists(path)

        fluid.io.load_vars(exe, args.model_path, fluid.default_main_program(),
                predicate=if_exist)

        # Setup feed list for data feeder
        # Must feed all the tensor of ERNIE's module need
        feed_list = [
            inputs["input_ids"].name, inputs["position_ids"].name,
            inputs["segment_ids"].name, inputs["input_mask"].name, label.name, seq_len.name
        ]

        data_feeder = fluid.DataFeeder(feed_list = feed_list, place = place)
        for data in reader.data_generator(phase='train', batch_size=1)():
            result = exe.run(feed=data_feeder.feed(data), fetch_list = [pooled_output])
            print(result)
```

# 问题七

**问题**

在虚拟机Python2环境中使用hub命令报错“Illegal instruction” 

**回复**

请先排除numpy的版本问题：使用pip show numpy检查numpy的版本，如果是1.16.0~1.16.3会出现[numpy错误](https://github.com/numpy/numpy/issues/9532)，请pip uinstall numpy后再用pip install numpy<1.17.0安装新版本的numpy。

# 问题八

**问题**

如何修改PaddleHub的修改预训练模型存放路径？

**回复**

通过设置系统环境变量HUB_HOME，修改预训练模型存放路径