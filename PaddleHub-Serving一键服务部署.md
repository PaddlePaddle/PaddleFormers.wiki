# Hub-Serving一键服务部署

## 简介

Hub-Serving为Module提供一键部署功能，通过命令行方式一键启动服务后，可提供Module的在线预测服务。

<br/>

## 命令

### 启动方式一

```shell
$ hub serving start --modules [Module1==Version1, Module2==Version2, ...] \
                    --port XXXX \
                    --use_gpu \
                    --use_multiprocess
```

**参数**：

|参数|用途|
|-|-|
|--modules/-m|Hub-Serving预安装模型，以多个Module==Version键值对的形式列出<br/>*`当不指定Version时，默认选择最新版本`*|
|--port/-p|服务端口，默认为8866|
|--use_gpu|使用GPU进行预测，必须安装paddlepaddle-gpu|
|--use_multiprocess|是否启用并发方式，默认为单进程方式|

**示例**

```shell
$ hub serving start --modules lac senta==1.0.0
```

<br/>

### 启动方式二

```shell
$ hub serving start --config CONFIG_FILE
```

**参数**：

|参数|用途|
|-|-|
|--config/-c|指定配置文件，文件中列出了相关配置信息|

**示例**

```shell
$ hub serving start --config config.yaml
```

`config.yaml`格式如下：  

```json
{  
  "modules_info": [  
    {  
       "module": "lac",  
       "version": "1.0.0",  
       "batch_size": 200,  
       "queue_size": 200  
    },  
    {  
       "module": "senta_lstm",  
       "version": "1.0.0",  
       "batch_size": 1,  
       "queue_size": 200  
    }
  ],  
  "use_gpu": false,  
  "port": 8866,
  "use_multiprocess": false
}
```
其中batch_size表示预测时的样本批次，queue_size表示队列长度

## 使用示例

详见[示例](https://github.com/PaddlePaddle/PaddleHub/tree/release/v1.3/demo/serving)