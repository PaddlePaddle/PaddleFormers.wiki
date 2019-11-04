# Hub-Serving一键服务部署

## 简介

Hub-Serving为Module提供一键部署功能，通过命令行方式一键启动服务后，可提供Module的在线预测服务。

<br/>

## 使用介绍

`启动命令`

```shell
$ hub serving --start \
              --config config.yaml \
              --modules [Module1==Version1, Module2==Version2, ...] \
              --port XXXX \
              --use_gpu \
              --use_multiprocess 
```

`命令参数`

|参数|用途|备注|
|-|-|-|
|--start|启动Hub-Serving|必选|
|--modules/-m|Hub-Serving预安装模型，以多个Module==Version键值对的形式列出，Version可以忽略，默认下载、安装该Module的最新版本，至少列出一个Module||
|--port/-p|Hub-Serving对外提供预测服务的端口，默认为8888||
|--use_gpu|是否采用GPU进行预测，默认非不启用GPU预测。添加--use_gpu选项表示用GPU进行预测，必须安装paddlepaddle-gpu||
|--use_multiprocess|是否启用并发方式，默认为单进程方式||

`配置文件`

配置文件为json文件，格式如下：  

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
  "port": 8888  
}
```

其中各参数含义分别如下：  

> modules_info：Module信息列表。每个列表项为一个Module，包括名字(module)、版本(version)、批处理大小(batch_size)、工作队列长度(queue_size)。其中，batch_size为Module每次预测使用的数据数量，queue_size为此Module最多能同时处理的数据数量，如 
 {"module":"yolov3_coco2017","version":"1.0.0","batch_size":1,"queue_size":10}  表示使用版本为1.0.0的yolov3_coco2017进行预测，每次预测使用一张图片，最多有10张图片等待处理
>
> use_gpu:是否使用gpu进行预测。use_gpu为true时，指定使用gpu进行预测，需要安装paddlepaddle-gpu；use_gpu为false时，指定不使用gpu进行预测
>  
> port:Hub-Serving对外提供预测服务的端口  

<br/>

## 使用示例

以部署lac在线服务为例，采用Hub-Serving部署在线预测服务的流程如下：

### 1 启动Hub-Serving

```shell
hub serving --start --modules lac==1.0.0 
```
启动之后等待命令行显示： 
```text
Running on http://0.0.0.0:8888/ (Press CTRL+C to quit)
```  
此时Hub-Serving服务就启动了

### 2 利用python脚本进行验证
```python
# coding: utf8
import requests
  
if __name__ == "__main__":
    text_list = ["今天天气不错", "今天是个好日子"]
    text = {"input_text": text_list}
    url = "http://0.0.0.0:8888/predict/text/lac"
    r = requests.post(url=url, data=text)
```
### 3 利用curl命令进行验证
curl -X POST -d "input_text=今天天气很好" -d "input_text=你好" http://0.0.0.0:8888/predict/text/lac

### 4 退出Hub-Serving
在启动Hub-Serving的命令行，键入ctrl+c，停止并退出Hub-Serving