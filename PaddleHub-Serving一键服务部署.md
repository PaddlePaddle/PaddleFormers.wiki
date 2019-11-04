# Hub-Serving一键服务部署

## 简介

Hub-Serving为Module提供一键部署功能，通过命令行方式一键启动服务后，可提供Module的在线预测服务。

<br/>

## 命令

**启动方式一**：
```shell
$ hub serving start --modules [Module1==Version1, Module2==Version2, ...] \
                    --port XXXX \
                    --use_gpu \
                    --use_multiprocess
```

**启动方式二**：
```shell
$ hub serving start --config config.yaml
```

**参数**：

|参数|用途|备注|
|-|-|-|
|--start|启动Hub-Serving|必选|
|--modules/-m|Hub-Serving预安装模型，以多个Module==Version键值对的形式列出，Version可以忽略，默认下载、安装该Module的最新版本，至少列出一个Module||
|--port/-p|Hub-Serving对外提供预测服务的端口，默认为8866||
|--use_gpu|是否采用GPU进行预测，默认非不启用GPU预测。添加--use_gpu选项表示用GPU进行预测，必须安装paddlepaddle-gpu||
|--config/-c|||
|--use_multiprocess|是否启用并发方式，默认为单进程方式||

<br/>

## 配置文件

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
  "port": 8866,
  "use_multiprocess": false
}
```

<br/>

## 使用示例

以部署lac在线服务为例，采用Hub-Serving部署在线预测服务的流程如下：

### Step1. 启动Hub-Serving

```shell
hub serving --start --modules lac==1.0.0 
```
启动之后等待命令行显示，表明服务启动成功： 
```text
Running on http://0.0.0.0:8866/ (Press CTRL+C to quit)
```  

### 2 利用python脚本进行验证
```python
# coding: utf8
import requests
  
if __name__ == "__main__":
    text_list = ["今天天气不错", "今天是个好日子"]
    text = {"input_text": text_list}
    url = "http://0.0.0.0:8866/predict/text/lac"
    r = requests.post(url=url, data=text)
```
### 3 利用curl命令进行验证
curl -X POST -d "input_text=今天天气很好" -d "input_text=你好" http://0.0.0.0:8866/predict/text/lac