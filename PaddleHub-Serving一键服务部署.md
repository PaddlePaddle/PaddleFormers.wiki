## Hub-Serving一键服务部署
Hub-Serving为Module的在线预测提供一键部署功能，可基于PaddleHub提供在线预测服务，通过命令行方式一键启动服务后，可提供对外预测接口供在线预测。  
用户可基于Hub-Serving，通过实现自己的预训练模型，完成各具特色的在线预测服务，如：在线词法分析服务、在线人脸识别服务、在线目标检测服务等。  
### Hub-Serving启动方式
目前Hub-Serving支持两种命令行启动方式。
#### 1. 利用选项配置启动Hub-Serving
完整命令如下：

```shell
$ hub serving --start --modules [Module1==Version1, Module2==Version2, ...] --port XXXX --use_gpu --use_multiprocess
```

其中:  

> `--start` : 启动Hub-Serving，必选项 
> 
> `--modules/-m` : Hub-Serving预安装模型，以多个Module==Version键值对的形式列出，Version可以忽略，默认下载、安装该Module的最新版本，至少列出一个Module  
>
> `--port/-p` : Hub-Serving对外提供预测服务的端口，默认为8888  
>
> `--use_gpu` : 是否采用GPU进行预测，默认非不启用GPU预测。添加--use_gpu选项表示用GPU进行预测，必须安装paddlepaddle-gpu  
>
> `--use_multiprocess` : 是否启用并发方式，默认为单进程方式

#### 2. 利用文件配置启动Hub-Serving
完整命令如下：  
> hub serving --start --config/-c file_path  

其中：  

> --config/-c:利用指定文件配置Hub-Serving  

配置文件为json文件，格式如下：  

> {  
>  "modules_info": [  
>  {  
>    "module": "lac",  
>    "version": "1.0.0",  
>    "batch_size": 200,  
>    "queue_size": 200  
>  },  
>  {  
>    "module": "senta_lstm",  
>    "version": "1.0.0",  
>    "batch_size": 1,  
>    "queue_size": 200  
>  },  
>  {  
>    "module": "yolov3_coco2017",  
>    "version": "1.0.0",  
>    "batch_size": 1,  
>    "queue_size": 10  
>  }  
> ],  
>  "use_gpu": false,  
>  "port": 8888  
> }  

其中各参数含义分别如下：  

> modules_info：Module信息列表。每个列表项为一个Module，包括名字(module)、版本(version)、批处理大小(batch_size)、工作队列长度(queue_size)。其中，batch_size为Module每次预测使用的数据数量，queue_size为此Module最多能同时处理的数据数量，如 
 {"module":"yolov3_coco2017","version":"1.0.0","batch_size":1,"queue_size":10}  表示使用版本为1.0.0的yolov3_coco2017进行预测，每次预测使用一张图片，最多有10张图片等待处理  
> use_gpu:是否使用gpu进行预测。use_gpu为true时，指定使用gpu进行预测，需要安装paddlepaddle-gpu；use_gpu为false时，指定不使用gpu进行预测  
> port:Hub-Serving对外提供预测服务的端口  
### Hub-Serving部署在线预测服务方式
以部署lac在线服务为例，采用Hub-Serving部署在线预测服务的流程如下：
#### 1 启动Hub-Serving
##### a）利用选项启动
> hub serving --start --modules lac==1.0.0 
##### b) 利用文件启动
> hub serving --start --config serving_config.json
其中serving_config.json内容如下:
> {
>  "modules_info": [  
>  {  
>    "module": "lac",  
>    "version": "1.0.0",  
>    "batch_size": 100,  
>    "queue_size": 200  
>  }  
> ],  
>  "use_gpu": false,  
>  "port": 8888  
> }  
#### 2 等待启动完成
启动之后等待命令行显示： 
> Running on http://0.0.0.0:8888/ (Press CTRL+C to quit)  
此时Hub-Serving服务就启动了。 
#### 3 利用python脚本进行验证
```python
# coding: utf8
import requests
  
if __name__ == "__main__":
    text_list = ["今天天气不错", "今天是个好日子"]
    text = {"input_text": text_list}
    url = "http://0.0.0.0:8888/predict/text/lac"
    r = requests.post(url=url, data=text)
```
#### 4 利用curl命令进行验证
curl -X POST -d "input_text=今天天气很好" -d "input_text=你好" http://0.0.0.0:8888/predict/text/lac
#### 5 退出Hub-Serving
在启动Hub-Serving的命令行，键入ctrl+c，停止并退出Hub-Serving。
#### * 完成自己的web服务
用户可自己编写前端页面，Hub-Serving通过暴露以下http接口进行在线预测服务。  
* def predict_iamge(module_name):  
通过url=http://0.0.0.0:8888/predict/image/<module_name>，发送post请求可调用此接口进行预测。  
module_name以url组成成分的形式传递，表示要调用的module，利用post发送表单或文件到此接口即可得到预测结果。  
表单格式为{"input_img":["图片1的base64编码", "图片2的base64编码"]}。  
文件格式为{"input_img":["file1", "file2", ...]。  
选择发送表单或发送文件都可以调用此接口，两种方式选择一种即可。
此接口返回一个json表单，格式为{"result":result},其中作为value的result值由调用的具体模型而定。
* def predict_text(module_name):  
通过url=http://0.0.0.0:8888/predict/text/<module_name>，发送post请求可调用此接口进行预测。  
module_name以url组成成分的形式传递，表示要调用的module，利用post发送表单到此接口即可得到预测结果。表单格式为{"input_text":[文本1, 文本2, ...]}。  
此接口返回一个json表单，格式为{"result":result}，其中作为value的result值由调用的具体模型而定。