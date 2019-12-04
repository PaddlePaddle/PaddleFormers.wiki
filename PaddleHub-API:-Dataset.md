PaddleHub提供以下数据集可供下载：

### Class `hub.dataset.ChnSentiCorp`

ChnSentiCorp 是中文情感分析数据集，其目标是判断一段话的情感态度。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.ChnSentiCorp()
> ```

### Class `hub.dataset.LCQMC`

LCQMC 是哈尔滨工业大学在自然语言处理国际顶会 COLING2018 构建的问答匹配中文数据集，其目标是判断两个问题的语义是否相同。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.LCQMC()
> ```

### Class `hub.dataset.NLPCC_DPQA`

NLPCC_DPQA 是由国际自然语言处理和中文计算会议NLPCC于2016年举办的评测任务，其目标是选择能够回答问题的答案。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.NLPCC_DPQA()
> ```

### Class `hub.dataset.MSRA_NER`

MSRA-NER(SIGHAN 2006) 数据集由微软亚研院发布，其目标是命名实体识别，是指识别中文文本中具有特定意义的实体，主要包括人名、地名、机构名等。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.MSRA-NER()
> ```

### Class `hub.dataset.Toxic`

Toxic 是英文多标签分类数据集，其目标是将一段话打上6个标签，toxic(恶意),severetoxic(穷凶极恶),obscene(猥琐),threat(恐吓),insult(侮辱),identityhate(种族歧视)，这些标签并不是互斥的。即这段话可以打上多个标签。
如

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.Toxic()
> ```

### Class `hub.dataset.SQUAD`

SQUAD 是英文阅读理解数据集，给定一个段落文本以及一个问题，其目标是在该段落中找到问题的答案位置。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.SQUAD()
> ```

### Class `hub.dataset.GLUE`

GLUE是一个英文数据集集合，包含9项自然语言理解任务：

- 文本分类任务CoLA，其目标是给定一个句子，判断其语法正确性。
- 情感分析任务SST-2，其目标是给定一个句子，判断其情感极性。
- 句子对分类任务MRPC，其目标是给定两个句子，判断它们是否具有相同的语义关系。
- 回归任务STS-B，其目标是给定两个句子，计算它们的语义相似性。
- 句子对分类任务QQP，其目标是给定两个句子，判断它们是否具有相同的语义关系。
- 文本推理任务MNLI，其目标是给定前提与假设，判断它们的逻辑关系（“矛盾“ / “中立” / “蕴含”）。该数据集又分为“匹配”与“不匹配”两个版本，“匹配”与“不匹配”指的是训练集与测试集的数据来源是否一致，是否属于相同领域风格的文本。在PaddleHub中，您可以通过“MNLI-m”和"MNLI-mm"来指定不同的版本
- 问题推理任务QNLI，其目标是给定问题，判断它的回答是否正确。
- 文本蕴含任务RTE，其目标是给定两个句子，判断它们是否具有蕴含关系。
- 文本蕴含任务WNLI，其目标是给定两个句子，判断它们是否具有蕴含关系。由于该数据集存在一些问题，我们暂时没有实现该数据集。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.GLUE(sub_dataset='SST-2')
> MNLI_Matched = hub.dataset.GLUE(sub_dataset='MNLI-m')
> MNLI_MisMatched = hub.dataset.GLUE(sub_dataset='MNLI-mm')
> ```

### Class `hub.dataset.XNLI`

XNLI是一个跨语言自然语言推理数据集，其目标是给定前提与假设，判断它们的逻辑关系（“矛盾“ / “中立” / “蕴含”）。XNLI的验证集与测试集包含15种语言版本，在BERT与ERNIE中，它的训练集来自英文数据集MNLI，将其翻译至对应的语言版本即可。我们采用了相同的数据集方案，并划分了15种语言的数据集：

<table>
<thead>
</thead>
<tbody><tr>
  <td align="center">ar - Arabic</td>
  <td align="center">bg - Bulgarian</td>
  <td align="center">de - German</td>
</tr>
<tr>
  <td align="center">el - Greek</td>
  <td align="center">en - English</td>
  <td align="center">es - Spanish </td>
</tr>
<tr>
  <td align="center">fr - French </td>
  <td align="center">hi - Hindi</td>
  <td align="center">ru - Russian</td>
</tr>
<tr>
  <td align="center">sw - Swahili </td>
  <td align="center">th - Thai</td>
  <td align="center">tr - Turkish</td>
</tr>
<tr>
  <td align="center">ur - Urdu </td>
  <td align="center">vi - Vietnamese</td>
  <td align="center">zh - Chinese</td>
</tr>
</tbody></table>

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.XNLI(language='zh')
> ```

### Class `hub.dataset.TNews`

TNews是今日头条中文新闻（短文本）分类数据集，其目标是为短新闻进行分类。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.TNews()
> ```

### Class `hub.dataset.INews`

INews是一个互联网情感分析任务，其目标是判断中文文本的情感倾向。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.INews()
> ```

### Class `hub.dataset.DRCD`

DRCD是台达阅读理解数据集，属于通用领域繁体中文机器阅读理解数据集。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.DRCD()
> ```

### Class `hub.dataset.CMRC2018`

CMRC2018聚焦基于篇章片段抽取的中文阅读理解，给定篇章、问题，其目标是从篇章中抽取出连续片段作为答案。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.CMRC2018()
> ```

### Class `hub.dataset.BQ`

BQ是一个智能客服中文问句匹配数据集，该数据集是自动问答系统语料，共有120,000对句子对，并标注了句子对相似度值，取值为0或1（0表示不相似，1表示相似）。数据中存在错别字、语法不规范等问题，但更加贴近工业场景。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.BQ()
> ```

### Class `hub.dataset.IFLYTEK`

IFLYTEK是一个中文长文本分类数据集，该数据集共有1.7万多条关于app应用描述的长文本标注数据，包含和日常生活相关的各类应用主题，共119个类别："打车":0,"地图导航":1,"免费WIFI":2,"租车":3,….,"女性":115,"经营":116,"收款":117,"其他":118(分别用0-118表示)。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.IFLYTEK()
> ```

### Class `hub.dataset.THUCNEWS`

THUCNEWS是一个中文长文本分类数据集，该数据集共有4万多条中文新闻长文本标注数据，共14个类别: "体育":0, "娱乐":1, "家居":2, "彩票":3, "房产":4, "教育":5, "时尚":6, "时政":7, "星座":8, "游戏":9, "社会":10, "科技":11, "股票":12, "财经":13。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.THUCNEWS()
> ```

### Class `hub.dataset.DogCatDataset`

DOGCAT 是由Kaggle提供的数据集，用于图像二分类，其目标是判断一张图片是猫或是狗。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.DogCatDataset()
> ```

### Class `hub.dataset.Food101Dataset`

FOOD101 是由Kaggle提供的数据集，含有101种类别，其目标是判断一张图片属于101种类别中的哪一种类别。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.Food101Dataset()
> ```

### Class `hub.dataset.Indoor67Dataset`

INDOOR数据集是由麻省理工学院发布，其包含67种室内场景，其目标是识别一张室内图片的场景类别。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.Indoor67Dataset()
> 
> ```

### Class `hub.dataset.FlowersDataset`

FLOWERS数据集是是公开花卉数据集，一共有5种类型，用于做图像分类。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.FlowersDataset()
> 
> ```

### Class `hub.dataset.StanfordDogsDataset`

STANFORD_DOGS数据集是斯坦福大学发布，其包含120个种类的狗，用于做图像分类。

**示例**

> ```python
> import paddlehub as hub
> 
> dataset = hub.dataset.StanfordDogsDataset()
> 
> ```

若您想在自定义数据集上完成FineTune，请查看[PaddleHub适配自定义数据完成FineTune](https://github.com/PaddlePaddle/PaddleHub/wiki/PaddleHub%E9%80%82%E9%85%8D%E8%87%AA%E5%AE%9A%E4%B9%89%E6%95%B0%E6%8D%AE%E5%AE%8C%E6%88%90FineTune)