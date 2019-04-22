## CVReader

### `class paddlehub.dataset.cv_reader.ImageClassificationReader(image_width, image_height, dataset, channel_order="RGB", images_mean=None, images_std=None, data_augmentation=False)`

### 参数
> * image_width: 预期经过reader处理后的图像宽度
>
> * image_height: 预期经过reader处理后的图像高度
>
> * dataset: 数据集
>
> * channel_order: 预期经过reader处理后的图像通道顺序。默认为RGB
>
> * images_mean: 进行标准化处理时所减均值。默认为None
>
> * images_std: 进行标准化处理时所除标准差。默认为None
>
> * data_augmentation: 是否使用图像增广，当开启这个选项时，会对输入数据进行随机变换，包括左右对换，上下倒置，旋转一定的角度，对比度调整等
>