采用深度学习的目标检测方法。数据集使用了有向检测框（oriented bounding boxes, OBB）进行标注，选择支持OBB的模型架构。以RoI Transformer为例，它是一种能够处理旋转目标检测问题的有效模型呀

尾矿库检测数据集，1183张图像（deal为1024×1024尺寸），1728个尾矿实例，数据量2GB；数据集分别在2016年、2018年、2020年和2021年采集四年不同的样本数据，数据都基于国内光学卫星图像；使用有向检测框标记![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b944fb00708d4d35b451550cabeab3d8.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/efdcc797a71948248aed3432dab63817.png)
2
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7968323843874600868cdccee56f0a39.png)以RoI Transformer为例，它是一种能够处理旋转目标检测问题的有效模型。

### 1. 环境配置

首先确保安装必要的库：

```bash
pip install torch torchvision mmcv-full mmdet opencv-python
```

`mmcv-full`和`mmdet`是MMDetection框架的核心依赖，提供了丰富的预训练模型和工具来简化目标检测任务。

### 2. 数据准备

假设您的数据结构如下：

```
/path/to/tailings_dam_dataset/
    ├── images/
    │   ├── img1.jpg
    │   ├── img2.jpg
    │   └── ...
    ├── annotations/
    │   ├── img1.txt
    │   ├── img2.txt
    │   └── ...
```

每个`.txt`文件包含一个图像中所有尾矿实例的有向检测框信息，格式可能类似于：`class x_center y_center width height angle`。

编写一个脚本将这些信息转换为COCO格式，因为MMDetection支持COCO格式的数据输入。

```python
import json
import os

def convert_to_coco(annotations_dir, images_dir):
    coco_format = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "tailings"}]}
    image_id = 0
    annotation_id = 0
    
    for txt_file in os.listdir(annotations_dir):
        with open(os.path.join(annotations_dir, txt_file), 'r') as f:
            lines = f.readlines()
        
        image_path = os.path.join(images_dir, txt_file.replace('.txt', '.jpg'))
        height, width = cv2.imread(image_path).shape[:2]
        
        image_info = {
            "id": image_id,
            "file_name": os.path.basename(image_path),
            "width": width,
            "height": height,
        }
        coco_format["images"].append(image_info)
        
        for line in lines:
            parts = list(map(float, line.strip().split()))
            annotation = {
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [parts[0], parts[1], parts[2], parts[3]],  # x_center, y_center, width, height
                "area": parts[2] * parts[3],
                "iscrowd": 0,
                "attributes": {"angle": parts[4]}  # 添加角度信息
            }
            coco_format["annotations"].append(annotation)
            annotation_id += 1
        
        image_id += 1
    
    with open('tailings_dam_dataset_coco.json', 'w') as f:
        json.dump(coco_format, f)

convert_to_coco('/path/to/annotations', '/path/to/images')
```

### 3. 模型配置与训练

下载并配置RoI Transformer模型：

- 首先克隆MMDetection仓库，并切换到支持RoI Transformer的分支或版本。
  
```bash
git clone https://github.com/open-mmlab/mmdetection.git
cd mmdetection
pip install -r requirements/build.txt
pip install -v -e .
```

- 创建一个新的配置文件`roi_transformer_tailings.py`，根据您的需求调整参数：

```python
_base_ = [
    '../_base_/models/roi_transformer_r50_fpn.py',
    '../_base_/datasets/coco_detection.py',  # 使用自定义的COCO格式
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]

dataset_type = 'CocoDataset'
data_root = '/path/to/tailings_dam_dataset/'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_attr=True),  # 加载属性，如角度
    dict(type='Resize', img_scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_attrs']),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1024, 1024),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        type=dataset_type,
        ann_file=data_root + 'tailings_dam_dataset_coco.json',
        img_prefix=data_root + 'images/',
        pipeline=train_pipeline),
    val=dict(
        type=dataset_type,
        ann_file=data_root + 'tailings_dam_dataset_coco.json',
        img_prefix=data_root + 'images/',
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        ann_file=data_root + 'tailings_dam_dataset_coco.json',
        img_prefix=data_root + 'images/',
        pipeline=test_pipeline))
evaluation = dict(interval=1, metric='bbox')
```

### 4. 训练模型

执行训练命令：

```bash
python tools/train.py configs/your_config/roi_transformer_tailings.py
```

### 5. 模型评估与推理

在验证集或测试集上评估模型性能：

```bash
python tools/test.py configs/your_config/roi_transformer_tailings.py \
    work_dirs/roi_transformer_tailings/latest.pth \
    --eval bbox
```

通过上述步骤，您可以构建一个用于尾矿库检测的系统，利用有向检测框准确地识别和定位尾矿实例。请根据实际情况调整模型参数、超参数及数据增强策略，以获得最佳性能。
