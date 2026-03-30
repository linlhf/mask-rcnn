# Mask R-CNN 实例分割

基于 PyTorch / torchvision 的 Mask R-CNN 实例分割模型，在 PennFudanPed 行人数据集上训练。

## 项目结构

```
.
├── tv-training-code.py    # 主训练脚本（配置化设计）
├── run_ablation.py        # 消融实验批量调度脚本
├── transforms.py           # 数据增强自定义实现
├── engine.py              # 训练引擎（COCO evaluation 集成）
├── coco_utils.py          # COCO 数据格式工具
├── coco_eval.py           # COCO 评估器
├── visualize.py           # 可视化工具
├── utils.py               # 通用工具函数
├── plot_train.py          # 训练曲线绘制
├── analyze_all.py         # 实验结果分析
├── pyproject.toml         # 项目依赖
└── logs/                  # 实验日志（不含模型权重）
```

## 快速开始

```bash
# 安装依赖
pip install torch torchvision
pip install pycocotools

# 训练（默认配置）
python tv-training-code.py

# 自定义实验
python tv-training-code.py --transforms '["ToTensor","RandomHorizontalFlip(0.5)"]' --exp-name "flip_test"
```

## 实验配置

在 `tv-training-code.py` 顶部的 `DEFAULT_CONFIG` 字典中修改：

- `model.architecture`：maskrcnn_resnet50_fpn / maskrcnn_resnet50_fpn_v2
- `training.optimizer`：SGD / Adam / AdamW
- `training.lr_scheduler`：StepLR / MultiStepLR / CosineAnnealingLR
- `transforms.train`：数据增强策略列表
