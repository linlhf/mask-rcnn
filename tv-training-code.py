import os
import json
import csv
from datetime import datetime
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from engine import train_one_epoch, evaluate
import utils
import transforms as T
import random


class TrainingLogger:
    """训练日志记录器"""

    def __init__(self, log_dir='./logs', exp_name=None):
        self.log_dir = log_dir
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # 生成实验目录名
        if exp_name:
            self.exp_dir = os.path.join(log_dir, f'{exp_name}_{self.timestamp}')
        else:
            self.exp_dir = os.path.join(log_dir, f'exp_{self.timestamp}')

        # 创建目录结构
        os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, 'checkpoints'), exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, 'plots'), exist_ok=True)

        # 初始化记录字典
        self.training_history = {
            'epoch': [],
            'lr': [],
            'loss': [],
            'loss_classifier': [],
            'loss_box_reg': [],
            'loss_mask': [],
            'loss_objectness': [],
            'loss_rpn_box_reg': [],
            'time_per_epoch': []
        }

        self.eval_history = {
            'epoch': [],
            'bbox_AP': [],
            'bbox_AP50': [],
            'bbox_AP75': [],
            'bbox_AP_small': [],
            'bbox_AP_medium': [],
            'bbox_AP_large': [],
            'bbox_AR': [],
            'segm_AP': [],
            'segm_AP50': [],
            'segm_AP75': [],
            'segm_AP_small': [],
            'segm_AP_medium': [],
            'segm_AP_large': [],
            'segm_AR': []
        }

        self.config = {}

    def save_config(self, config):
        """保存训练配置"""
        self.config = config
        config_path = os.path.join(self.exp_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)
        print(f"Config saved to {config_path}")

    def log_training_epoch(self, epoch, metrics):
        """记录训练epoch的指标"""
        self.training_history['epoch'].append(epoch)
        for key, value in metrics.items():
            if key in self.training_history:
                self.training_history[key].append(value)

    def log_evaluation(self, epoch, coco_eval_bbox, coco_eval_segm):
        """记录评估结果"""
        self.eval_history['epoch'].append(epoch)

        # 提取bbox指标
        bbox_stats = coco_eval_bbox.stats
        self.eval_history['bbox_AP'].append(float(bbox_stats[0]))
        self.eval_history['bbox_AP50'].append(float(bbox_stats[1]))
        self.eval_history['bbox_AP75'].append(float(bbox_stats[2]))
        self.eval_history['bbox_AP_small'].append(float(bbox_stats[3]))
        self.eval_history['bbox_AP_medium'].append(float(bbox_stats[4]))
        self.eval_history['bbox_AP_large'].append(float(bbox_stats[5]))
        self.eval_history['bbox_AR'].append(float(bbox_stats[8]))

        # 提取segm指标
        segm_stats = coco_eval_segm.stats
        self.eval_history['segm_AP'].append(float(segm_stats[0]))
        self.eval_history['segm_AP50'].append(float(segm_stats[1]))
        self.eval_history['segm_AP75'].append(float(segm_stats[2]))
        self.eval_history['segm_AP_small'].append(float(segm_stats[3]))
        self.eval_history['segm_AP_medium'].append(float(segm_stats[4]))
        self.eval_history['segm_AP_large'].append(float(segm_stats[5]))
        self.eval_history['segm_AR'].append(float(segm_stats[8]))

    def save_checkpoint(self, epoch, model, optimizer, lr_scheduler):
        """保存模型检查点"""
        checkpoint_path = os.path.join(self.exp_dir, 'checkpoints', f'model_epoch_{epoch}.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': lr_scheduler.state_dict(),
        }, checkpoint_path)

        # 保存最新的模型
        latest_path = os.path.join(self.exp_dir, 'checkpoints', 'model_latest.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': lr_scheduler.state_dict(),
        }, latest_path)

    def save_history(self):
        """保存训练历史到CSV和JSON"""
        # 保存训练历史
        train_csv_path = os.path.join(self.exp_dir, 'training_history.csv')
        with open(train_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(self.training_history.keys())
            rows = zip(*self.training_history.values())
            writer.writerows(rows)

        # 保存评估历史
        eval_csv_path = os.path.join(self.exp_dir, 'evaluation_history.csv')
        with open(eval_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(self.eval_history.keys())
            rows = zip(*self.eval_history.values())
            writer.writerows(rows)

        # 保存为JSON
        history_json_path = os.path.join(self.exp_dir, 'history.json')
        with open(history_json_path, 'w') as f:
            json.dump({
                'training': self.training_history,
                'evaluation': self.eval_history
            }, f, indent=4)

        print(f"History saved to {self.exp_dir}")

    def generate_summary(self):
        """生成训练摘要"""
        summary_path = os.path.join(self.exp_dir, 'summary.txt')
        with open(summary_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("Training Summary\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Experiment: {self.timestamp}\n")
            f.write(f"Log Directory: {self.exp_dir}\n\n")

            f.write("Configuration:\n")
            f.write("-" * 80 + "\n")
            f.write(json.dumps(self.config, indent=2))
            f.write("\n\n")

            if len(self.eval_history['epoch']) > 0:
                f.write("Final Results:\n")
                f.write("-" * 80 + "\n")
                f.write(
                    f"Best BBox AP: {max(self.eval_history['bbox_AP']):.4f} at epoch {self.eval_history['epoch'][np.argmax(self.eval_history['bbox_AP'])]}\n")
                f.write(
                    f"Best Segm AP: {max(self.eval_history['segm_AP']):.4f} at epoch {self.eval_history['epoch'][np.argmax(self.eval_history['segm_AP'])]}\n")
                f.write(f"Final BBox AP: {self.eval_history['bbox_AP'][-1]:.4f}\n")
                f.write(f"Final Segm AP: {self.eval_history['segm_AP'][-1]:.4f}\n")
                f.write("\n")

            if len(self.training_history['epoch']) > 0:
                f.write("Training Statistics:\n")
                f.write("-" * 80 + "\n")
                f.write(f"Final Loss: {self.training_history['loss'][-1]:.4f}\n")
                f.write(f"Avg Time per Epoch: {np.mean(self.training_history['time_per_epoch']):.2f}s\n")

        print(f"Summary saved to {summary_path}")


class PennFudanDataset(object):
    def __init__(self, root, transforms):
        self.root = root
        self.transforms = transforms
        self.imgs = list(sorted(os.listdir(os.path.join(root, "PNGImages"))))
        self.masks = list(sorted(os.listdir(os.path.join(root, "PedMasks"))))

    def __getitem__(self, idx):
        img_path = os.path.join(self.root, "PNGImages", self.imgs[idx])
        mask_path = os.path.join(self.root, "PedMasks", self.masks[idx])
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        mask = np.array(mask)
        obj_ids = np.unique(mask)
        obj_ids = obj_ids[1:]

        masks = mask == obj_ids[:, None, None]

        num_objs = len(obj_ids)
        boxes = []
        for i in range(num_objs):
            pos = np.where(masks[i])
            xmin = np.min(pos[1])
            xmax = np.max(pos[1])
            ymin = np.min(pos[0])
            ymax = np.max(pos[0])
            boxes.append([xmin, ymin, xmax, ymax])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.ones((num_objs,), dtype=torch.int64)
        masks = torch.as_tensor(masks, dtype=torch.uint8)

        image_id = torch.tensor([idx])
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        iscrowd = torch.zeros((num_objs,), dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["masks"] = masks
        target["image_id"] = image_id
        target["area"] = area
        target["iscrowd"] = iscrowd

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.imgs)


def get_model_from_config(config):
    """根据config创建模型"""
    model_cfg = config['model']
    num_classes = model_cfg['num_classes']

    # 根据architecture选择模型
    if model_cfg['architecture'] == 'maskrcnn_resnet50_fpn_v2':
        model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(
            weights='DEFAULT' if model_cfg['pretrained'] else None
        )
    elif model_cfg['architecture'] == 'maskrcnn_resnet50_fpn':
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            weights='DEFAULT' if model_cfg['pretrained'] else None
        )
    else:
        raise ValueError(f"Unsupported model architecture: {model_cfg['architecture']}")

    # 替换分类头
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # 替换mask预测头
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = model_cfg['roi_head']['mask_predictor_hidden_layer']
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, hidden_layer, num_classes
    )

    return model


def get_transform_from_config(config, train=True):
    """根据config创建数据转换"""
    transforms = []
    transforms.append(T.ToTensor())

    if train:
        transform_cfg = config['transforms']['train']
        for t in transform_cfg:
            if 'RandomHorizontalFlip' in t:
                prob = float(t.split('(')[1].split(')')[0])
                transforms.append(T.RandomHorizontalFlip(prob))
            elif 'RandomPhotometricDistort' in t:
                # 格式: RandomPhotometricDistort(contrast=(0.5,1.5), saturation=(0.5,1.5), brightness=(0.875,1.125), p=0.5)
                import re
                params = {}
                for match in re.finditer(r'(\w+)=([^,)]+)', t):
                    key, val = match.group(1), match.group(2)
                    if key == 'p':
                        params['p'] = float(val)
                    elif val.startswith('('):
                        params[key] = tuple(float(x) for x in val.strip('()').split(','))
                    else:
                        params[key] = float(val)
                transforms.append(T.RandomPhotometricDistort(**params))
            elif 'RandomZoomOut' in t:
                # 格式: RandomZoomOut(side_range=(1.0,4.0), p=0.5)
                import re
                params = {}
                for match in re.finditer(r'(\w+)=([^,)]+)', t):
                    key, val = match.group(1), match.group(2)
                    if key == 'p':
                        params['p'] = float(val)
                    elif val.startswith('('):
                        params[key] = tuple(float(x) for x in val.strip('()').split(','))
                    else:
                        params[key] = float(val)
                transforms.append(T.RandomZoomOut(**params))
            elif 'RandomIoUCrop' in t:
                # 格式: RandomIoUCrop(min_scale=0.3, max_scale=1.0, p=0.5)
                import re
                params = {}
                for match in re.finditer(r'(\w+)=([^,)]+)', t):
                    key, val = match.group(1), match.group(2)
                    if key == 'p':
                        params['p'] = float(val)
                    elif val.startswith('('):
                        params[key] = tuple(float(x) for x in val.strip('()').split(','))
                    else:
                        params[key] = float(val)
                transforms.append(T.RandomIoUCrop(**params))

    return T.Compose(transforms)


def get_optimizer_from_config(model, config):
    """根据config创建优化器"""
    train_cfg = config['training']
    params = [p for p in model.parameters() if p.requires_grad]

    if train_cfg['optimizer'] == 'SGD':
        optimizer = torch.optim.SGD(
            params,
            lr=train_cfg['lr'],
            momentum=train_cfg['momentum'],
            weight_decay=train_cfg['weight_decay']
        )
    elif train_cfg['optimizer'] == 'Adam':
        optimizer = torch.optim.Adam(
            params,
            lr=train_cfg['lr'],
            weight_decay=train_cfg['weight_decay']
        )
    elif train_cfg['optimizer'] == 'AdamW':
        optimizer = torch.optim.AdamW(
            params,
            lr=train_cfg['lr'],
            weight_decay=train_cfg['weight_decay']
        )
    else:
        raise ValueError(f"Unsupported optimizer: {train_cfg['optimizer']}")

    return optimizer


def get_scheduler_from_config(optimizer, config):
    """根据config创建学习率调度器"""
    train_cfg = config['training']

    if train_cfg['lr_scheduler'] == 'StepLR':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=train_cfg['lr_step_size'],
            gamma=train_cfg['lr_gamma']
        )
    elif train_cfg['lr_scheduler'] == 'MultiStepLR':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=train_cfg.get('lr_milestones', [30, 60, 90]),
            gamma=train_cfg['lr_gamma']
        )
    elif train_cfg['lr_scheduler'] == 'CosineAnnealingLR':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=train_cfg['num_epochs']
        )
    else:
        raise ValueError(f"Unsupported scheduler: {train_cfg['lr_scheduler']}")

    return scheduler


def generate_exp_name(config):
    """根据配置自动生成实验名称"""
    parts = []

    # 模型信息
    model_arch = config['model']['architecture'].replace('maskrcnn_', '')
    parts.append(model_arch)

    # 是否预训练
    if not config['model']['pretrained']:
        parts.append('scratch')

    # 优化器
    opt = config['training']['optimizer'].lower()
    parts.append(opt)

    # 学习率
    lr = config['training']['lr']
    if lr >= 0.01:
        parts.append(f'lr{lr:.2f}'.replace('.', ''))
    else:
        parts.append(f'lr{lr:.4f}'.replace('.', '').replace('0000', '0'))

    # Batch size
    bs = config['training']['batch_size']
    parts.append(f'bs{bs}')

    # Epochs
    epochs = config['training']['num_epochs']
    parts.append(f'ep{epochs}')

    # 学习率调度器
    scheduler = config['training']['lr_scheduler'].replace('LR', '').lower()
    if scheduler != 'step':  # step是默认的，不用加
        parts.append(scheduler)

    # 如果有自定义实验名称，加在开头
    if 'experiment_name' in config and config['experiment_name']:
        parts.insert(0, config['experiment_name'])

    return '_'.join(parts)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


# ==================== 默认配置 ====================
DEFAULT_CONFIG = {
    # 基础设置
    'seed': 20,
    'experiment_name': '',

    # 模型配置
    'model': {
        'architecture': 'maskrcnn_resnet50_fpn_v2',
        'backbone': 'resnet50',
        'pretrained': True,
        'pretrained_weights': 'COCO',
        'num_classes': 2,
        'roi_head': {
            'box_predictor_in_features': None,
            'mask_predictor_in_features': None,
            'mask_predictor_hidden_layer': 128
        }
    },

    # 数据配置
    'data': {
        'dataset': 'PennFudanPed',
        'data_path': './PennFudanPed',
        'train_samples': None,
        'test_samples': None,
        'test_split': 50,
        'num_workers': 6
    },

    # 训练超参数
    'training': {
        'num_epochs': 20,
        'batch_size': 2,
        'optimizer': 'SGD',
        'lr': 0.005,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'lr_scheduler': 'CosineAnnealingLR',
        'lr_gamma': 0.1,
    },

    # 数据增强
    'transforms': {
        'train': ['ToTensor'],
        'test': ['ToTensor']
    }
}


def main(cfg=None):
    """训练主函数，cfg=None 时使用 DEFAULT_CONFIG"""
    import copy
    config = copy.deepcopy(cfg) if cfg is not None else copy.deepcopy(DEFAULT_CONFIG)

    # 设置随机种子
    setup_seed(config['seed'])

    # 自动生成实验名称
    exp_name = generate_exp_name(config)

    # 初始化日志记录器
    logger = TrainingLogger(log_dir='./logs', exp_name=exp_name)

    # 设备
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    config['device'] = str(device)
    config['timestamp'] = logger.timestamp
    config['auto_generated_exp_name'] = exp_name

    print(f"Using device: {device}")
    print(f"Experiment name: {exp_name}")
    print(f"Log directory: {logger.exp_dir}")

    # 加载数据集
    dataset = PennFudanDataset(
        config['data']['data_path'],
        get_transform_from_config(config, train=True)
    )
    dataset_test = PennFudanDataset(
        config['data']['data_path'],
        get_transform_from_config(config, train=False)
    )

    indices = torch.randperm(len(dataset)).tolist()
    dataset = torch.utils.data.Subset(dataset, indices[:-config['data']['test_split']])
    dataset_test = torch.utils.data.Subset(dataset_test, indices[-config['data']['test_split']:])

    # 更新config中的数据集大小
    config['data']['train_samples'] = len(dataset)
    config['data']['test_samples'] = len(dataset_test)

    print(f"Training samples: {len(dataset)}, Test samples: {len(dataset_test)}")

    # 数据加载器
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        collate_fn=utils.collate_fn
    )

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=1,
        shuffle=False,
        num_workers=config['data']['num_workers'],
        collate_fn=utils.collate_fn
    )

    # 创建模型
    model = get_model_from_config(config)
    model.to(device)

    # 更新config中的模型详细信息
    config['model']['roi_head']['box_predictor_in_features'] = model.roi_heads.box_predictor.cls_score.in_features
    config['model']['roi_head']['mask_predictor_in_features'] = model.roi_heads.mask_predictor.conv5_mask.in_channels

    # 统计模型参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config['model']['total_params'] = total_params
    config['model']['trainable_params'] = trainable_params
    config['model']['total_params_M'] = f"{total_params / 1e6:.2f}M"
    config['model']['trainable_params_M'] = f"{trainable_params / 1e6:.2f}M"

    # 创建优化器和调度器
    optimizer = get_optimizer_from_config(model, config)
    lr_scheduler = get_scheduler_from_config(optimizer, config)

    # 保存最终配置（包含所有自动计算的信息）
    logger.save_config(config)

    # 训练循环
    print("\nStarting training...")
    print("=" * 80)
    print(f"Experiment: {exp_name}")
    print(f"Model: {config['model']['architecture']}")
    print(f"Optimizer: {config['training']['optimizer']}")
    print(f"LR Scheduler: {config['training']['lr_scheduler']}")
    print(f"Total parameters: {config['model']['total_params_M']}")
    print(f"Trainable parameters: {config['model']['trainable_params_M']}")
    print("=" * 80 + "\n")

    for epoch in range(config['training']['num_epochs']):
        # 训练一个epoch
        import time
        start_time = time.time()

        metric_logger = train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=10)

        epoch_time = time.time() - start_time

        # 提取训练指标
        train_metrics = {
            'lr': optimizer.param_groups[0]['lr'],
            'loss': metric_logger.meters['loss'].global_avg,
            'loss_classifier': metric_logger.meters['loss_classifier'].global_avg,
            'loss_box_reg': metric_logger.meters['loss_box_reg'].global_avg,
            'loss_mask': metric_logger.meters['loss_mask'].global_avg,
            'loss_objectness': metric_logger.meters['loss_objectness'].global_avg,
            'loss_rpn_box_reg': metric_logger.meters['loss_rpn_box_reg'].global_avg,
            'time_per_epoch': epoch_time
        }

        logger.log_training_epoch(epoch, train_metrics)

        # 更新学习率
        lr_scheduler.step()

        # 评估
        coco_evaluator = evaluate(model, data_loader_test, device=device, epoch=epoch)

        # 记录评估结果
        logger.log_evaluation(epoch, coco_evaluator.coco_eval['bbox'], coco_evaluator.coco_eval['segm'])

        # 每个epoch保存检查点
        logger.save_checkpoint(epoch, model, optimizer, lr_scheduler)

        # 实时保存历史
        logger.save_history()

        print(f"\nEpoch {epoch} completed in {epoch_time:.2f}s")
        print(f"BBox AP: {logger.eval_history['bbox_AP'][-1]:.4f}, Segm AP: {logger.eval_history['segm_AP'][-1]:.4f}")
        print("=" * 80 + "\n")

    # 生成训练摘要
    logger.generate_summary()

    print("\nTraining completed!")
    print(f"All logs saved to: {logger.exp_dir}")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    import copy
    import json as _json

    parser = argparse.ArgumentParser(description='Mask R-CNN Training')
    parser.add_argument('--transforms', type=str, default=None,
                        help='JSON list of train transforms')
    parser.add_argument('--exp-name', type=str, default='',
                        help='Experiment name prefix')
    args, _ = parser.parse_known_args()

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.transforms:
        cfg['transforms']['train'] = _json.loads(args.transforms)
    if args.exp_name:
        cfg['experiment_name'] = args.exp_name

    main(cfg)