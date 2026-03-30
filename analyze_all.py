import os
import json
import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
import re

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ExperimentAnalyzer:
    """实验结果自动分析器"""

    def __init__(self, logs_dir='./logs'):
        self.logs_dir = logs_dir
        self.experiments = []
        self.summary_data = []

    def scan_experiments(self):
        """扫描所有实验目录"""
        print("正在扫描实验目录...")
        logs_path = Path(self.logs_dir)

        if not logs_path.exists():
            print(f"错误: 日志目录 {self.logs_dir} 不存在！")
            return

        exp_dirs = [d for d in logs_path.iterdir() if d.is_dir()]
        print(f"找到 {len(exp_dirs)} 个实验目录")

        for exp_dir in exp_dirs:
            exp_info = self._load_experiment(exp_dir)
            if exp_info:
                self.experiments.append(exp_info)

        print(f"成功加载 {len(self.experiments)} 个实验")

    def _load_experiment(self, exp_dir):
        """加载单个实验的所有数据"""
        exp_name = exp_dir.name

        # 必需文件路径
        config_path = exp_dir / 'config.json'
        train_history_path = exp_dir / 'training_history.csv'
        eval_history_path = exp_dir / 'evaluation_history.csv'

        # 检查必需文件是否存在
        if not all([config_path.exists(), train_history_path.exists(), eval_history_path.exists()]):
            print(f"警告: {exp_name} 缺少必要文件，跳过")
            return None

        try:
            # 加载配置
            with open(config_path, 'r') as f:
                config = json.load(f)

            # 加载训练历史
            train_history = pd.read_csv(train_history_path)

            # 加载评估历史
            eval_history = pd.read_csv(eval_history_path)

            return {
                'name': exp_name,
                'path': exp_dir,
                'config': config,
                'train_history': train_history,
                'eval_history': eval_history
            }
        except Exception as e:
            print(f"错误: 加载 {exp_name} 时出错: {e}")
            return None

    def parse_experiment_name(self, exp_name):
        """解析实验名称，提取关键参数"""
        info = {
            'architecture': None,
            'pretrained': True,
            'optimizer': None,
            'lr': None,
            'batch_size': None,
            'epochs': None,
            'scheduler': None
        }

        # 提取架构
        if 'resnet50_fpn_v2' in exp_name:
            info['architecture'] = 'resnet50_fpn_v2'
        elif 'resnet50_fpn' in exp_name:
            info['architecture'] = 'resnet50_fpn'

        # 是否从头训练
        if 'scratch' in exp_name:
            info['pretrained'] = False

        # 提取优化器
        if 'sgd' in exp_name.lower():
            info['optimizer'] = 'SGD'
        elif 'adamw' in exp_name.lower():
            info['optimizer'] = 'AdamW'
        elif 'adam' in exp_name.lower():
            info['optimizer'] = 'Adam'

        # 提取学习率
        lr_match = re.search(r'lr([0-9]+)', exp_name)
        if lr_match:
            lr_str = lr_match.group(1)
            if len(lr_str) == 4:  # 如 lr0050 -> 0.0050
                info['lr'] = float(f"0.{lr_str}")
            elif len(lr_str) == 3:  # 如 lr005 -> 0.005
                info['lr'] = float(f"0.0{lr_str}")

        # 提取batch size
        bs_match = re.search(r'bs(\d+)', exp_name)
        if bs_match:
            info['batch_size'] = int(bs_match.group(1))

        # 提取epochs
        ep_match = re.search(r'ep(\d+)', exp_name)
        if ep_match:
            info['epochs'] = int(ep_match.group(1))

        # 提取调度器
        if 'cosine' in exp_name.lower():
            info['scheduler'] = 'CosineAnnealingLR'
        elif 'multistep' in exp_name.lower():
            info['scheduler'] = 'MultiStepLR'
        else:
            info['scheduler'] = 'StepLR'

        return info

    def generate_summary(self):
        """生成汇总表格"""
        print("\n生成实验汇总...")

        for exp in self.experiments:
            config = exp['config']
            eval_hist = exp['eval_history']
            train_hist = exp['train_history']

            # 解析实验名称
            parsed_info = self.parse_experiment_name(exp['name'])

            summary = {
                '实验名称': exp['name'],
                '模型架构': config['model']['architecture'],
                '预训练': '是' if config['model']['pretrained'] else '否',
                '优化器': config['training']['optimizer'],
                '学习率': config['training']['lr'],
                '批大小': config['training']['batch_size'],
                '训练轮数': config['training']['num_epochs'],
                '学习率调度器': config['training']['lr_scheduler'],

                # 最佳指标
                '最佳BBox_AP': eval_hist['bbox_AP'].max(),
                '最佳BBox_AP_Epoch': eval_hist['bbox_AP'].idxmax(),
                '最佳Segm_AP': eval_hist['segm_AP'].max(),
                '最佳Segm_AP_Epoch': eval_hist['segm_AP'].idxmax(),

                # 最终指标
                '最终BBox_AP': eval_hist['bbox_AP'].iloc[-1],
                '最终Segm_AP': eval_hist['segm_AP'].iloc[-1],
                '最终BBox_AP50': eval_hist['bbox_AP50'].iloc[-1],
                '最终Segm_AP50': eval_hist['segm_AP50'].iloc[-1],

                # 训练指标
                '最小Loss': train_hist['loss'].min(),
                '最终Loss': train_hist['loss'].iloc[-1],
                '平均训练时间(s)': train_hist['time_per_epoch'].mean(),
                '总训练时间(min)': train_hist['time_per_epoch'].sum() / 60,

                # 参数量
                '总参数量': config['model'].get('total_params_M', 'N/A'),
                '可训练参数量': config['model'].get('trainable_params_M', 'N/A'),
            }

            self.summary_data.append(summary)

        # 创建DataFrame
        self.summary_df = pd.DataFrame(self.summary_data)

        # 排序：按最佳BBox_AP降序
        self.summary_df = self.summary_df.sort_values('最佳BBox_AP', ascending=False)

        # 保存到CSV
        output_path = os.path.join(self.logs_dir, 'experiments_summary.csv')
        self.summary_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"汇总表格已保存到: {output_path}")

        # 打印摘要
        print("\n" + "=" * 100)
        print("实验汇总 TOP 5 (按最佳BBox_AP排序)")
        print("=" * 100)
        print(self.summary_df[
                  ['实验名称', '优化器', '学习率', '最佳BBox_AP', '最佳Segm_AP', '最终BBox_AP', '最终Segm_AP']].head(
            10).to_string(index=False))
        print("=" * 100 + "\n")

    def plot_comparison_by_category(self, category='optimizer'):
        """按类别绘制对比曲线"""
        print(f"\n绘制 {category} 对比曲线...")

        # 分组实验
        groups = defaultdict(list)
        for exp in self.experiments:
            if category == 'optimizer':
                key = exp['config']['training']['optimizer']
            elif category == 'lr':
                key = f"LR={exp['config']['training']['lr']}"
            elif category == 'pretrained':
                key = '预训练' if exp['config']['model']['pretrained'] else '从头训练'
            elif category == 'scheduler':
                key = exp['config']['training']['lr_scheduler']
            elif category == 'epochs':
                key = f"Epochs={exp['config']['training']['num_epochs']}"
            else:
                key = 'default'

            groups[key].append(exp)

        # 创建图表目录
        plots_dir = Path(self.logs_dir) / 'analysis_plots'
        plots_dir.mkdir(exist_ok=True)

        # 绘制训练loss对比
        self._plot_metric_comparison(groups, 'loss', 'Training Loss', category, plots_dir)

        # 绘制BBox AP对比
        self._plot_metric_comparison(groups, 'bbox_AP', 'BBox AP', category, plots_dir, is_eval=True)

        # 绘制Segm AP对比
        self._plot_metric_comparison(groups, 'segm_AP', 'Segmentation AP', category, plots_dir, is_eval=True)

        print(f"对比曲线已保存到: {plots_dir}")

    def _plot_metric_comparison(self, groups, metric, title, category, plots_dir, is_eval=False):
        """绘制指标对比图"""
        fig, ax = plt.subplots(figsize=(12, 6))

        for group_name, exps in groups.items():
            for exp in exps:
                if is_eval:
                    data = exp['eval_history']
                    x = data['epoch']
                    y = data[metric]
                else:
                    data = exp['train_history']
                    x = data['epoch']
                    y = data[metric]

                label = f"{group_name} - {exp['name'][:50]}"
                ax.plot(x, y, marker='o', label=label, linewidth=2, markersize=4)

        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel(title, fontsize=12)
        ax.set_title(f'{title} Comparison by {category}', fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = plots_dir / f'{metric}_by_{category}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_all_experiments_overview(self):
        """绘制所有实验的总览图"""
        print("\n绘制实验总览...")

        plots_dir = Path(self.logs_dir) / 'analysis_plots'
        plots_dir.mkdir(exist_ok=True)

        # 创建2x2子图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. 训练Loss
        ax1 = axes[0, 0]
        for exp in self.experiments:
            data = exp['train_history']
            ax1.plot(data['epoch'], data['loss'], label=exp['name'][:30], linewidth=1.5, alpha=0.7)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss - All Experiments', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=6)

        # 2. BBox AP
        ax2 = axes[0, 1]
        for exp in self.experiments:
            data = exp['eval_history']
            ax2.plot(data['epoch'], data['bbox_AP'], label=exp['name'][:30], linewidth=1.5, alpha=0.7)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('BBox AP')
        ax2.set_title('BBox AP - All Experiments', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=6)

        # 3. Segm AP
        ax3 = axes[1, 0]
        for exp in self.experiments:
            data = exp['eval_history']
            ax3.plot(data['epoch'], data['segm_AP'], label=exp['name'][:30], linewidth=1.5, alpha=0.7)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Segm AP')
        ax3.set_title('Segmentation AP - All Experiments', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=6)

        # 4. 最佳BBox AP对比（柱状图）
        ax4 = axes[1, 1]
        exp_names = [exp['name'][:20] for exp in self.experiments]
        best_aps = [exp['eval_history']['bbox_AP'].max() for exp in self.experiments]

        # 排序
        sorted_indices = np.argsort(best_aps)[::-1]
        exp_names = [exp_names[i] for i in sorted_indices]
        best_aps = [best_aps[i] for i in sorted_indices]

        bars = ax4.barh(exp_names, best_aps, color='steelblue')
        ax4.set_xlabel('Best BBox AP')
        ax4.set_title('Best BBox AP Comparison', fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='x')

        # 在柱子上显示数值
        for i, (bar, val) in enumerate(zip(bars, best_aps)):
            ax4.text(val, i, f' {val:.4f}', va='center', fontsize=8)

        plt.tight_layout()
        save_path = plots_dir / 'all_experiments_overview.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"总览图已保存到: {save_path}")

    def plot_detailed_metrics(self):
        """绘制详细的性能指标对比"""
        print("\n绘制详细性能指标...")

        plots_dir = Path(self.logs_dir) / 'analysis_plots'
        plots_dir.mkdir(exist_ok=True)

        # AP50 vs AP75 散点图
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # BBox: AP50 vs AP75
        ax1 = axes[0]
        for exp in self.experiments:
            data = exp['eval_history']
            final_ap50 = data['bbox_AP50'].iloc[-1]
            final_ap75 = data['bbox_AP75'].iloc[-1]
            ax1.scatter(final_ap50, final_ap75, s=100, alpha=0.6, label=exp['name'][:25])
        ax1.set_xlabel('BBox AP50')
        ax1.set_ylabel('BBox AP75')
        ax1.set_title('BBox: AP50 vs AP75 (Final)', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)

        # Segm: AP50 vs AP75
        ax2 = axes[1]
        for exp in self.experiments:
            data = exp['eval_history']
            final_ap50 = data['segm_AP50'].iloc[-1]
            final_ap75 = data['segm_AP75'].iloc[-1]
            ax2.scatter(final_ap50, final_ap75, s=100, alpha=0.6, label=exp['name'][:25])
        ax2.set_xlabel('Segm AP50')
        ax2.set_ylabel('Segm AP75')
        ax2.set_title('Segmentation: AP50 vs AP75 (Final)', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)

        plt.tight_layout()
        save_path = plots_dir / 'ap_comparison_scatter.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def analyze(self):
        """执行完整分析流程"""
        print("\n" + "=" * 100)
        print("开始分析实验结果...")
        print("=" * 100)

        # 1. 扫描实验
        self.scan_experiments()

        if len(self.experiments) == 0:
            print("没有找到有效的实验数据！")
            return

        # 2. 生成汇总表格
        self.generate_summary()

        # 3. 绘制总览图
        self.plot_all_experiments_overview()

        # 4. 按类别绘制对比图
        self.plot_comparison_by_category('optimizer')
        self.plot_comparison_by_category('lr')
        self.plot_comparison_by_category('pretrained')
        self.plot_comparison_by_category('scheduler')

        # 5. 绘制详细指标
        self.plot_detailed_metrics()

        print("\n" + "=" * 100)
        print("分析完成！")
        print(f"所有结果保存在: {self.logs_dir}")
        print(f"  - 汇总表格: {self.logs_dir}/experiments_summary.csv")
        print(f"  - 可视化图表: {self.logs_dir}/analysis_plots/")
        print("=" * 100 + "\n")


def main():
    # 创建分析器
    analyzer = ExperimentAnalyzer(logs_dir='./logs')

    # 执行完整分析
    analyzer.analyze()

    # 可以单独调用特定分析
    # analyzer.scan_experiments()
    # analyzer.generate_summary()
    # analyzer.plot_comparison_by_category('optimizer')


if __name__ == "__main__":
    main()