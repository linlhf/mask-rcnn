"""
消融实验调度器
批量运行 5 个数据增强对比实验，然后汇总报告
"""

import os
import sys
import json
import time
import subprocess
import re
import numpy as np
from datetime import datetime

os.chdir(r"D:\Dev\mask-rcnn")
sys.path.insert(0, r"D:\Dev\mask-rcnn")

PYTHON = sys.executable
SCRIPT = os.path.join(r"D:\Dev\mask-rcnn", "tv-training-code.py")

# 5 组消融实验配置
EXPERIMENTS = [
    {
        'id': 'ab1_baseline',
        'label': '基线 (无增强)',
        'transforms': '["ToTensor"]',
        'exp_name': 'ab1_baseline',
    },
    {
        'id': 'ab2_flip',
        'label': '基线 + HorizontalFlip',
        'transforms': '["ToTensor","RandomHorizontalFlip(0.5)"]',
        'exp_name': 'ab2_flip',
    },
    {
        'id': 'ab3_photo',
        'label': '基线 + PhotometricDistort',
        'transforms': '["ToTensor","RandomPhotometricDistort(contrast=(0.5,1.5),saturation=(0.5,1.5),brightness=(0.875,1.125),p=0.5)"]',
        'exp_name': 'ab3_photo',
    },
    {
        'id': 'ab4_zoomout',
        'label': '基线 + RandomZoomOut',
        'transforms': '["ToTensor","RandomZoomOut(side_range=(1.0,3.0),p=0.5)"]',
        'exp_name': 'ab4_zoomout',
    },
    {
        'id': 'ab5_full',
        'label': '基线 + Flip + PhotometricDistort + ZoomOut',
        'transforms': '["ToTensor","RandomHorizontalFlip(0.5)","RandomPhotometricDistort(contrast=(0.5,1.5),saturation=(0.5,1.5),brightness=(0.875,1.125),p=0.5)","RandomZoomOut(side_range=(1.0,3.0),p=0.5)"]',
        'exp_name': 'ab5_full',
    },
]


def run_experiment(exp_cfg):
    """运行单个实验"""
    exp_id = exp_cfg['id']
    label = exp_cfg['label']
    print(f"\n{'='*60}")
    print(f"[{exp_id}] {label}")
    print(f"{'='*60}")

    cmd = [
        PYTHON, SCRIPT,
        '--transforms', exp_cfg['transforms'],
        '--exp-name', exp_cfg['exp_name'],
    ]

    t0 = time.time()
    result = subprocess.run(cmd, cwd=r"D:\Dev\mask-rcnn")
    elapsed = time.time() - t0

    # 找日志目录
    log_dir = None
    logs_root = os.path.join(r"D:\Dev\mask-rcnn", "logs")
    for d in os.listdir(logs_root):
        if d.startswith(exp_cfg['exp_name'] + '_'):
            log_dir = os.path.join(logs_root, d)
            break

    data = {
        'id': exp_id,
        'label': label,
        'transforms': exp_cfg['transforms'],
        'log_dir': log_dir,
        'success': result.returncode == 0,
        'elapsed_min': elapsed / 60,
        'best_bbox_ap': None,
        'best_segm_ap': None,
        'best_bbox_epoch': None,
        'best_segm_epoch': None,
        'final_bbox_ap': None,
        'final_segm_ap': None,
        'final_loss': None,
        'all_bbox_ap': [],
        'all_segm_ap': [],
        'all_epochs': [],
    }

    if log_dir and os.path.exists(log_dir):
        hist_path = os.path.join(log_dir, 'history.json')
        if os.path.exists(hist_path):
            with open(hist_path) as f:
                hist = json.load(f)
            ev = hist.get('evaluation', {})
            if ev.get('bbox_AP'):
                aps = ev['bbox_AP']
                sps = ev['segm_AP']
                eps = ev['epoch']
                data['all_epochs'] = eps
                data['all_bbox_ap'] = aps
                data['all_segm_ap'] = sps
                data['best_bbox_ap'] = max(aps)
                data['best_segm_ap'] = max(sps)
                data['best_bbox_epoch'] = eps[np.argmax(aps)]
                data['best_segm_epoch'] = eps[np.argmax(sps)]
                data['final_bbox_ap'] = aps[-1]
                data['final_segm_ap'] = sps[-1]

            tr = hist.get('training', {})
            if tr.get('loss'):
                data['final_loss'] = tr['loss'][-1]
                data['all_loss'] = tr['loss']
        else:
            print(f"  ! WARNING: history.json not found in {log_dir}")
    else:
        print(f"  ! WARNING: log dir not found: {log_dir}")

    return data


def print_result(data):
    """打印单个实验结果"""
    if data['success']:
        ap_str = f"BBox AP: {data['best_bbox_ap']:.4f} (ep{data['best_bbox_epoch']})" if data['best_bbox_ap'] else "N/A"
        sp_str = f"Segm AP: {data['best_segm_ap']:.4f} (ep{data['best_segm_epoch']})" if data['best_segm_ap'] else "N/A"
        print(f"  -> {ap_str} | {sp_str} | {data['elapsed_min']:.1f}min")
    else:
        print(f"  -> FAILED")


def generate_report(all_results):
    """生成对比报告和可视化"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join(r"D:\Dev\mask-rcnn", "logs", f"ablation_report_{timestamp}.txt")

    lines = []
    lines.append("=" * 80)
    lines.append("Mask R-CNN 数据增强消融实验报告")
    lines.append(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"{'实验':<8} {'增强策略':<38} {'Best BBox':<12} {'Best Segm':<12} {'Final Loss':<12} {'状态'}")
    lines.append("-" * 90)

    baseline_ap = None
    for r in all_results:
        if r['best_bbox_ap'] is not None:
            status = "OK" if r['success'] else "FAIL"
            lines.append(
                f"{r['id']:<8} {r['label']:<38} "
                f"{r['best_bbox_ap']:<12.4f} {r['best_segm_ap']:<12.4f} "
                f"{r.get('final_loss', 0):<12.4f} {status}"
            )
            if r['id'] == 'ab1_baseline':
                baseline_ap = r['best_bbox_ap']

    lines.append("")
    lines.append("=" * 80)
    lines.append("排名 (按 Best BBox AP):")
    lines.append("-" * 80)

    ranked = sorted([r for r in all_results if r['best_bbox_ap'] is not None],
                    key=lambda x: x['best_bbox_ap'], reverse=True)

    if not ranked:
        print("WARNING: No experiments produced valid results!")
        return report_path

    for i, r in enumerate(ranked, 1):
        delta = r['best_bbox_ap'] - baseline_ap if baseline_ap else 0
        delta_str = f"  (+{delta:.4f})" if delta >= 0 else f"  ({delta:.4f})"
        lines.append(f"  {i}. {r['label']}: BBox={r['best_bbox_ap']:.4f} Segm={r['best_segm_ap']:.4f}{delta_str}")

    lines.append("")
    lines.append("=" * 80)
    lines.append("关键发现:")

    best = ranked[0]
    worst = ranked[-1]
    improvement = best['best_bbox_ap'] - baseline_ap if baseline_ap else 0

    lines.append(f"  - 最佳: {best['label']} (BBox AP={best['best_bbox_ap']:.4f})")
    lines.append(f"  - 最差: {worst['label']} (BBox AP={worst['best_bbox_ap']:.4f})")
    lines.append(f"  - 相对基线提升: {improvement:+.4f} ({improvement/baseline_ap*100:+.2f}%)" if baseline_ap else "")

    lines.append("")
    lines.append("推荐配置:")
    if ranked[0]['id'] != 'ab1_baseline':
        lines.append(f"  采用 {ranked[0]['label']} 作为最终数据增强策略")
    else:
        lines.append(f"  基线无增强配置已是最优，数据增强未带来收益")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print('\n'.join(lines))
    print(f"\n报告已保存: {report_path}")

    try:
        generate_plots(all_results, timestamp)
    except Exception as e:
        print(f"图表生成失败: {e}")

    return report_path


def generate_plots(all_results, timestamp):
    """生成对比曲线图"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib 未安装，跳过图表生成")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6', '#f39c12']
    labels_short = {
        'ab1_baseline': 'Baseline',
        'ab2_flip': 'Flip',
        'ab3_photo': 'PhotoDistort',
        'ab4_zoomout': 'ZoomOut',
        'ab5_full': 'Full',
    }

    ax = axes[0]
    for i, r in enumerate(all_results):
        if r['all_epochs']:
            label = labels_short.get(r['id'], r['id'])
            ax.plot(r['all_epochs'], r['all_bbox_ap'], marker='o',
                    label=f"{label} ({max(r['all_bbox_ap']):.4f})",
                    color=colors[i % len(colors)], linewidth=2, markersize=4)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('BBox AP', fontsize=11)
    ax.set_title('BBox AP vs Epoch', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for i, r in enumerate(all_results):
        if r['all_epochs']:
            label = labels_short.get(r['id'], r['id'])
            ax.plot(r['all_epochs'], r['all_segm_ap'], marker='s',
                    label=f"{label} ({max(r['all_segm_ap']):.4f})",
                    color=colors[i % len(colors)], linewidth=2, markersize=4)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Segm AP', fontsize=11)
    ax.set_title('Segm AP vs Epoch', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ids = [labels_short.get(r['id'], r['id']) for r in all_results]
    bbox_aps = [r['best_bbox_ap'] if r['best_bbox_ap'] is not None else 0 for r in all_results]
    segm_aps = [r['best_segm_ap'] if r['best_segm_ap'] is not None else 0 for r in all_results]
    x = np.arange(len(ids))
    width = 0.35
    bars1 = ax.bar(x - width/2, bbox_aps, width, label='BBox AP', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, segm_aps, width, label='Segm AP', color='#e74c3c', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ids, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('AP', fontsize=11)
    ax.set_title('Best AP Comparison', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plot_path = os.path.join(r"D:\Dev\mask-rcnn", "logs", f"ablation_curves_{timestamp}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存: {plot_path}")
    plt.close()


def main():
    print("=" * 60)
    print("Mask R-CNN 数据增强消融实验")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"实验数量: {len(EXPERIMENTS)}")
    print(f"每个实验: 10 epochs (~8 分钟)")
    print(f"总预计时间: ~{len(EXPERIMENTS) * 8} 分钟")
    print("=" * 60)

    all_results = []

    for i, exp_cfg in enumerate(EXPERIMENTS, 1):
        print(f"\n>>> [{i}/{len(EXPERIMENTS)}] {exp_cfg['label']}")
        data = run_experiment(exp_cfg)
        print_result(data)
        all_results.append(data)

        if i < len(EXPERIMENTS):
            print(f"\n  等待 3 秒后开始下一个实验...")
            time.sleep(3)

    print("\n" + "=" * 60)
    print("所有实验完成！生成报告...")
    print("=" * 60)

    generate_report(all_results)


if __name__ == "__main__":
    main()
