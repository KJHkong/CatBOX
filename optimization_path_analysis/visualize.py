import pickle
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

# ==========================================
# 逻辑函数区：针对不同任务定义处理逻辑
# ==========================================

def get_ackley_metrics(fx_hist):
    """Ackley 任务：目标是最小化，寻找 0"""
    y_real = -fx_hist.flatten() # 框架保存的是 -f(x)
    return np.minimum.accumulate(y_real)

def get_yield_metrics(fx_hist):
    """化学/药学任务：目标是最大化产量/活性"""
    y_real = -fx_hist.flatten() # 假设负号已加
    return np.maximum.accumulate(y_real)

def get_attack_metrics(fx_hist):
    """对抗攻击任务：通常寻找误报率最高或距离最小（后续扩充）"""
    return np.maximum.accumulate(fx_hist.flatten())

# ==========================================
# 绘图核心区：统一样式管理
# ==========================================

def draw_plot(all_data, task_name, metric_func):
    labels = ['SMKBO', 'CAS', 'CoCaBO', 'MVRSM', 'TPE', 'GPyOpt', 'RS']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#7f7f7f']
    
    plt.figure(figsize=(10, 6), dpi=150)
    
    for i, label in enumerate(labels):
        if i >= len(all_data): break
        _, fx_hist = all_data[i]
        
        if fx_hist is not None and not np.isnan(fx_hist).all():
            running_best = metric_func(fx_hist)
            plt.plot(running_best, label=label, color=colors[i], linewidth=2.5)

    plt.title(f'Performance Comparison: {task_name}', fontsize=14)
    plt.xlabel('Number of Iterations', fontsize=12)
    plt.grid(False, linestyle='--', alpha=0.6)
    plt.legend(loc='best')
    
    output_name = f"{task_name}_comparison.png"
    plt.savefig(output_name)
    print(f"Success: Image saved as {output_name}")

# ==========================================
# 主程序入口
# ==========================================

def main():
    parser = argparse.ArgumentParser(description='CatBOX 多任务可视化集成系统')
    parser.add_argument('--task', type=str, required=True, 
                        choices=['Ackley', 'OCM2', 'DAR', 'NO', 'Attack'],
                        help='选择要画图的任务类型')
    parser.add_argument('--path', type=str, required=True, help='pkl 文件的路径')
    args = parser.parse_args()

    # 任务分发字典
    task_dispatch = {
        'Ackley': get_ackley_metrics,
        'OCM2': get_yield_metrics,
        'DAR': get_yield_metrics,
        'NO': get_yield_metrics,
        'Attack': get_attack_metrics
    }

    if not os.path.exists(args.path):
        print(f"Error: File {args.path} not found.")
        return

    with open(args.path, 'rb') as f:
        data = pickle.load(f)

    # 执行对应任务的绘图逻辑
    draw_plot(data, args.task, task_dispatch[args.task])

if __name__ == "__main__":
    main()