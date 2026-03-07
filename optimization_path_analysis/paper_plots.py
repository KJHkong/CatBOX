import argparse
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

ALG_LABELS = ['SMKBO', 'CAS', 'CoCaBO', 'MVRSM', 'TPE', 'GPyOpt', 'RS']
ALG_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#7f7f7f']
ALG_ORDER = list(range(len(ALG_LABELS)))  # 0..6 对应存储顺序

def running_best_min(fx_hist):
    """fx_hist: shape (T,) 或 (T,1)，表示 f(x)（未取负号时为要最小化的值）"""
    y = fx_hist.reshape(-1)
    return np.minimum.accumulate(y)

def load_one_pkl(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    # data: list of length 7, 每个元素是 (x_history, fx_history)
    return data

def aggregate_trials(pkl_paths, alg_idx):
    """
    对同一 benchmark、同一算法的多个 trial 做平均：
    返回：mean_curve, std_curve, steps
    """
    curves = []
    for p in pkl_paths:
        data = load_one_pkl(p)
        if alg_idx >= len(data):
            continue
        _, fx_hist = data[alg_idx]
        if fx_hist is None or np.isnan(fx_hist).all():
            continue
        # 注意：run_optimization_path 里存的是 -f(x)，为了画“最小化 f(x)”的 best-so-far，这里先取负号
        f_real = -fx_hist.flatten()
        curves.append(running_best_min(f_real))

    if not curves:
        return None, None, None

    # 对齐长度（取所有 trial 的最短长度）
    min_len = min(len(c) for c in curves)
    curves = np.array([c[:min_len] for c in curves])  # shape: (n_trials, T)
    mean_curve = curves.mean(axis=0)
    std_curve = curves.std(axis=0)
    steps = np.arange(1, min_len + 1)
    return mean_curve, std_curve, steps

def plot_one_task(task_name, pkl_paths, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(6,4), dpi=150)

    for alg_idx in ALG_ORDER:
        mean_curve, std_curve, steps = aggregate_trials(pkl_paths, alg_idx)
        if steps is None:
            continue
        label = ALG_LABELS[alg_idx]
        color = ALG_COLORS[alg_idx]
        ax.plot(steps, mean_curve, color=color, label=label, linewidth=2)
        if len(pkl_paths) > 1:
            ax.fill_between(steps,
                            mean_curve - std_curve,
                            mean_curve + std_curve,
                            color=color, alpha=0.2)

    ax.set_title(task_name)
    ax.set_xlabel('Evaluations')
    ax.set_ylabel('Best so far f(x) (min)')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

def main():
    parser = argparse.ArgumentParser(description='Paper-style benchmark plots for CatBOX')
    parser.add_argument('--task', type=str, required=True,
                        choices=['Ackley', 'Rosenbrock', 'Schwefel', 'Griewank'],
                        help='benchmark name')
    parser.add_argument('--pkls', type=str, nargs='+', required=True,
                        help='one or more pkl paths for this task (e.g., multiple trials)')
    parser.add_argument('--output', type=str, default=None,
                        help='output png path (default: {task}_paper_plot.png)')
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(6,4), dpi=150)
    plot_one_task(args.task, args.pkls, ax=ax)
    fig.tight_layout()

    out = args.output or f'{args.task}_paper_plot.png'
    fig.savefig(out, dpi=300)
    print(f'Saved figure to {out}')

if __name__ == '__main__':
    main()