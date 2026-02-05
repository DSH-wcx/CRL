"""
CRL可视化演示
=============

生成涟漪场的可视化图像，展示算法的工作原理
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 导入CRL
from cognitive_ripple_learning import (
    CognitiveRippleLearning, 
    CRLActiveLearner,
    create_ripple_visualization_data
)

# 设置中文字体（如果可用）和样式
plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.grid'] = False


def visualize_ripple_field(model, X_train, y_train, title="Cognitive Ripple Field"):
    """可视化涟漪场"""
    
    # 确定可视化范围
    margin = 0.5
    x_min, x_max = X_train[:, 0].min() - margin, X_train[:, 0].max() + margin
    y_min, y_max = X_train[:, 1].min() - margin, X_train[:, 1].max() + margin
    
    # 获取可视化数据
    viz_data = create_ripple_visualization_data(
        model, 
        x_range=(x_min, x_max), 
        y_range=(y_min, y_max),
        resolution=150
    )
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 颜色设置
    colors_class = ['#3498db', '#e74c3c']  # 蓝色和红色
    cmap_wave = LinearSegmentedColormap.from_list(
        'wave', ['#3498db', 'white', '#e74c3c']
    )
    cmap_cai = plt.cm.YlOrRd
    
    # === 图1: 类别波场差异 ===
    ax1 = axes[0, 0]
    wave_diff = viz_data['wave_fields'][:, :, 0] - viz_data['wave_fields'][:, :, 1]
    im1 = ax1.contourf(viz_data['xx'], viz_data['yy'], wave_diff, 
                        levels=50, cmap=cmap_wave, alpha=0.8)
    ax1.contour(viz_data['xx'], viz_data['yy'], wave_diff, 
                levels=[0], colors='black', linewidths=2, linestyles='--')
    
    # 绘制训练点
    for c in [0, 1]:
        mask = y_train == c
        ax1.scatter(X_train[mask, 0], X_train[mask, 1], 
                   c=colors_class[c], edgecolors='white', 
                   s=80, linewidths=1.5, zorder=5,
                   label=f'Class {c}')
    
    ax1.set_title('Wave Field Difference (Class 0 - Class 1)', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right')
    plt.colorbar(im1, ax=ax1, label='Wave Intensity')
    
    # === 图2: 决策边界和预测概率 ===
    ax2 = axes[0, 1]
    proba_class1 = viz_data['proba'][:, :, 1]
    im2 = ax2.contourf(viz_data['xx'], viz_data['yy'], proba_class1, 
                        levels=np.linspace(0, 1, 21), cmap=cmap_wave, alpha=0.8)
    ax2.contour(viz_data['xx'], viz_data['yy'], proba_class1, 
                levels=[0.5], colors='black', linewidths=2)
    
    for c in [0, 1]:
        mask = y_train == c
        ax2.scatter(X_train[mask, 0], X_train[mask, 1], 
                   c=colors_class[c], edgecolors='white', 
                   s=80, linewidths=1.5, zorder=5)
    
    ax2.set_title('Prediction Probability (P(Class 1))', fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=ax2, label='Probability')
    
    # === 图3: 认知模糊指数 (CAI) ===
    ax3 = axes[1, 0]
    im3 = ax3.contourf(viz_data['xx'], viz_data['yy'], viz_data['cai'], 
                        levels=np.linspace(0, 1, 21), cmap=cmap_cai, alpha=0.8)
    
    for c in [0, 1]:
        mask = y_train == c
        ax3.scatter(X_train[mask, 0], X_train[mask, 1], 
                   c=colors_class[c], edgecolors='white', 
                   s=80, linewidths=1.5, zorder=5)
    
    ax3.set_title('Cognitive Ambiguity Index (CAI)', fontsize=12, fontweight='bold')
    plt.colorbar(im3, ax=ax3, label='CAI (Higher = More Uncertain)')
    
    # === 图4: 涟漪覆盖度 ===
    ax4 = axes[1, 1]
    coverage_log = np.log1p(viz_data['coverage'])
    im4 = ax4.contourf(viz_data['xx'], viz_data['yy'], coverage_log, 
                        levels=30, cmap='viridis', alpha=0.8)
    
    for c in [0, 1]:
        mask = y_train == c
        ax4.scatter(X_train[mask, 0], X_train[mask, 1], 
                   c=colors_class[c], edgecolors='white', 
                   s=80, linewidths=1.5, zorder=5)
    
    ax4.set_title('Ripple Coverage (log scale)', fontsize=12, fontweight='bold')
    plt.colorbar(im4, ax=ax4, label='log(1 + Coverage)')
    
    for ax in axes.flat:
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    return fig


def visualize_single_ripple(model, sample_idx, X_train, y_train):
    """可视化单个样本产生的涟漪"""
    
    margin = 0.5
    x_min, x_max = X_train[:, 0].min() - margin, X_train[:, 0].max() + margin
    y_min, y_max = X_train[:, 1].min() - margin, X_train[:, 1].max() + margin
    
    # 创建网格
    resolution = 150
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    # 计算该样本的涟漪
    ripple = model._compute_ripple(grid_points, sample_idx)
    ripple = ripple.reshape(resolution, resolution)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 涟漪热力图
    cmap = LinearSegmentedColormap.from_list('ripple', ['#2c3e50', '#3498db', 'white', '#e74c3c', '#c0392b'])
    vmax = np.abs(ripple).max()
    im = ax.contourf(xx, yy, ripple, levels=50, cmap=cmap, 
                     vmin=-vmax, vmax=vmax, alpha=0.9)
    
    # 等高线
    ax.contour(xx, yy, ripple, levels=15, colors='white', 
               linewidths=0.3, alpha=0.5)
    
    # 绘制所有训练点
    colors = ['#3498db', '#e74c3c']
    for c in [0, 1]:
        mask = y_train == c
        ax.scatter(X_train[mask, 0], X_train[mask, 1], 
                  c=colors[c], edgecolors='white', 
                  s=60, linewidths=1, alpha=0.7)
    
    # 高亮当前样本
    ax.scatter(X_train[sample_idx, 0], X_train[sample_idx, 1], 
              c='yellow', edgecolors='black', s=200, 
              linewidths=2, marker='*', zorder=10)
    
    ax.set_xlabel('Feature 1', fontsize=11)
    ax.set_ylabel('Feature 2', fontsize=11)
    
    label = y_train[sample_idx]
    wavelength = model.lambdas_[sample_idx]
    amplitude = model.amplitudes_[sample_idx]
    ax.set_title(f'Single Ripple from Sample #{sample_idx}\n'
                 f'(Class={label}, λ={wavelength:.2f}, A={amplitude:.2f})',
                 fontsize=12, fontweight='bold')
    
    plt.colorbar(im, ax=ax, label='Ripple Intensity')
    plt.tight_layout()
    
    return fig


def compare_with_without_oscillation():
    """对比有无振荡效应的区别"""
    
    # 生成数据
    X, y = make_moons(n_samples=150, noise=0.15, random_state=42)
    
    # 两个模型
    model_with = CognitiveRippleLearning(lambda_base=0.4, omega=4.0, use_oscillation=True)
    model_without = CognitiveRippleLearning(lambda_base=0.4, use_oscillation=False)
    
    model_with.fit(X, y)
    model_without.fit(X, y)
    
    # 可视化范围
    margin = 0.5
    x_min, x_max = X[:, 0].min() - margin, X[:, 0].max() + margin
    y_min, y_max = X[:, 1].min() - margin, X[:, 1].max() + margin
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax, model, title in zip(
        axes, 
        [model_with, model_without],
        ['WITH Oscillation (Interference)', 'WITHOUT Oscillation (RBF-like)']
    ):
        viz_data = create_ripple_visualization_data(
            model, 
            x_range=(x_min, x_max), 
            y_range=(y_min, y_max),
            resolution=150
        )
        
        wave_diff = viz_data['wave_fields'][:, :, 0] - viz_data['wave_fields'][:, :, 1]
        cmap = LinearSegmentedColormap.from_list('wave', ['#3498db', 'white', '#e74c3c'])
        
        im = ax.contourf(viz_data['xx'], viz_data['yy'], wave_diff, 
                         levels=50, cmap=cmap, alpha=0.8)
        ax.contour(viz_data['xx'], viz_data['yy'], wave_diff, 
                   levels=[0], colors='black', linewidths=2, linestyles='--')
        
        colors = ['#3498db', '#e74c3c']
        for c in [0, 1]:
            mask = y == c
            ax.scatter(X[mask, 0], X[mask, 1], 
                      c=colors[c], edgecolors='white', 
                      s=60, linewidths=1.5, zorder=5)
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        plt.colorbar(im, ax=ax, label='Wave Difference')
    
    plt.suptitle('Effect of Oscillation Term on Decision Boundary', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def active_learning_demo():
    """主动学习演示"""
    
    # 生成数据
    np.random.seed(42)
    X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
    
    # 初始只有6个标注样本（每类3个）
    initial_indices = []
    for c in [0, 1]:
        class_indices = np.where(y == c)[0]
        initial_indices.extend(np.random.choice(class_indices, 3, replace=False))
    
    X_initial = X[initial_indices]
    y_initial = y[initial_indices]
    
    # 剩余作为未标注池
    pool_mask = np.ones(len(X), dtype=bool)
    pool_mask[initial_indices] = False
    X_pool = X[pool_mask]
    y_pool = y[pool_mask]  # 实际中这是未知的，这里仅用于评估
    
    # 创建主动学习器
    learner = CRLActiveLearner(lambda_base=0.4, omega=3.0)
    learner.initialize(X_initial, y_initial)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    stages = [0, 5, 10, 20, 30, 50]
    
    for ax_idx, n_queries in enumerate(stages):
        ax = axes.flat[ax_idx]
        
        # 查询并标注
        while len(learner.y_labeled_) < len(initial_indices) + n_queries:
            if len(X_pool) == 0:
                break
            query_idx = learner.query(X_pool, n_queries=1, strategy='cai')
            learner.teach(X_pool[query_idx], y_pool[query_idx])
            # 从池中移除
            keep_mask = np.ones(len(X_pool), dtype=bool)
            keep_mask[query_idx] = False
            X_pool = X_pool[keep_mask]
            y_pool = y_pool[keep_mask]
        
        # 可视化当前状态
        model = learner.model
        margin = 0.5
        x_min, x_max = X[:, 0].min() - margin, X[:, 0].max() + margin
        y_min, y_max = X[:, 1].min() - margin, X[:, 1].max() + margin
        
        viz_data = create_ripple_visualization_data(
            model, 
            x_range=(x_min, x_max), 
            y_range=(y_min, y_max),
            resolution=100
        )
        
        # 绘制决策边界
        proba = viz_data['proba'][:, :, 1]
        cmap = LinearSegmentedColormap.from_list('wave', ['#3498db', 'white', '#e74c3c'])
        ax.contourf(viz_data['xx'], viz_data['yy'], proba, 
                   levels=np.linspace(0, 1, 21), cmap=cmap, alpha=0.6)
        ax.contour(viz_data['xx'], viz_data['yy'], proba, 
                  levels=[0.5], colors='black', linewidths=2)
        
        # 绘制所有数据点（灰色）
        ax.scatter(X[:, 0], X[:, 1], c='lightgray', s=20, alpha=0.5)
        
        # 绘制已标注点
        colors = ['#3498db', '#e74c3c']
        for c in [0, 1]:
            mask = learner.y_labeled_ == c
            ax.scatter(learner.X_labeled_[mask, 0], learner.X_labeled_[mask, 1], 
                      c=colors[c], edgecolors='black', s=80, linewidths=1.5, zorder=5)
        
        # 计算全数据集上的准确率
        if hasattr(model, 'X_train_'):
            acc = accuracy_score(y, model.predict(X))
        else:
            acc = 0
        
        ax.set_title(f'Labeled: {len(learner.y_labeled_)} samples\nAccuracy: {acc:.2%}', 
                    fontsize=11, fontweight='bold')
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
    
    plt.suptitle('Active Learning with CRL (CAI Strategy)\nSelecting samples from high-ambiguity regions', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def main():
    """主函数"""
    print("=" * 60)
    print("认知涟漪学习 (CRL) - 可视化演示")
    print("=" * 60)
    
    # 1. 主要可视化：Moon数据集
    print("\n[1/4] 生成主可视化图（Moon数据集）...")
    X, y = make_moons(n_samples=150, noise=0.15, random_state=42)
    model = CognitiveRippleLearning(lambda_base=0.4, omega=4.0, gamma=0.5)
    model.fit(X, y)
    
    fig1 = visualize_ripple_field(model, X, y, "CRL on Moon Dataset")
    fig1.savefig('crl_main_visualization.png', dpi=150, bbox_inches='tight', 
                 facecolor='white', edgecolor='none')
    print("  保存: crl_main_visualization.png")
    
    # 2. 单个涟漪可视化
    print("\n[2/4] 生成单涟漪可视化...")
    fig2 = visualize_single_ripple(model, sample_idx=25, X_train=X, y_train=y)
    fig2.savefig('crl_single_ripple.png', dpi=150, bbox_inches='tight',
                 facecolor='white', edgecolor='none')
    print("  保存: crl_single_ripple.png")
    
    # 3. 有无振荡对比
    print("\n[3/4] 生成振荡效应对比图...")
    fig3 = compare_with_without_oscillation()
    fig3.savefig('crl_oscillation_comparison.png', dpi=150, bbox_inches='tight',
                 facecolor='white', edgecolor='none')
    print("  保存: crl_oscillation_comparison.png")
    
    # 4. 主动学习演示
    print("\n[4/4] 生成主动学习演示图...")
    fig4 = active_learning_demo()
    fig4.savefig('crl_active_learning.png', dpi=150, bbox_inches='tight',
                 facecolor='white', edgecolor='none')
    print("  保存: crl_active_learning.png")
    
    plt.close('all')
    
    print("\n" + "=" * 60)
    print("所有可视化图像已生成完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
