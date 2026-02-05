"""
CRL性能对比实验
===============

将CRL与传统机器学习方法进行对比
"""

import numpy as np
import pandas as pd
from sklearn.datasets import (
    make_moons, make_circles, make_classification,
    make_blobs, load_iris, load_wine
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

from cognitive_ripple_learning import CognitiveRippleLearning


def create_datasets():
    """创建多种测试数据集"""
    datasets = {}
    
    # 1. Moon数据集（非线性可分）
    X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
    datasets['Moons'] = (X, y)
    
    # 2. 同心圆数据集
    X, y = make_circles(n_samples=300, noise=0.1, factor=0.5, random_state=42)
    datasets['Circles'] = (X, y)
    
    # 3. 线性可分数据
    X, y = make_classification(
        n_samples=300, n_features=2, n_redundant=0, n_informative=2,
        n_clusters_per_class=1, random_state=42
    )
    datasets['Linear'] = (X, y)
    
    # 4. 不平衡数据
    X, y = make_classification(
        n_samples=300, n_features=2, n_redundant=0, n_informative=2,
        n_clusters_per_class=1, weights=[0.85, 0.15], random_state=42
    )
    datasets['Imbalanced'] = (X, y)
    
    # 5. 多类别数据
    X, y = make_blobs(n_samples=300, centers=4, n_features=2, random_state=42)
    datasets['Multi-class (4)'] = (X, y)
    
    # 6. 复杂边界
    np.random.seed(42)
    n = 150
    t = np.linspace(0, 4*np.pi, n)
    X1 = np.column_stack([t * np.cos(t), t * np.sin(t)]) + np.random.randn(n, 2) * 0.5
    X2 = np.column_stack([(t+0.5) * np.cos(t+np.pi), (t+0.5) * np.sin(t+np.pi)]) + np.random.randn(n, 2) * 0.5
    X = np.vstack([X1, X2])
    y = np.array([0]*n + [1]*n)
    datasets['Spiral'] = (X, y)
    
    # 7. Iris数据集（只取前两个特征用于2D可视化）
    from sklearn.datasets import load_iris
    iris = load_iris()
    X, y = iris.data[:, :2], iris.target
    datasets['Iris (2D)'] = (X, y)
    
    return datasets


def create_models():
    """创建对比模型"""
    models = {
        'CRL (ours)': CognitiveRippleLearning(
            lambda_base=1.0, omega=3.0, gamma=0.5,
            amplitude_boost_rare=1.5, use_oscillation=True
        ),
        'CRL (no osc)': CognitiveRippleLearning(
            lambda_base=1.0, omega=3.0, gamma=0.5,
            amplitude_boost_rare=1.5, use_oscillation=False
        ),
        'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
        'KNN (k=10)': KNeighborsClassifier(n_neighbors=10),
        'SVM (RBF)': SVC(kernel='rbf', gamma='scale'),
        'SVM (Linear)': SVC(kernel='linear'),
        'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42),
        'MLP': MLPClassifier(hidden_layer_sizes=(50, 25), max_iter=500, random_state=42),
    }
    return models


def run_experiment(datasets, models, n_runs=5, test_size=0.3):
    """运行对比实验"""
    
    results = []
    
    for dataset_name, (X, y) in datasets.items():
        print(f"\n处理数据集: {dataset_name}")
        
        for model_name, model in models.items():
            accuracies = []
            f1_scores = []
            
            for run in range(n_runs):
                # 划分数据
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42 + run
                )
                
                # 标准化
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                try:
                    # 训练和预测
                    model_copy = type(model)(**model.get_params())
                    model_copy.fit(X_train_scaled, y_train)
                    y_pred = model_copy.predict(X_test_scaled)
                    
                    acc = accuracy_score(y_test, y_pred)
                    f1 = f1_score(y_test, y_pred, average='weighted')
                    
                    accuracies.append(acc)
                    f1_scores.append(f1)
                except Exception as e:
                    print(f"    警告: {model_name} 在 {dataset_name} 上出错: {e}")
                    continue
            
            if accuracies:
                results.append({
                    'Dataset': dataset_name,
                    'Model': model_name,
                    'Accuracy (mean)': np.mean(accuracies),
                    'Accuracy (std)': np.std(accuracies),
                    'F1 (mean)': np.mean(f1_scores),
                    'F1 (std)': np.std(f1_scores)
                })
                
        print(f"  完成")
    
    return pd.DataFrame(results)


def small_sample_experiment():
    """小样本学习实验"""
    print("\n" + "=" * 60)
    print("小样本学习实验")
    print("=" * 60)
    
    X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
    
    # 固定测试集
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    
    # 标准化
    scaler = StandardScaler()
    X_train_full = scaler.fit_transform(X_train_full)
    X_test = scaler.transform(X_test)
    
    sample_sizes = [10, 20, 30, 50, 100, 200]
    
    results = {name: [] for name in ['CRL', 'KNN', 'SVM', 'RF']}
    
    for n_samples in sample_sizes:
        # 随机采样训练数据
        accs = {name: [] for name in results.keys()}
        
        for seed in range(10):
            np.random.seed(seed)
            indices = np.random.choice(len(X_train_full), n_samples, replace=False)
            X_train = X_train_full[indices]
            y_train = y_train_full[indices]
            
            # CRL
            crl = CognitiveRippleLearning(lambda_base=0.8, omega=3.0)
            crl.fit(X_train, y_train)
            accs['CRL'].append(accuracy_score(y_test, crl.predict(X_test)))
            
            # KNN
            knn = KNeighborsClassifier(n_neighbors=min(5, n_samples-1))
            knn.fit(X_train, y_train)
            accs['KNN'].append(accuracy_score(y_test, knn.predict(X_test)))
            
            # SVM
            svm = SVC(kernel='rbf', gamma='scale')
            svm.fit(X_train, y_train)
            accs['SVM'].append(accuracy_score(y_test, svm.predict(X_test)))
            
            # RF
            rf = RandomForestClassifier(n_estimators=50, random_state=seed)
            rf.fit(X_train, y_train)
            accs['RF'].append(accuracy_score(y_test, rf.predict(X_test)))
        
        for name in results.keys():
            results[name].append((np.mean(accs[name]), np.std(accs[name])))
    
    # 打印结果
    print(f"\n{'样本数':<10}", end='')
    for name in results.keys():
        print(f"{name:<15}", end='')
    print()
    print("-" * 70)
    
    for i, n in enumerate(sample_sizes):
        print(f"{n:<10}", end='')
        for name in results.keys():
            mean, std = results[name][i]
            print(f"{mean:.3f}±{std:.3f}    ", end='')
        print()
    
    return sample_sizes, results


def imbalanced_experiment():
    """不平衡数据实验"""
    print("\n" + "=" * 60)
    print("不平衡数据实验")
    print("=" * 60)
    
    imbalance_ratios = [0.5, 0.3, 0.2, 0.1, 0.05]
    
    results = {name: [] for name in ['CRL', 'CRL (boosted)', 'KNN', 'SVM']}
    
    for ratio in imbalance_ratios:
        accs = {name: [] for name in results.keys()}
        f1s = {name: [] for name in results.keys()}
        
        for seed in range(10):
            X, y = make_classification(
                n_samples=500, n_features=2, n_redundant=0, n_informative=2,
                n_clusters_per_class=1, weights=[1-ratio, ratio], 
                random_state=seed
            )
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=seed
            )
            
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            
            # CRL (no boost)
            crl = CognitiveRippleLearning(lambda_base=1.0, amplitude_boost_rare=1.0)
            crl.fit(X_train, y_train)
            y_pred = crl.predict(X_test)
            accs['CRL'].append(accuracy_score(y_test, y_pred))
            f1s['CRL'].append(f1_score(y_test, y_pred, average='weighted'))
            
            # CRL (boosted)
            crl_boost = CognitiveRippleLearning(lambda_base=1.0, amplitude_boost_rare=2.0)
            crl_boost.fit(X_train, y_train)
            y_pred = crl_boost.predict(X_test)
            accs['CRL (boosted)'].append(accuracy_score(y_test, y_pred))
            f1s['CRL (boosted)'].append(f1_score(y_test, y_pred, average='weighted'))
            
            # KNN
            knn = KNeighborsClassifier(n_neighbors=5)
            knn.fit(X_train, y_train)
            y_pred = knn.predict(X_test)
            accs['KNN'].append(accuracy_score(y_test, y_pred))
            f1s['KNN'].append(f1_score(y_test, y_pred, average='weighted'))
            
            # SVM
            svm = SVC(kernel='rbf', gamma='scale')
            svm.fit(X_train, y_train)
            y_pred = svm.predict(X_test)
            accs['SVM'].append(accuracy_score(y_test, y_pred))
            f1s['SVM'].append(f1_score(y_test, y_pred, average='weighted'))
        
        for name in results.keys():
            results[name].append({
                'acc_mean': np.mean(accs[name]),
                'acc_std': np.std(accs[name]),
                'f1_mean': np.mean(f1s[name]),
                'f1_std': np.std(f1s[name])
            })
    
    # 打印结果
    print(f"\n少数类比例 | ", end='')
    for name in results.keys():
        print(f"{name:<18}", end='')
    print()
    print("-" * 90)
    
    for i, ratio in enumerate(imbalance_ratios):
        print(f"{ratio:<11.0%} | ", end='')
        for name in results.keys():
            r = results[name][i]
            print(f"F1:{r['f1_mean']:.3f}±{r['f1_std']:.2f}  ", end='')
        print()
    
    return imbalance_ratios, results


def main():
    """主函数"""
    print("=" * 70)
    print("认知涟漪学习 (CRL) - 性能对比实验")
    print("=" * 70)
    
    # 实验1: 综合对比
    print("\n" + "=" * 60)
    print("实验1: 综合性能对比")
    print("=" * 60)
    
    datasets = create_datasets()
    models = create_models()
    
    results_df = run_experiment(datasets, models, n_runs=5)
    
    # 按数据集分组显示
    print("\n综合结果:")
    print("-" * 80)
    
    for dataset in results_df['Dataset'].unique():
        print(f"\n{dataset}:")
        subset = results_df[results_df['Dataset'] == dataset].copy()
        subset = subset.sort_values('Accuracy (mean)', ascending=False)
        
        for _, row in subset.iterrows():
            acc = f"{row['Accuracy (mean)']:.3f}±{row['Accuracy (std)']:.3f}"
            f1 = f"{row['F1 (mean)']:.3f}±{row['F1 (std)']:.3f}"
            print(f"  {row['Model']:<20} Acc: {acc:<15} F1: {f1}")
    
    # 实验2: 小样本学习
    small_sample_experiment()
    
    # 实验3: 不平衡数据
    imbalanced_experiment()
    
    # 保存完整结果
    results_df.to_csv('crl_benchmark_results.csv', index=False)
    print("\n完整结果已保存到: crl_benchmark_results.csv")
    
    print("\n" + "=" * 70)
    print("所有实验完成!")
    print("=" * 70)


if __name__ == '__main__':
    main()
