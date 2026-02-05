# 认知涟漪学习 (Cognitive Ripple Learning, CRL)

一个创新（bushi）的机器学习算法，将物理学中的波动与干涉概念引入分类问题。

## 核心思想

传统机器学习方法将训练样本视为孤立的点，而CRL将每个样本视为一个"认知波源"：

- **涟漪扩散**：每个样本向周围空间辐射影响力，形成涟漪场
- **干涉叠加**：多个样本的涟漪相互叠加，同类建设性干涉，异类破坏性干涉
- **自然边界**：决策边界自然涌现于干涉节线处

## 算法特点

| 特性 | 描述 |
|------|------|
| 🌊 **涟漪场建模** | 每个样本产生衰减+振荡的涟漪场 |
| 🔄 **自适应波长** | 稀疏区域自动扩大影响范围 |
| ⚖️ **类别平衡** | 稀有类别自动获得更高振幅 |
| 🎯 **认知模糊指数** | 内置不确定性度量 |
| 🔍 **可解释性** | 预测可追溯到具体样本贡献 |

## 安装

```bash
pip install numpy scipy scikit-learn matplotlib
```

## 快速开始

```python
from cognitive_ripple_learning import CognitiveRippleLearning

# 创建模型
model = CognitiveRippleLearning(
    lambda_base=1.0,    # 基础波长
    omega=3.0,          # 振荡频率
    gamma=0.5,          # 波长自适应系数
    use_oscillation=True # 启用干涉效应
)

# 训练
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)
proba = model.predict_proba(X_test)

# 获取认知模糊指数（不确定性）
cai = model.cognitive_ambiguity_index(X_test)

# 解释单个预测
explanation = model.explain_prediction(X_test[0])
```

## 核心参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `lambda_base` | 1.0 | 基础波长，控制涟漪影响范围 |
| `omega` | 2.0 | 振荡频率，控制干涉条纹密度 |
| `gamma` | 0.5 | 波长自适应系数 (0-1) |
| `k_density` | 5 | 局部密度估计的近邻数 |
| `amplitude_boost_rare` | 1.5 | 稀有类别的振幅增益 |
| `use_oscillation` | True | 是否启用振荡项 |

## 主动学习

CRL内置了基于认知模糊指数的主动学习策略：

```python
from cognitive_ripple_learning import CRLActiveLearner

learner = CRLActiveLearner(lambda_base=0.5, omega=3.0)
learner.initialize(X_initial, y_initial)

# 选择最有价值的样本
indices = learner.query(X_pool, n_queries=5, strategy='cai')

# 添加新标注
learner.teach(X_new, y_new)
```

## 可视化

```python
from visualize_crl import visualize_ripple_field, visualize_single_ripple

# 可视化完整涟漪场
fig = visualize_ripple_field(model, X_train, y_train)

# 可视化单个样本的涟漪
fig = visualize_single_ripple(model, sample_idx=0, X_train=X_train, y_train=y_train)
```

## 文件结构

```
crl/
├── cognitive_ripple_learning.py  # 核心算法实现
├── visualize_crl.py              # 可视化工具
├── benchmark_experiments.py      # 性能对比实验
├── crl_benchmark_results.csv     # 实验结果
└── *.png                         # 可视化图像
```

## 实验结果摘要

在多种数据集上的表现：

- **Moon数据集**: 91.8% 准确率
- **同心圆**: 98.0% 准确率  
- **多分类(4类)**: 99.6% 准确率
- **螺旋数据**: 86.9% 准确率（优于SVM/MLP）

### 小样本学习优势

| 样本数 | CRL | KNN | SVM |
|--------|-----|-----|-----|
| 10 | **84.7%** | 74.2% | 77.8% |
| 20 | **90.2%** | 85.5% | 87.9% |
| 30 | 90.2% | **90.6%** | 90.1% |

CRL在极小样本场景下表现突出。

## 理论联系

CRL可以看作多种经典方法的统一泛化：

| 方法 | CRL视角 |
|------|---------|
| KNN | 只考虑最近k个涟漪 |
| RBF网络 | 只有衰减项，无振荡 |
| 高斯过程 | 涟漪间有协方差但无振荡 |
| 原型网络 | 每类一个涟漪中心 |

## 扩展方向

- **时序涟漪**：在时间维度上也产生涟漪
- **图涟漪**：在图结构上定义涟漪传播
- **深度涟漪**：用神经网络学习度量空间

*这是一个概念验证实现，旨在探索将物理直觉引入机器学习的可能性。*
