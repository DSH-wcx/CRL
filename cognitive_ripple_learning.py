"""
认知涟漪学习 (Cognitive Ripple Learning, CRL)
==============================================

一个创新的机器学习算法，将每个训练样本视为一个"认知波源"，
通过涟漪的叠加与干涉来进行预测。

作者: Claude (Anthropic)
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import NearestNeighbors
from typing import Optional, Tuple, List, Dict
import warnings


class CognitiveRippleLearning(BaseEstimator, ClassifierMixin):
    """
    认知涟漪学习分类器
    
    核心思想：
    - 每个训练样本产生一个涟漪场
    - 涟漪具有振幅（影响力）、衰减（距离递减）、振荡（干涉效应）
    - 预测通过所有涟漪的叠加来完成
    
    参数
    ----------
    lambda_base : float, default=1.0
        基础波长，控制涟漪的基本影响范围
    
    omega : float, default=2.0
        振荡频率，控制干涉条纹的密度
    
    gamma : float, default=0.5
        波长自适应系数，控制密度对波长的影响程度
    
    k_density : int, default=5
        用于估计局部密度的近邻数
    
    amplitude_boost_rare : float, default=1.5
        稀有类别的振幅增益
    
    use_oscillation : bool, default=True
        是否使用振荡项（干涉效应）
    
    metric : str, default='euclidean'
        距离度量方式
    """
    
    def __init__(
        self,
        lambda_base: float = 1.0,
        omega: float = 2.0,
        gamma: float = 0.5,
        k_density: int = 5,
        amplitude_boost_rare: float = 1.5,
        use_oscillation: bool = True,
        metric: str = 'euclidean'
    ):
        self.lambda_base = lambda_base
        self.omega = omega
        self.gamma = gamma
        self.k_density = k_density
        self.amplitude_boost_rare = amplitude_boost_rare
        self.use_oscillation = use_oscillation
        self.metric = metric
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'CognitiveRippleLearning':
        """
        训练CRL模型
        
        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            训练数据
        y : array-like of shape (n_samples,)
            目标标签
            
        返回
        -------
        self : object
            训练后的模型
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        self.X_train_ = X
        self.label_encoder_ = LabelEncoder()
        self.y_train_ = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_
        self.n_classes_ = len(self.classes_)
        
        # 计算各类别的样本比例
        unique, counts = np.unique(self.y_train_, return_counts=True)
        self.class_weights_ = {c: len(y) / (self.n_classes_ * cnt) 
                               for c, cnt in zip(unique, counts)}
        
        # 计算每个样本的局部密度和自适应波长
        self._compute_adaptive_wavelengths()
        
        # 计算每个样本的振幅
        self._compute_amplitudes()
        
        # 为每个类别设置相位偏移（用于多分类时的干涉分离）
        self.phases_ = {c: c * np.pi / self.n_classes_ for c in unique}
        
        return self
    
    def _compute_adaptive_wavelengths(self):
        """计算自适应波长"""
        n_samples = len(self.X_train_)
        k = min(self.k_density, n_samples - 1)
        
        if k < 1:
            self.lambdas_ = np.full(n_samples, self.lambda_base)
            return
            
        # 使用k近邻估计局部密度
        nn = NearestNeighbors(n_neighbors=k + 1, metric=self.metric)
        nn.fit(self.X_train_)
        distances, _ = nn.kneighbors(self.X_train_)
        
        # 局部密度：k / (到第k个邻居的距离的体积估计)
        k_distances = distances[:, -1]
        k_distances = np.maximum(k_distances, 1e-10)  # 避免除零
        
        # 简化的密度估计
        local_densities = k / k_distances
        global_density = np.mean(local_densities)
        
        # 自适应波长：稀疏区域波长更大
        density_ratios = global_density / np.maximum(local_densities, 1e-10)
        self.lambdas_ = self.lambda_base * np.power(density_ratios, self.gamma)
        
        # 限制波长范围
        self.lambdas_ = np.clip(self.lambdas_, 
                                 self.lambda_base * 0.1, 
                                 self.lambda_base * 10)
        
    def _compute_amplitudes(self):
        """计算每个样本的振幅"""
        self.amplitudes_ = np.ones(len(self.X_train_))
        
        # 根据类别稀有度调整振幅
        for i, label in enumerate(self.y_train_):
            weight = self.class_weights_[label]
            # 稀有类别获得更高振幅
            if weight > 1.0:
                boost = 1 + (weight - 1) * (self.amplitude_boost_rare - 1)
                self.amplitudes_[i] = boost
                
    def _compute_ripple(
        self, 
        X: np.ndarray, 
        sample_idx: int
    ) -> np.ndarray:
        """
        计算单个训练样本在查询点处产生的涟漪值
        
        参数
        ----------
        X : array-like of shape (n_queries, n_features)
            查询点
        sample_idx : int
            训练样本索引
            
        返回
        -------
        ripple : array of shape (n_queries,)
            涟漪值
        """
        # 计算距离
        x_i = self.X_train_[sample_idx:sample_idx+1]
        distances = cdist(X, x_i, metric=self.metric).flatten()
        
        # 获取该样本的参数
        A_i = self.amplitudes_[sample_idx]
        lambda_i = self.lambdas_[sample_idx]
        
        # 衰减函数 (Gaussian decay)
        decay = np.exp(-distances**2 / (2 * lambda_i**2))
        
        # 振荡函数 (产生干涉效应)
        # 修正：使用距离的绝对振荡，中心处为正峰值
        # 这样同类样本在中心区域会建设性干涉
        if self.use_oscillation:
            # 使用衰减的振荡，在距离为0处值为1
            # 振荡随距离产生正负交替，但始终被衰减包络
            oscillation = np.cos(self.omega * distances / lambda_i)
            # 确保在样本中心处涟漪为正
            ripple = A_i * decay * np.maximum(oscillation, 0) + A_i * decay * 0.3
        else:
            ripple = A_i * decay
        
        return ripple
    
    def _compute_wave_field(
        self, 
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算查询点处的总波场
        
        参数
        ----------
        X : array-like of shape (n_queries, n_features)
            查询点
            
        返回
        -------
        wave_fields : array of shape (n_queries, n_classes)
            每个类别的波场强度
        total_coverage : array of shape (n_queries,)
            总涟漪覆盖度
        """
        n_queries = X.shape[0]
        wave_fields = np.zeros((n_queries, self.n_classes_))
        total_coverage = np.zeros(n_queries)
        
        for i in range(len(self.X_train_)):
            ripple = self._compute_ripple(X, i)
            label = self.y_train_[i]
            wave_fields[:, label] += ripple
            total_coverage += np.abs(ripple)
            
        return wave_fields, total_coverage
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测类别概率
        
        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            待预测样本
            
        返回
        -------
        proba : array of shape (n_samples, n_classes)
            类别概率
        """
        X = np.asarray(X)
        wave_fields, _ = self._compute_wave_field(X)
        
        # 使用softmax转换为概率
        proba = softmax(wave_fields, axis=1)
        
        return proba
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测类别标签
        
        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            待预测样本
            
        返回
        -------
        y_pred : array of shape (n_samples,)
            预测标签
        """
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.label_encoder_.inverse_transform(indices)
    
    def cognitive_ambiguity_index(self, X: np.ndarray) -> np.ndarray:
        """
        计算认知模糊指数 (CAI)
        
        CAI值高表示该点处于涟漪干涉激烈的区域，
        是决策边界附近，预测不确定性高。
        
        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            查询点
            
        返回
        -------
        cai : array of shape (n_samples,)
            认知模糊指数，范围[0, 1]
        """
        X = np.asarray(X)
        wave_fields, total_coverage = self._compute_wave_field(X)
        
        # 最强波场的绝对值
        max_wave = np.max(np.abs(wave_fields), axis=1)
        
        # CAI = 1 - tanh(最强信号 / 总覆盖度)
        # 当某一方占主导时CAI低，势均力敌时CAI高
        ratio = max_wave / np.maximum(total_coverage, 1e-10)
        cai = 1 - np.tanh(ratio)
        
        return cai
    
    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        计算异常分数
        
        涟漪覆盖度低的点被视为异常
        
        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            查询点
            
        返回
        -------
        scores : array of shape (n_samples,)
            异常分数，越高越异常
        """
        X = np.asarray(X)
        _, total_coverage = self._compute_wave_field(X)
        
        # 异常分数 = 1 / (1 + coverage)
        scores = 1 / (1 + total_coverage)
        
        return scores
    
    def explain_prediction(
        self, 
        x: np.ndarray, 
        top_k: int = 5
    ) -> Dict:
        """
        解释单个预测
        
        参数
        ----------
        x : array-like of shape (n_features,)
            单个查询点
        top_k : int
            返回贡献最大的前k个样本
            
        返回
        -------
        explanation : dict
            包含预测解释的字典
        """
        x = np.asarray(x).reshape(1, -1)
        
        # 计算每个训练样本的涟漪贡献
        contributions = []
        for i in range(len(self.X_train_)):
            ripple = self._compute_ripple(x, i)[0]
            contributions.append({
                'index': i,
                'label': self.label_encoder_.inverse_transform([self.y_train_[i]])[0],
                'ripple_value': ripple,
                'distance': cdist(x, self.X_train_[i:i+1], metric=self.metric)[0, 0]
            })
        
        # 按涟漪绝对值排序
        contributions.sort(key=lambda c: abs(c['ripple_value']), reverse=True)
        
        # 预测结果
        proba = self.predict_proba(x)[0]
        pred_label = self.predict(x)[0]
        cai = self.cognitive_ambiguity_index(x)[0]
        
        return {
            'prediction': pred_label,
            'probabilities': {
                self.label_encoder_.inverse_transform([i])[0]: p 
                for i, p in enumerate(proba)
            },
            'cognitive_ambiguity': cai,
            'top_contributors': contributions[:top_k],
            'top_opponents': [c for c in contributions if c['label'] != pred_label][:top_k]
        }


class CRLActiveLearner:
    """
    基于CRL的主动学习器
    
    利用认知模糊指数(CAI)选择最有价值的样本进行标注
    """
    
    def __init__(
        self, 
        base_model: Optional[CognitiveRippleLearning] = None,
        **model_params
    ):
        """
        参数
        ----------
        base_model : CognitiveRippleLearning, optional
            基础CRL模型，如果不提供则创建新模型
        **model_params
            传递给CRL模型的参数
        """
        if base_model is not None:
            self.model = base_model
        else:
            self.model = CognitiveRippleLearning(**model_params)
            
        self.X_labeled_ = None
        self.y_labeled_ = None
        self.query_history_ = []
        
    def initialize(self, X_initial: np.ndarray, y_initial: np.ndarray):
        """用初始标注数据初始化"""
        self.X_labeled_ = np.asarray(X_initial).copy()
        self.y_labeled_ = np.asarray(y_initial).copy()
        self.model.fit(self.X_labeled_, self.y_labeled_)
        
    def query(
        self, 
        X_pool: np.ndarray, 
        n_queries: int = 1,
        strategy: str = 'cai'
    ) -> np.ndarray:
        """
        从未标注池中选择最有价值的样本
        
        参数
        ----------
        X_pool : array-like of shape (n_samples, n_features)
            未标注样本池
        n_queries : int
            选择的样本数
        strategy : str
            选择策略：'cai'（认知模糊）, 'anomaly'（异常），'random'（随机）
            
        返回
        -------
        indices : array of shape (n_queries,)
            选中样本在池中的索引
        """
        X_pool = np.asarray(X_pool)
        
        if strategy == 'cai':
            # 选择认知模糊度最高的样本
            scores = self.model.cognitive_ambiguity_index(X_pool)
        elif strategy == 'anomaly':
            # 选择最异常的样本
            scores = self.model.anomaly_score(X_pool)
        elif strategy == 'random':
            scores = np.random.rand(len(X_pool))
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
            
        indices = np.argsort(scores)[-n_queries:][::-1]
        
        return indices
    
    def teach(self, X_new: np.ndarray, y_new: np.ndarray):
        """
        用新标注的样本更新模型
        
        参数
        ----------
        X_new : array-like
            新标注的样本
        y_new : array-like
            新样本的标签
        """
        X_new = np.asarray(X_new)
        y_new = np.asarray(y_new)
        
        if X_new.ndim == 1:
            X_new = X_new.reshape(1, -1)
        if y_new.ndim == 0:
            y_new = np.array([y_new])
            
        self.X_labeled_ = np.vstack([self.X_labeled_, X_new])
        self.y_labeled_ = np.concatenate([self.y_labeled_, y_new])
        self.query_history_.append(len(self.X_labeled_))
        
        # 重新训练模型
        self.model.fit(self.X_labeled_, self.y_labeled_)


def create_ripple_visualization_data(
    model: CognitiveRippleLearning,
    x_range: Tuple[float, float] = (-3, 3),
    y_range: Tuple[float, float] = (-3, 3),
    resolution: int = 100
) -> Dict:
    """
    创建用于可视化涟漪场的数据
    
    参数
    ----------
    model : CognitiveRippleLearning
        训练好的CRL模型
    x_range, y_range : tuple
        可视化范围
    resolution : int
        网格分辨率
        
    返回
    -------
    viz_data : dict
        包含可视化所需数据的字典
    """
    # 创建网格
    xx, yy = np.meshgrid(
        np.linspace(x_range[0], x_range[1], resolution),
        np.linspace(y_range[0], y_range[1], resolution)
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    # 计算波场
    wave_fields, coverage = model._compute_wave_field(grid_points)
    
    # 计算预测概率和CAI
    proba = model.predict_proba(grid_points)
    cai = model.cognitive_ambiguity_index(grid_points)
    
    return {
        'xx': xx,
        'yy': yy,
        'wave_fields': wave_fields.reshape(resolution, resolution, -1),
        'coverage': coverage.reshape(resolution, resolution),
        'proba': proba.reshape(resolution, resolution, -1),
        'cai': cai.reshape(resolution, resolution),
        'predictions': np.argmax(proba, axis=1).reshape(resolution, resolution)
    }


if __name__ == '__main__':
    # 简单测试
    from sklearn.datasets import make_moons, make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    
    print("=" * 60)
    print("认知涟漪学习 (CRL) - 测试")
    print("=" * 60)
    
    # 测试1: Moon数据集
    print("\n[测试1] Moon数据集")
    X, y = make_moons(n_samples=200, noise=0.2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    model = CognitiveRippleLearning(lambda_base=0.5, omega=3.0)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"  准确率: {acc:.4f}")
    
    # 测试预测解释
    print("\n  预测解释示例:")
    explanation = model.explain_prediction(X_test[0])
    print(f"    预测类别: {explanation['prediction']}")
    print(f"    类别概率: {explanation['probabilities']}")
    print(f"    认知模糊度: {explanation['cognitive_ambiguity']:.4f}")
    print(f"    主要支持者: {explanation['top_contributors'][0]['label']} "
          f"(涟漪值={explanation['top_contributors'][0]['ripple_value']:.4f})")
    
    # 测试2: 不平衡数据
    print("\n[测试2] 不平衡数据集")
    X, y = make_classification(
        n_samples=300, n_features=2, n_redundant=0, n_informative=2,
        n_clusters_per_class=1, weights=[0.9, 0.1], random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    model = CognitiveRippleLearning(amplitude_boost_rare=2.0)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"  准确率: {acc:.4f}")
    
    # 测试3: 对比有无振荡
    print("\n[测试3] 振荡效应对比")
    X, y = make_moons(n_samples=200, noise=0.15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    model_with = CognitiveRippleLearning(use_oscillation=True, omega=4.0)
    model_without = CognitiveRippleLearning(use_oscillation=False)
    
    model_with.fit(X_train, y_train)
    model_without.fit(X_train, y_train)
    
    acc_with = accuracy_score(y_test, model_with.predict(X_test))
    acc_without = accuracy_score(y_test, model_without.predict(X_test))
    
    print(f"  有振荡准确率: {acc_with:.4f}")
    print(f"  无振荡准确率: {acc_without:.4f}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
