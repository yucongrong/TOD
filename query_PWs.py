import numpy as np
from sklearn.preprocessing import Normalizer

def query_PWs(q_features, U, u, mu, s, dim,entropy):
    """
    复现 MATLAB 的 query_PWs 函数：对查询特征进行 PCA 降维与白化（复用训练阶段的统计参数）
    参数：
        q_features: np.ndarray，输入查询特征矩阵，形状为 (查询样本数, 原特征维度)（行=样本，列=特征）
        U: np.ndarray，训练阶段特征协方差矩阵的 SVD 左奇异向量（复用自 PWs 函数输出）
        u: np.ndarray，训练阶段降维后特征协方差矩阵的 SVD 左奇异向量（复用自 PWs 函数输出）
        mu: np.ndarray，训练阶段特征的均值向量（复用自 PWs 函数输出，形状 (1, 原特征维度)）
        s: np.ndarray，训练阶段降维后特征协方差矩阵的 SVD 奇异值对角矩阵（复用自 PWs 函数输出）
        dim: int，目标降维维度（需与训练阶段的 dim 一致）
    返回：
        query_features_white: np.ndarray，白化后的查询特征矩阵，形状为 (查询样本数, dim)
    """

    q_features_proj = (q_features - mu) @ U  # 矩阵乘法用 @，等价于 MATLAB *
    q_test = q_features_proj[:, :dim]
    q_xRot = q_test @ u

    epsilon = 1e-5  # 对应 MATLAB 1*10^(-5)，防止除以 0
    s_diag = np.diag(s)  # 提取s的对角元素（特征值向量）
    denominator = (s_diag ** (1 / entropy)) + epsilon  # 对应MATLAB的(diag(s).^(1/entropy))+epsilon
    diag_mat = np.diag(1 / denominator)  # 对应MATLAB的diag(1./(...))
    query_features_white = q_xRot @ diag_mat  # Python中@表示矩阵乘法（等价于np.matmul）
    normalizer = Normalizer(norm='l2')
    query_features_pca = normalizer.transform(query_features_white)
    return query_features_pca

