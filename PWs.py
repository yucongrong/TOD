import numpy as np
from sklearn.preprocessing import Normalizer

def PWs(XText, dim):
    """
    对输入特征矩阵进行主成分分析（PCA）与白化处理，匹配 MATLAB 原函数逻辑
    参数：
        XText: np.ndarray, 输入特征矩阵，形状为 (样本数, 原特征维度)（对应 MATLAB 的行样本格式）
        dim: int, 降维后的目标维度（需小于原特征维度）
    返回：
        X_whitened: np.ndarray, 白化后的特征矩阵，形状为 (样本数, dim)
        U: np.ndarray, 原始特征协方差矩阵的 SVD 左奇异向量（对应 MATLAB 的 U）
        u: np.ndarray, 降维后特征协方差矩阵的 SVD 左奇异向量（对应 MATLAB 的 u）
        mu: np.ndarray, 原始特征的均值向量（按列计算），形状为 (1, 原特征维度)
        s: np.ndarray, 降维后特征协方差矩阵的 SVD 奇异值矩阵（对角矩阵），形状为 (dim, dim)
        dim: int, 输入的目标降维维度（与输入参数一致，保持输出格式匹配 MATLAB）
    """
    print("XText类型:", type(XText))  # 新增这行
    mu = np.mean(XText, axis=0).reshape(1, -1)
    XText_clean = XText[~np.any(np.isnan(XText), axis=1)]
    LAM = np.cov(XText_clean, rowvar=False)

    U, S_diag, Vt = np.linalg.svd(LAM, full_matrices=False)

    # S = np.diag(S_diag)

    scoreTest = (XText - mu) @ U  # 矩阵乘法用 @（Python 3.5+），等价于 np.matmul
    x_test = scoreTest[:, :dim]  # NumPy 切片左闭右开，:dim 对应 1:dim（MATLAB 索引从1开始）
    x_test_clean = x_test[~np.any(np.isnan(x_test), axis=1)]
    LAM_PCA = np.cov(x_test_clean, rowvar=False)
    u, s_diag, vt = np.linalg.svd(LAM_PCA, full_matrices=False)
    s = np.diag(s_diag)
    xRot = x_test @ u

    epsilon = 1e-5  # 对应 MATLAB 1*10^(-5)
    # inv_sqrt_s = 1 / np.sqrt(np.diag(s) + epsilon)

    lam = np.diag(s)  # 关键：需确保s是正确的特征值矩阵/向量，与MATLAB一致

    sum_lam = np.sum(lam, axis=0, keepdims=True)  # keepdims=True保持列向量，避免广播错误
    p = lam / sum_lam  # 元素级除法，与MATLAB一致

    p_flat = p.flatten()  # 展平为1维数组（对应MATLAB的列优先展平）
    p_flat = p_flat[p_flat != 0]  # 过滤掉所有0元素（避免后续log(0)报错）
    s_diag = np.diag(s)  # 提取s的对角元素（特征值向量）
    entropy = -np.sum(p_flat * np.log(p_flat))

    denominator = (s_diag ** (1 / entropy)) + epsilon  # 对应MATLAB的(diag(s).^(1/entropy))+epsilon
    diag_mat = np.diag(1 / denominator)  # 对应MATLAB的diag(1./(...))
    X_whitened = xRot @ diag_mat  # Python中@表示矩阵乘法（等价于np.matmul）
    normalizer = Normalizer(norm='l2')
    test_features_pca = normalizer.transform(X_whitened)
    return test_features_pca, U, u, mu, s, dim,entropy



