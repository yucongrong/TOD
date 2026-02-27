import numpy as np
from typing import Tuple, List  # 新增List导入，用于多维度列表类型标注
from PWs import PWs
from query_PWs import query_PWs

def pca_and_whitening(
        query_features: np.ndarray,
        test_features: np.ndarray,
        dims: List[int]  # 改为多维度列表，支持传入多个维度值
) -> Tuple[dict[int, np.ndarray], dict[int, np.ndarray],
dict[int, np.ndarray], dict[int, np.ndarray],
dict[int, np.ndarray], dict[int, np.ndarray], dict[int, int]]:
    """
    支持多维度计算的PCA与白化处理函数

    参数:
        query_features: 查询特征矩阵
        test_features: 测试特征矩阵
        dims: 需要计算的维度列表（如[50, 100, 200]）

    返回:
        7个字典，键为维度值，值为对应维度的计算结果：
        - test_pca_dict: 各维度的测试特征PCA结果
        - query_pca_dict: 各维度的查询特征PCA结果
        - U_dict: 各维度的投影矩阵U
        - u_dict: 各维度的中间矩阵u
        - mu_dict: 各维度的均值向量
        - s_dict: 各维度的特征值向量
        - out_dim_dict: 各维度的实际输出维度
    """
    # 初始化结果字典，用于存储不同维度的计算结果
    test_pca_dict = {}
    query_pca_dict = {}
    U_dict = {}
    u_dict = {}
    mu_dict = {}
    s_dict = {}
    out_dim_dict = {}

    # 循环处理每个维度
    for dim in dims:
        # 对测试特征执行PCA与白化
        test_pca, U, u, mu, s, out_dim,entropy = PWs(test_features, dim)
        # 对查询特征执行对应维度的PCA变换（复用测试特征的PCA参数）
        query_pca = query_PWs(query_features, U, u, mu, s, out_dim,entropy)

        # 将当前维度的结果存入对应字典
        test_pca_dict[dim] = test_pca
        query_pca_dict[dim] = query_pca
        U_dict[dim] = U
        u_dict[dim] = u
        mu_dict[dim] = mu
        s_dict[dim] = s
        out_dim_dict[dim] = out_dim

    # 返回所有维度的结果字典
    return (test_pca_dict, query_pca_dict, U_dict,
            u_dict, mu_dict, s_dict, out_dim_dict)
