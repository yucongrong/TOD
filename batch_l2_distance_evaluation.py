import numpy as np
from compute_map import compute_map

def evaluate_setup(ranks, gnd_data, setup_type):
    """根据评估设置类型处理gnd数据并计算评估指标"""
    ks = [1,5,10,100]
    ranks = ([[ranks[row][col] for row in range(len(ranks))] for col in range(len(ranks[0]))])
    ranks = np.array(ranks)

    gnd = [item.copy() for item in gnd_data]
    for item in gnd:
        if setup_type == 'E':
            item['ok'] = item['easy'].copy()
            item['junk'] = np.concatenate([item['junk'], item['hard']]) if 'hard' in item else item['junk'].copy()
        elif setup_type == 'M':
            item['ok'] = np.concatenate([item['easy'], item['hard']]) if 'hard' in item else item['easy'].copy()
            item['junk'] = item['junk'].copy()
        elif setup_type == 'H':
            item['ok'] = item['hard'].copy() if 'hard' in item else np.array([])
            item['junk'] = np.concatenate([item['junk'], item['easy']]) if 'easy' in item else item['junk'].copy()
        else:
            raise ValueError(f"不支持的评估类型：{setup_type}，仅支持'E'/'M'/'H'")

    map_score, aps, mpr, prs = compute_map(ranks, gnd, ks)
    return map_score, aps, mpr, prs

def get_feat_by_numeric_var(numeric_var: int, feat_storage: dict) -> np.ndarray:
    """
    通过数字变量从存储容器中提取对应的特征矩阵
    参数：
        numeric_var: 指向特征矩阵的数字变量（如索引、标记）
        feat_storage: 特征矩阵存储容器（键为数字变量，值为对应的ndarray）
    返回：
        数字变量对应的特征矩阵（ndarray）
    """
    if numeric_var not in feat_storage:
        raise KeyError(f"数字变量 {numeric_var} 在特征存储容器中不存在！")
    feat = feat_storage[numeric_var]
    if not isinstance(feat, np.ndarray):
        raise TypeError(f"数字变量 {numeric_var} 对应的内容不是ndarray！实际类型：{type(feat)}")
    return feat

def batch_l2_distance_evaluation(
        test_pca_list: list[int],  # 每个元素是“指向测试特征矩阵的数字变量”
        query_pca_list: list[int],  # 每个元素是“指向查询特征矩阵的数字变量”
        test_feat_storage: dict[int, np.ndarray],  # 测试特征存储容器（数字变量→ndarray）
        query_feat_storage: dict[int, np.ndarray],  # 查询特征存储容器（数字变量→ndarray）
        gnd: list[dict]
) -> dict:
    """
    核心逻辑：通过数字变量从存储容器中提取特征矩阵，再批量计算L2距离与评估指标
    """

    batch_results = {}

    for group_idx, (test_num_var, query_num_var) in enumerate(zip(test_pca_list, query_pca_list)):
        print(f"=== 处理第{group_idx}组：测试数字变量={test_num_var}，查询数字变量={query_num_var} ===")

        test_feat = get_feat_by_numeric_var(test_num_var, test_feat_storage)
        query_feat = get_feat_by_numeric_var(query_num_var, query_feat_storage)

        test_dim = test_feat.shape[1]
        query_dim = query_feat.shape[1]
        assert test_dim == query_dim, \
            f"第{group_idx}组维度不匹配！测试特征维度：{test_dim}，查询特征维度：{query_dim}"

        diff = query_feat[:, np.newaxis, :] - test_feat[np.newaxis, :, :]
        dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))

        sorted_indices = np.argsort(dist_matrix, axis=1)

        mapE, E_aps, mprE, E_prs = evaluate_setup(sorted_indices, gnd, 'E')
        mapM, M_aps, mprM, M_prs = evaluate_setup(sorted_indices, gnd, 'M')
        mapH, H_aps, mprH, H_prs = evaluate_setup(sorted_indices, gnd, 'H')
        ks = [1, 5, 10, 100]

        print(f"测试特征形状：{test_feat.shape}（样本数：{test_feat.shape[0]}，维度：{test_dim}）")
        print(f"查询特征形状：{query_feat.shape}（样本数：{query_feat.shape[0]}，维度：{query_dim}）")

        print('>> mAP E: {}, M: {}, H: {}'.format(
                                                      np.around(mapE * 100, decimals=2),
                                                      np.around(mapM * 100, decimals=2),
                                                      np.around(mapH * 100, decimals=2)))
        print('>> mP@k{} E: {}, M: {}, H: {}'.format(np.array(ks),
                                                         np.around(mprE * 100, decimals=2),
                                                         np.around(mprM * 100, decimals=2),
                                                         np.around(mprH * 100, decimals=2)))

    return batch_results


