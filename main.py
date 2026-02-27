import numpy as np
import pickle

from init_params import init_params
from pca_and_whitening import pca_and_whitening
from batch_l2_distance_evaluation import batch_l2_distance_evaluation

def PCA_result(net: str, test_set: str, query_feat_norm: np.ndarray, test_feat_norm: np.ndarray, gnd: np.ndarray):
    """PCA和白化处理"""
    return pca_and_whitening(query_feat_norm, test_feat_norm,
                             [8, 16, 32, 64, 128, 256, 512, 768, 1024])

def main():
    # # 初始化配置
    params = init_params()

    # 加载Ground Truth
    print("加载Ground Truth...")
    with open(f"gnd_{params['test_set']}.pkl", "rb") as f:
        gnd_data = pickle.load(f)
    gnd = gnd_data["gnd"]

    test_feat_norm = np.load("saved_features/test_feat_norm_roxford5k.npy")
    query_feat_norm = np.load("saved_features/query_feat_norm_roxford5k.npy")
    print("\n=== 开始PCA和白化处理 ===")
    testfeat_pca, queryfeat_pca, _, _, _, _, _ = PCA_result(
        net=params["net"],
        test_set=params["test_set"],
        test_feat_norm=test_feat_norm,
        query_feat_norm=query_feat_norm,
        gnd=gnd
    )

    batch_l2_distance_evaluation(
        test_pca_list=list(testfeat_pca.keys()),
        query_pca_list=list(queryfeat_pca.keys()),
        test_feat_storage=testfeat_pca,
        query_feat_storage=queryfeat_pca,
        gnd=gnd
    )

if __name__ == "__main__":
    main()