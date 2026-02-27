def init_params():
    """初始化参数配置"""
    params = {
        "net": "Dinov2_vitl14_reg",
        "test_set": "roxford5k",
        # "test_set": "rparis6k",
        "image_paths": {
            "roxford5k": {
                "dataset": r"g:\dataset\oxford5k",
                "query_crop": r"g:\dataset\Oxfordquery70_cropT",
                "query_uncrop": r"g:\dataset\oxfordquery\UnCrop"
            },
            "rparis6k": {
                "dataset": r"G:\dataset\paris6k",
                "query_crop": r"G:\dataset\Parisquery70_cropT",
                "query_uncrop": r"G:\dataset\parisquery\uncrop"
            }
            # 可以添加其他数据集的图像路径
        }
    }
    return params