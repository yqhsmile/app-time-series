import sys
from pathlib import Path

# 获取项目根目录（your_project）：当前脚本目录（scripts）的父目录
project_root = Path(__file__).parent.parent  # Path(__file__) 是当前脚本路径
sys.path.append(str(project_root))  # 将根目录添加到 sys.path

import numpy as np
from src.llm.factory import TimeSeriesModelFactory

# 1. 配置参数
CONFIG = {
    # "model_type": "timesfm",  # 选择模型类型："timesfm" 或 "sundial"
    # "model_path": "../models/timesfm-2.5-200m-pytorch",  # 本地模型权重路径
    "model_type": "sundial",  # 选择模型类型："timesfm" 或 "sundial"
    "model_path": "../models/sundial-base-128m",  # 本地模型权重路径
    "device": None,  # 自动选择设备（GPU优先）
    "forecast_length": 50,  # 预测长度
    # 模型自定义配置（可选，会覆盖默认配置）
    "model_kwargs": {
        # TimesFM专属配置示例
        # "max_context": 1024,
        # "torch_compile": True,
        # Sundial专属配置示例（二选一）
        "num_samples": 100,
        "generate_kwargs": {}
    },
}

# 2. 创建模型实例（通过工厂类统一入口）
model = TimeSeriesModelFactory.create_model(
    model_type=CONFIG["model_type"],
    model_path=CONFIG["model_path"],
    device=CONFIG["device"],
    **CONFIG["model_kwargs"],
)

if model is not None:
    # 3. 准备测试数据（示例：1000个随机时序数据点）
    test_data = np.random.randn(1000).tolist()

    # 4. 执行预测
    predictions = model.forecast(
        raw_data=test_data, forecast_length=CONFIG["forecast_length"]
    )

    # 5. 打印预测结果概要
    if predictions:
        print(f"\n预测结果概要：")
        if CONFIG["model_type"] == "timesfm":
            print(f"点预测形状：{predictions['point_forecast'].shape}")
            print(f"分位数预测形状：{predictions['quantile_forecast'].shape}")
        elif CONFIG["model_type"] == "sundial":
            print(f"样本预测形状：{predictions['sample_predictions'].shape}")
            print(f"均值预测形状：{predictions['mean_prediction'].shape}")
