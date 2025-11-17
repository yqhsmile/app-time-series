"""
git clone https://github.com/google-research/timesfm.git
cd timesfm
pip install -e .
"""
import torch
import numpy as np
import timesfm
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch

#model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", torch_compile=True)

model = TimesFM_2p5_200M_torch.from_pretrained(
    pretrained_model_name_or_path="/home/yangquanhui/work/app-time-series/models/timesfm-2.5-200m-pytorch",  # 本地模型路径
    torch_compile=True,
    local_files_only=True  # 强制仅使用本地文件，不联网下载
)

model.compile(
    timesfm.ForecastConfig(
        max_context=1024,
        max_horizon=256,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    )
)
point_forecast, quantile_forecast = model.forecast(
    horizon=12,
    inputs=[
        np.linspace(0, 1, 100),
        np.sin(np.linspace(0, 20, 67)),
    ],  # Two dummy inputs
)
print(point_forecast.shape)  # (2, 12)
print(quantile_forecast.shape)  # (2, 12, 10): mean, then 10th to 90th quantiles.
