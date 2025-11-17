import os
import sys

import timesfm
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)

from src.llm.times_series_llm import TimeSeriesLLM


# ======================== TimesFM模型子类 ========================
class TimesFMModel(TimeSeriesLLM):
    def _init_config(self, **kwargs):
        """初始化TimesFM 2.5特异性配置"""
        # 默认配置
        default_config = {
            "max_context": 1024,
            "max_horizon": 256,
            "normalize_inputs": True,
            "use_continuous_quantile_head": True,
            "force_flip_invariance": True,
            "infer_is_positive": True,
            "fix_quantile_crossing": True,
            "torch_compile": True,
            "local_files_only": True,
        }
        # 合并用户自定义配置（优先级：用户传入 > 默认）
        default_config.update(kwargs)
        return default_config

    def _load_model(self):
        """加载TimesFM 2.5模型（优化为本地预训练权重加载）"""
        print(f"\n[TimesFM 2.5] 加载模型...")
        print(f"[TimesFM 2.5] 配置：设备={self.device}，模型路径={self.model_path}")

        # 校验模型路径
        if not self.model_path or not os.path.exists(self.model_path):
            print(f"[TimesFM 2.5] 错误：模型路径不存在 -> {self.model_path}")
            self.model = None
            return

        try:
            # 从本地预训练权重加载
            self.model = TimesFM_2p5_200M_torch.from_pretrained(
                pretrained_model_name_or_path=self.model_path,
                torch_compile=self.config["torch_compile"],
                local_files_only=self.config["local_files_only"],
                device_map=self.device,  # 指定设备（GPU/CPU）
            )
            print("[TimesFM 2.5] 模型加载成功！")

            # 编译模型（传入ForecastConfig）
            forecast_config = timesfm.ForecastConfig(
                max_context=self.config["max_context"],
                max_horizon=self.config["max_horizon"],
                normalize_inputs=self.config["normalize_inputs"],
                use_continuous_quantile_head=self.config[
                    "use_continuous_quantile_head"
                ],
                force_flip_invariance=self.config["force_flip_invariance"],
                infer_is_positive=self.config["infer_is_positive"],
                fix_quantile_crossing=self.config["fix_quantile_crossing"],
            )
            self.model.compile(forecast_config)

            print("[TimesFM 2.5] 模型加载和编译成功！")
        except Exception as e:
            print(f"[TimesFM 2.5] 模型加载失败：{str(e)}")
            self.model = None

    def _forecast(self, processed_data, forecast_length):
        """TimesFM 2.5预测逻辑（匹配官方forecast接口）"""
        if self.model is None:
            print("[TimesFM 2.5] 未加载有效模型，无法预测")
            return None

        print(f"[TimesFM 2.5] 预测未来{forecast_length}个时间步...")
        print(f"[TimesFM 2.5] 输入序列长度：{len(processed_data)}")

        try:
            # 官方接口：inputs接收列表格式（支持多序列，此处单序列）
            point_forecast, quantile_forecast = self.model.forecast(
                horizon=forecast_length,
                inputs=[processed_data],  # 包装为列表（兼容多序列输入）
            )
            print(
                f"[TimesFM 2.5] 预测完成：点预测形状={point_forecast.shape}，分位数预测形状={quantile_forecast.shape}"
            )
            return {
                "point_forecast": point_forecast,
                "quantile_forecast": quantile_forecast,
            }
        except Exception as e:
            print(f"[TimesFM 2.5] 预测失败：{str(e)}")
            return None

    def postprocess_prediction(self, raw_preds):
        """TimesFM 2.5结果后处理：确保输出格式统一"""
        point_forecast = raw_preds["point_forecast"]
        quantile_forecast = raw_preds["quantile_forecast"]

        # 官方输出格式说明：
        # point_forecast: (num_sequences, forecast_length)
        # quantile_forecast: (num_sequences, forecast_length, 10) （10个分位数）
        # 此处num_sequences=1（单序列输入），保持原始格式即可

        print(
            f"[TimesFM 2.5] 后处理完成：点预测={point_forecast.shape}，分位数预测={quantile_forecast.shape}"
        )
        return {
            "point_forecast": point_forecast,
            "quantile_forecast": quantile_forecast,
        }
