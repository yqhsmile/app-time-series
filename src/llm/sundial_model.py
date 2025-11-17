import os
import sys

import torch
from transformers import AutoModelForCausalLM

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)
from src.llm.times_series_llm import TimeSeriesLLM


# ======================== Sundial模型子类（保持不变） ========================
class SundialModel(TimeSeriesLLM):
    def _init_config(self, **kwargs):
        """初始化Sundial特异性配置"""
        default_config = {
            "num_samples": 50,  # 生成样本数
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "generate_kwargs": {"temperature": 0.7, "do_sample": True},
        }
        default_config.update(kwargs)
        return default_config

    def _load_model(self):
        """加载Sundial模型（特异性实现）"""
        print(
            f"\n[Sundial] 加载模型（路径：{self.model_path}，设备：{self.device}）..."
        )
        if not self.model_path or not os.path.exists(self.model_path):
            print(f"[Sundial] 模型路径不存在：{self.model_path}")
            self.model = None
            return

        try:
            # 设备映射配置
            device_map = (
                {"": self.device.index} if self.device.type == "cuda" else "cpu"
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                trust_remote_code=self.config["trust_remote_code"],
                device_map=device_map,
                low_cpu_mem_usage=self.config["low_cpu_mem_usage"],
            )
            print("[Sundial] 模型加载成功")
        except Exception as e:
            print(f"[Sundial] 模型加载失败：{str(e)}")
            self.model = None

    def _forecast(self, processed_data, forecast_length):
        """Sundial预测逻辑（特异性实现）"""
        if self.model is None:
            return None

        num_samples = self.config["num_samples"]
        print(
            f"[Sundial] 生成{num_samples}个样本，预测未来{forecast_length}个时间步..."
        )
        try:
            # 数据格式转换：(seq_len,) -> (1, seq_len) -> 设备迁移
            seqs = (
                torch.tensor(processed_data, dtype=torch.float32)
                .unsqueeze(0)
                .to(self.device)
            )

            # 生成预测（覆盖默认max_new_tokens）
            generate_kwargs = self.config["generate_kwargs"].copy()
            generate_kwargs["max_new_tokens"] = forecast_length

            output = self.model.generate(
                seqs, num_samples=num_samples, **generate_kwargs
            )
            return {"raw_output": output.cpu().numpy()}
        except Exception as e:
            print(f"[Sundial] 预测失败：{str(e)}")
            return None

    def postprocess_prediction(self, raw_preds):
        """Sundial结果后处理：维度规整+均值计算"""
        raw_output = raw_preds["raw_output"]
        num_samples = self.config["num_samples"]
        forecast_length = raw_output.shape[-1] if raw_output.ndim >= 2 else 0

        # 维度调整：确保格式为 (num_samples, forecast_length)
        if raw_output.ndim == 3:
            raw_output = raw_output.squeeze(0)  # 移除batch维度
        if raw_output.shape[0] != num_samples:
            raw_output = raw_output.reshape(num_samples, forecast_length)

        # 计算均值预测
        mean_prediction = raw_output.mean(axis=0)

        print(
            f"[Sundial] 预测后处理完成：样本形状{raw_output.shape}，均值预测形状{mean_prediction.shape}"
        )
        return {"sample_predictions": raw_output, "mean_prediction": mean_prediction}
