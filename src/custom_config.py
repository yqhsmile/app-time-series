from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class ModelConfig:
    """模型配置信息"""

    ModelType: str = "timesfm"  # 模型类型（默认值，必须）
    ModelPath: str = "models/timesfm-2.5-200m-pytorch"  # 模型路径 (默认值，必须)
    ForecastLength: int = 50  # 预测长度（默认值，必须）
    ModelKwargs: Optional[Dict[str, Any]] = None  # 动态键值对（无默认值，可选）

    def validate(self):
        """验证模型配置合法性"""
        # 验证必填项（ModelPath 非空）
        if not self.ModelPath.strip():
            raise ValueError("Model path cannot be empty or whitespace")

        # 验证预测长度（正整数）
        if not isinstance(self.ForecastLength, int) or self.ForecastLength <= 0:
            raise ValueError("Forecast length must be a positive integer")

        # 验证 ModelKwargs（若提供则必须是 string-Any 字典）
        if self.ModelKwargs is not None:
            if not isinstance(self.ModelKwargs, dict):
                raise TypeError(
                    "ModelKwargs must be a dictionary (string-Any key-value pairs)"
                )
            # 验证所有键为字符串
            for key in self.ModelKwargs.keys():
                if not isinstance(key, str):
                    raise TypeError(f"ModelKwargs key '{key}' must be a string")


@dataclass
class AppCustomConfig:
    """应用自定义配置"""

    ModelConfig: ModelConfig = field(default_factory=ModelConfig)  # 模型配置

    def validate(self):
        """级联验证应用配置"""
        self.ModelConfig.validate()


@dataclass
class ServiceConfig:
    """服务级配置"""

    AppCustom: AppCustomConfig = field(default_factory=AppCustomConfig)
