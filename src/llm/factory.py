import os
import sys

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)

from src.llm.sundial_model import SundialModel
from src.llm.timesfm_model import TimesFMModel

from src.llm.times_series_llm import TimeSeriesLLM


# ======================== 模型工厂（核心入口）========================
class TimeSeriesModelFactory:
    """时序模型工厂类：通过model_type自动创建对应模型实例"""

    # 支持的模型类型映射（扩展新模型时只需添加映射）
    SUPPORTED_MODELS = {"timesfm": TimesFMModel, "sundial": SundialModel}

    @staticmethod
    def create_model(model_type, model_path=None, device=None, **kwargs):
        """
        创建模型实例的统一接口

        Args:
            model_type (str): 模型类型，支持 "timesfm" / "sundial"
            model_path (str): 本地模型权重路径
            device (torch.device): 计算设备（自动选择GPU/CPU if None）
            **kwargs: 模型配置参数（会覆盖默认配置）

        Returns:
            TimeSeriesLLM: 对应模型的实例（失败返回None）
        """
        # 校验模型类型
        model_type = model_type.lower()
        if model_type not in TimeSeriesModelFactory.SUPPORTED_MODELS:
            print(
                f"不支持的模型类型：{model_type}，支持的类型：{list(TimeSeriesModelFactory.SUPPORTED_MODELS.keys())}"
            )
            return None

        # 创建模型实例
        model_cls = TimeSeriesModelFactory.SUPPORTED_MODELS[model_type]
        try:
            print(f"开始创建{model_type}模型实例...")
            model = model_cls(model_path=model_path, device=device, **kwargs)
            return model if model.model is not None else None
        except Exception as e:
            print(f"创建{model_type}模型失败：{str(e)}")
            return None
