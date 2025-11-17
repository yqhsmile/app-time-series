import torch
import numpy as np

from abc import ABC, abstractmethod


# ======================== 时序大模型抽象基类 ========================
class TimeSeriesLLM(ABC):
    """时序大模型抽象基类，封装通用功能"""

    def __init__(self, model_path=None, device=None, **kwargs):
        self.model_path = model_path  # 模型路径（本地加载用）
        self.device = device or self._get_default_device()  # 计算设备
        self.model = None  # 模型实例
        self.config = self._init_config(**kwargs)  # 模型配置
        self._load_model()  # 初始化时自动加载模型

    def _get_default_device(self):
        """通用设备选择（GPU优先）"""
        return (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )

    @abstractmethod
    def _init_config(self, **kwargs):
        """初始化模型配置（子类实现）"""
        pass

    @abstractmethod
    def _load_model(self):
        """加载模型（子类实现特异性逻辑）"""
        pass

    def preprocess_data(self, data, min_val=-100, max_val=1000):
        """通用数据预处理：格式转换、异常值过滤"""
        if data is None:
            print("原始数据为空，预处理失败")
            return None

        # 转换为numpy数组并去重/过滤异常值
        data_array = np.array(data).astype(np.float32)
        data_array = data_array[~np.isnan(data_array)]  # 去除NaN
        data_array = data_array[
            (data_array > min_val) & (data_array < max_val)
        ]  # 过滤极端值

        print(f"数据预处理完成：原始{len(data)}条 -> 有效{len(data_array)}条")
        return data_array

    @abstractmethod
    def _forecast(self, processed_data, forecast_length):
        """核心预测逻辑（子类实现）"""
        pass

    def postprocess_prediction(self, raw_preds):
        """通用预测后处理（子类可重写扩展）"""
        return raw_preds

    def forecast(self, raw_data, forecast_length=100):
        """统一预测接口：预处理 -> 预测 -> 后处理"""
        # 1. 数据预处理
        processed_data = self.preprocess_data(raw_data)
        if (
            processed_data is None or len(processed_data) < forecast_length * 2
        ):  # 确保历史数据充足
            print("有效数据不足，无法完成预测")
            return None

        # 2. 核心预测
        raw_preds = self._forecast(processed_data, forecast_length)
        if raw_preds is None:
            print("预测执行失败")
            return None

        # 3. 结果后处理
        return self.postprocess_prediction(raw_preds)
