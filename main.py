import asyncio
import copy
import json
import logging
import os
from typing import Any, Optional, Tuple

from app_functions_sdk_py.contracts import errors
from app_functions_sdk_py.factory import new_app_service
from app_functions_sdk_py.functions import conversion, filters, mqtt
from app_functions_sdk_py.interfaces import AppFunctionContext
from app_functions_sdk_py.utils.factory.mqtt import MQTTClientConfig

from src import custom_config
from src.functions import printer
from src.llm.factory import TimeSeriesModelFactory
from src.llm.times_series_llm import TimeSeriesLLM


class AppTimeSeries:
    def __init__(self):
        self.service_key = "app-time-series"
        self.service = None
        self.service_config = None
        self.previous_config = None
        self.model: Optional[TimeSeriesLLM] = None

    def _load_model(self) -> Optional[TimeSeriesLLM]:
        """从配置加载模型（统一初始化入口）"""
        if not self.service_config or not self.service_config.AppCustom.ModelConfig:
            self.service.logger().error("Cannot load model: invalid service config")
            return None

        model_config = self.service_config.AppCustom.ModelConfig
        self.service.logger().info(
            f"Loading model - Type: {model_config.ModelType}, "
            f"Path: {model_config.ModelPath}, "
            f"ForecastLength: {model_config.ForecastLength}, "
            f"Device: {getattr(model_config, 'Device', None)}"
        )

        try:
            base_params = {
                "model_type": model_config.ModelType,
                "model_path": model_config.ModelPath,
                "device": getattr(model_config, "Device", None),
            }
            model_kwargs = model_config.ModelKwargs or {}
            model = TimeSeriesModelFactory.create_model(**base_params, **model_kwargs)

            if model:
                self.service.logger().info(
                    f"Successfully loaded model: {model_config.ModelType}"
                )
            else:
                self.service.logger().error(
                    f"Failed to create model: {model_config.ModelType}"
                )
            return model
        except Exception as e:
            self.service.logger().error(
                f"Model loading failed: {str(e)}", exc_info=True
            )
            return None

    def process_config_updates(self, updated_config: Any):
        """处理配置更新（支持模型热更新）"""
        self.service.logger().info("Changes detected in custom config")
        if not isinstance(updated_config, custom_config.AppCustomConfig):
            self.service.logger().error(
                "Unable to process config updates: invalid config type"
            )
            return

        if self.previous_config is None:
            self.previous_config = copy.deepcopy(self.service_config.AppCustom)
        self.service_config.AppCustom = updated_config

        if self.previous_config == updated_config:
            self.service.logger().info("No actual changes detected in config")
            return

        # 检测模型核心配置变化
        model_config = self.service_config.AppCustom.ModelConfig
        prev_model_config = self.previous_config.ModelConfig
        change_fields = []
        if prev_model_config.ModelType != model_config.ModelType:
            change_fields.append(
                f"ModelType ({prev_model_config.ModelType} → {model_config.ModelType})"
            )
        if prev_model_config.ModelPath != model_config.ModelPath:
            change_fields.append(
                f"ModelPath ({prev_model_config.ModelPath} → {model_config.ModelPath})"
            )
        if prev_model_config.ForecastLength != model_config.ForecastLength:
            change_fields.append(
                f"ForecastLength ({prev_model_config.ForecastLength} → {model_config.ForecastLength})"
            )
        if getattr(prev_model_config, "Device", None) != getattr(
            model_config, "Device", None
        ):
            change_fields.append(
                f"Device ({getattr(prev_model_config, 'Device', None)} → {getattr(model_config, 'Device', None)})"
            )
        if prev_model_config.ModelKwargs != model_config.ModelKwargs:
            change_fields.append("ModelKwargs (changed)")

        if change_fields:
            self.service.logger().info(
                f"ModelConfig changed fields: {', '.join(change_fields)}"
            )
            self.model = self._load_model()
        else:
            self.service.logger().info("No ModelConfig changes detected")

        self.previous_config = copy.deepcopy(updated_config)

    def _extract_time_series_data(self, data: dict) -> Tuple[bool, list, dict]:
        """提取 ObjectArray 中的时序数据（value 列表）"""
        # 验证顶层数据结构
        if not isinstance(data, list) or len(data) == 0:
            self.service.logger().error(
                "Invalid data structure: expected non-empty list"
            )
            return False, [], {}

        top_item = data[0]
        # 验证核心字段存在
        required_fields = ["deviceName", "resourceName", "objectValue"]
        if not all(field in top_item for field in required_fields):
            self.service.logger().error(
                f"Missing required fields: {', '.join(required_fields)}"
            )
            return False, [], {}

        # 验证 objectValue 结构
        object_value = top_item.get("objectValue", [])
        if not isinstance(object_value, list) or len(object_value) == 0:
            self.service.logger().error("objectValue is empty or not a list")
            return False, [], {}

        # 提取 value 列表（过滤无效数据）
        time_series = []
        timestamps = []
        for item in object_value:
            if isinstance(item, dict) and "value" in item and "timestamp" in item:
                val = item["value"]
                if isinstance(val, (int, float)):
                    time_series.append(val)
                    timestamps.append(item["timestamp"])
                else:
                    self.service.logger().warning(
                        f"Invalid value type: {type(val)} (skip)"
                    )
            else:
                self.service.logger().warning(
                    f"Invalid objectValue item: {item} (skip)"
                )

        # 保留上下文信息
        context = {
            "deviceName": top_item["deviceName"],
            "resourceName": top_item["resourceName"],
            "dataCount": len(time_series),
            "startTimestamp": timestamps[0] if timestamps else None,
            "endTimestamp": timestamps[-1] if timestamps else None,
        }

        if len(time_series) == 0:
            self.service.logger().error("No valid time series data extracted")
            return False, [], context

        self.service.logger().info(
            f"Extracted time series - Device: {context['deviceName']}, "
            f"Resource: {context['resourceName']}, "
            f"DataCount: {context['dataCount']}"
        )
        return True, time_series, context

    def forecast_process(self, ctx: AppFunctionContext, data: Any) -> Tuple[bool, Any]:
        """时序预测处理（适配 ObjectArray 格式数据）"""
        if data is None:
            self.service.logger().error(
                f"No data received in pipeline '{ctx.pipeline_id()}'"
            )
            return False, errors.new_common_edgex(
                errors.ErrKind.CONTRACT_INVALID, "Forecast process: No Data Received"
            )

        self.service.logger().info(
            f"Starting forecast process in pipeline '{ctx.pipeline_id()}'"
        )

        try:
            # 1. 数据格式转换（bytes → JSON 字典）
            if isinstance(data, bytes):
                data = data.decode("utf-8")
            if isinstance(data, str):
                data = json.loads(data)

            # 2. 提取时序数据（从 ObjectArray 中获取 value 列表）
            extract_success, time_series, context = self._extract_time_series_data(data)
            if not extract_success:
                return False, errors.new_common_edgex(
                    errors.ErrKind.CONTRACT_INVALID,
                    "Forecast process: Failed to extract time series data",
                )

            # 3. 检查模型就绪状态
            if not self.model:
                self.service.logger().warning("Model not ready, reloading...")
                self.model = self._load_model()
                if not self.model:
                    return False, errors.new_common_edgex(
                        errors.ErrKind.INTERNAL_ERROR,
                        "Forecast process: Model not available",
                    )

            # 4. 执行预测
            forecast_length = self.service_config.AppCustom.ModelConfig.ForecastLength
            predictions = self.model.forecast(
                raw_data=time_series, forecast_length=forecast_length
            )

            # 5. 构建结果（合并上下文 + 预测数据）
            result = {
                "status": "success",
                "context": context,
                "forecastConfig": {
                    "modelType": self.service_config.AppCustom.ModelConfig.ModelType,
                    "forecastLength": forecast_length,
                },
                "predictions": {},
            }

            # 适配不同模型的预测结果格式
            if predictions:
                if self.service_config.AppCustom.ModelConfig.ModelType == "timesfm":
                    result["predictions"] = {
                        "pointForecast": (
                            predictions.get("point_forecast", []).tolist()
                            if predictions.get("point_forecast") is not None
                            else []
                        ),
                        "quantileForecast": (
                            predictions.get("quantile_forecast", []).tolist()
                            if predictions.get("quantile_forecast") is not None
                            else []
                        ),
                    }
                elif self.service_config.AppCustom.ModelConfig.ModelType == "sundial":
                    result["predictions"] = {
                        "samplePredictions": (
                            predictions.get("sample_predictions", []).tolist()
                            if predictions.get("sample_predictions") is not None
                            else []
                        ),
                        "meanPrediction": (
                            predictions.get("mean_prediction", []).tolist()
                            if predictions.get("mean_prediction") is not None
                            else []
                        ),
                    }
            else:
                result["status"] = "failed"
                result["message"] = "No predictions generated"

            self.service.logger().info(
                f"Forecast completed - Device: {context['deviceName']}, "
                f"ForecastLength: {forecast_length}, "
                f"Status: {result['status']}"
            )
            return True, json.dumps(result).encode("utf-8")

        except json.JSONDecodeError as e:
            self.service.logger().error(f"JSON decode error: {str(e)}")
            return False, errors.new_common_edgex(
                errors.ErrKind.CONTRACT_INVALID,
                f"Forecast process: Invalid JSON data - {str(e)}",
            )
        except Exception as e:
            self.service.logger().error(
                f"Forecast process error: {str(e)}", exc_info=True
            )
            return False, errors.new_common_edgex(
                errors.ErrKind.INTERNAL_ERROR, f"Forecast process failed: {str(e)}"
            )

    def create_and_run_service(self) -> int:
        """创建并运行应用服务"""
        # 初始化应用服务
        service, result = new_app_service(self.service_key)
        if result is False:
            logging.error("Failed to create application service")
            return -1

        self.service = service
        self.service_config = custom_config.ServiceConfig()

        # 加载并验证配置
        try:
            service.load_custom_config(self.service_config, "AppCustom")
            self.service_config.AppCustom.validate()
        except Exception as e:
            self.service.logger().error(f"Config error: {str(e)}")
            return -1

        # 监听配置变化
        try:
            service.listen_for_custom_config_changes(
                self.service_config.AppCustom, "AppCustom", self.process_config_updates
            )
        except Exception as e:
            self.service.logger().error(
                f"Failed to listen for config changes: {str(e)}"
            )
            return -1

        # 初始化模型
        self.model = self._load_model()
        if not self.model:
            self.service.logger().critical("Failed to initialize model, exiting")
            return -1

        # MQTT 配置
        mqtt_config = MQTTClientConfig(
            broker_address="test.mosquitto.org",
            client_id="test_client",
            topic="test_topic",
            secret_name="",
            auth_mode="none",
        )

        # 设置函数流水线
        service.set_default_functions_pipeline(
            filters.new_filter_for(
                filter_values=["IotDB-Device01"]
            ).filter_by_device_name,  # 匹配数据中的 deviceName
            printer.log_event_details,
            conversion.Conversion().transform_to_json,
            self.forecast_process,  # 核心预测节点
            mqtt.new_mqtt_sender(mqtt_config=mqtt_config).mqtt_send,
        )

        # 运行服务
        self.service.logger().info("Starting time series application service...")
        try:
            asyncio.run(service.run())
        except KeyboardInterrupt:
            self.service.logger().info("Service stopped by user")
        except Exception as e:
            self.service.logger().error(
                f"Service runtime error: {str(e)}", exc_info=True
            )
            return -1

        return 0


if __name__ == "__main__":
    # 添加项目根目录到 Python 路径
    import sys
    from pathlib import Path

    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))

    app = AppTimeSeries()
    code = app.create_and_run_service()
    os._exit(code)
