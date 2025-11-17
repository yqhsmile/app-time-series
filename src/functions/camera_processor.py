import os
import sys
import cv2
import base64
import subprocess
from datetime import datetime
import numpy as np
from typing import Any, Tuple
from collections import defaultdict
from ultralytics import YOLO  # 假设使用Ultralytics的YOLOv8


from app_functions_sdk_py.contracts import errors
from app_functions_sdk_py.contracts.dtos.event import Event
from app_functions_sdk_py.interfaces import AppFunctionContext

from ..custom_config import AppCustomConfig

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)
from src import constants


class CameraProcessor:
    def __init__(self, custom_config: AppCustomConfig):
        # 初始化摄像头配置和对应模型
        self.camera_models = defaultdict(dict)
        self.camera_configs = defaultdict(dict)
        self.trackers = defaultdict(dict)

        self.__init_conf(custom_config)

    def __init_conf(self, custom_config: AppCustomConfig):
        for _, camera_config in custom_config.Cameras.items():
            camera_id = camera_config.CameraId
            self.camera_models[camera_id] = YOLO(root_dir + camera_config.ModelPath).to("cuda:0")
            self.camera_configs[camera_id] = camera_config.Processing

    def process_frame(self, ctx: AppFunctionContext, data: Any) -> Tuple[bool, Any]:
        """
        处理来自特定摄像头的帧
        :param camera_id: 摄像头ID
        :param frame: 输入图像帧
        :return: 处理后的帧和检测结果
        """
        if data is None:
            # not receive a result
            return False, errors.new_common_edgex(
                errors.ErrKind.SERVER_ERROR,
                f"function process_frame in pipeline '{ctx.pipeline_id()}': No Data Received",
            )

        if isinstance(data, Event):
            event_id = data.id
            ctx.logger().info(f"CameraProcessor: processed_frame event_id: '{event_id}'")

            readings = data.readings
            for reading in readings:
                camera_id = reading.deviceName
                if camera_id not in self.camera_models:
                    return False, errors.new_common_edgex(
                        errors.ErrKind.CONTRACT_INVALID,
                        f"function process_frame in pipeline '{ctx.pipeline_id()}': No this camera name",
                    )

                if reading.binaryValue is None or len(reading.binaryValue) == 0:
                    ctx.logger().error(f"CameraProcessor: processed_frame binaryValue is None or len(reading.binaryValue) == 0")
                    continue

                image_array = np.frombuffer(reading.binaryValue, np.uint8)
                image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

                # 获取对应摄像头的模型, 使用YOLO进行检测
                model = self.camera_models[camera_id]

                results = model.track(
                    image, persist=True, half=True, conf=0.3, show=False, verbose=False, tracker="bytetrack.yaml"
                )
                ctx.logger().info(f"CameraProcessor: processed_frame event_id: '{event_id}' done ")

                # ctx.logger().debug(f"result: {results}")

                # 更新跟踪信息
                self._update_tracking(camera_id, results)

                # 返回处理结果
                processed_frame = results[0].plot()  # 可视化结果

                _, encoded_image = cv2.imencode(".jpg", processed_frame)

                # timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
                # save_path = f"{timestamp}.jpg"
                # with open(save_path, "wb") as image_file:
                #     image_file.write(encoded_image)

                base64_encoded = base64.b64encode(encoded_image.tobytes()).decode("utf-8")
                reading.binaryValue = base64_encoded

            return True, data

        return False, errors.new_common_edgex(
            errors.ErrKind.SERVER_ERROR, f"function crop in pipeline '{ctx.pipeline_id()}': unexpected type received"
        )

    def _update_tracking(self, camera_id, results):
        """
        更新目标跟踪信息
        """
        if not results[0].boxes:
            return

        boxes = results[0].boxes.xyxy.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        class_ids = results[0].boxes.cls.cpu().tolist()
        confidences = results[0].boxes.conf.float().cpu().tolist()

        # 更新跟踪器状态
        for box, track_id, cls_id, conf in zip(boxes, track_ids, class_ids, confidences):
            self.trackers[camera_id][track_id] = {
                "box": box,
                "class": cls_id,
                "confidence": conf,
            }

    def get_camera_ids(self):
        """获取所有已配置的摄像头ID"""
        return list(self.camera_models.keys())


def new_camera_processor(
    custom_config: AppCustomConfig,
) -> CameraProcessor:
    """
    new_camera_processor creates a new instance of CameraProcessor
    """
    return CameraProcessor(custom_config)
