#  Copyright (C) 2024 IOTech Ltd
#  SPDX-License-Identifier: Apache-2.0
"""
This module provides the classes and functions for ImageProcessor
"""
import os
import sys
import cv2
import base64

import numpy as np
from datetime import datetime

from typing import Any, Tuple

from app_functions_sdk_py.contracts import errors
from app_functions_sdk_py.contracts.dtos.event import Event
from app_functions_sdk_py.interfaces import AppFunctionContext


parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
import constants


def resize(ctx: AppFunctionContext, data: Any) -> Tuple[bool, Any]:
    """resize image"""
    if data is None:
        # We didn't receive a result
        return False, errors.new_common_edgex(
            errors.ErrKind.CONTRACT_INVALID, f"function resize in pipeline '{ctx.pipeline_id()}': No Data Received"
        )

    if isinstance(data, Event):
        event_id = data.id
        ctx.logger().info(f"CameraProcessor: processed_frame event_id: '{event_id}'")
        readings = data.readings
        for reading in readings:
            if reading.binaryValue is None or len(reading.binaryValue) == 0:
                ctx.logger().error(f"CameraProcessor: processed_frame binaryValue is None or len(reading.binaryValue) == 0")
                continue

            # 保存收到的原图
            # timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
            # save_path = f"{timestamp}.jpg"
            # with open(save_path, 'wb') as image_file:
            #     image_file.write(reading.binaryValue)

            image_array = np.frombuffer(reading.binaryValue, np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            dsize = (int(constants.IPS_W), int(constants.IPS_H))
            ctx.logger().info(f"CameraProcessor: processed_frame dsize: '{dsize}'")

            resized_image = cv2.resize(image, dsize)

            # timestamp = datetime.now().strftime("resize-%Y%m%d%H%M%S%f")
            # save_path = f"{timestamp}.jpg"
            # cv2.imwrite(save_path, resized_image)

            _, encoded_image = cv2.imencode(".jpg", resized_image)
            base64_encoded = base64.b64encode(encoded_image.tobytes()).decode("utf-8")
            reading.binaryValue = base64_encoded

            ctx.logger().debug(
                "resize in pipeline '%s', new_size(%d, %d)", ctx.pipeline_id(), constants.IPS_W, constants.IPS_H
            )

        return True, data

    return False, errors.new_common_edgex(
        errors.ErrKind.SERVER_ERROR, f"function resize in pipeline '{ctx.pipeline_id()}': unexpected type received"
    )


def crop(ctx: AppFunctionContext, data: Any) -> tuple[bool, Any]:
    """crop image"""
    if data is None:
        # We didn't receive a result
        return False, errors.new_common_edgex(
            errors.ErrKind.CONTRACT_INVALID, f"function crop in pipeline '{ctx.pipeline_id()}': No Data Received"
        )

    if isinstance(data, Event):
        readings = data.readings
        for reading in readings:
            if reading.binaryValue is None or len(reading.binaryValue) == 0:
                ctx.logger().error(f"CameraProcessor: processed_frame binaryValue is None or len(reading.binaryValue) == 0")
                continue
            image_array = np.frombuffer(reading.binaryValue, np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            # 进行裁剪操作 START_X, START_Y, CROP_W, CROP_H
            cropped_image = image[
                constants.START_Y : constants.START_Y + constants.CROP_H,
                constants.START_X : constants.START_X + constants.CROP_W,
            ]

            # timestamp = datetime.now().strftime("resize-%Y%m%d%H%M%S%f")
            # save_path = f"{timestamp}.jpg"
            # cv2.imwrite(save_path, cropped_image)

            _, encoded_image = cv2.imencode(".jpg", cropped_image)
            base64_encoded = base64.b64encode(encoded_image.tobytes()).decode("utf-8")
            reading.binaryValue = base64_encoded

            ctx.logger().debug(
                "crop in pipeline '%s', crop area: START_X(%d), START_Y(%d), CROP_W(%d), CROP_H(%d)",
                ctx.pipeline_id(),
                constants.START_X,
                constants.START_Y,
                constants.CROP_W,
                constants.CROP_H,
            )

        return True, data

    return False, errors.new_common_edgex(
        errors.ErrKind.SERVER_ERROR, f"function crop in pipeline '{ctx.pipeline_id()}': unexpected type received"
    )


def compress(ctx: AppFunctionContext, data: Any) -> tuple[bool, Any]:
    """compress image"""
    if data is None:
        # We didn't receive a result
        return False, errors.new_common_edgex(
            errors.ErrKind.CONTRACT_INVALID, f"function compress in pipeline '{ctx.pipeline_id()}': No Data Received"
        )

    if isinstance(data, Event):
        readings = data.readings
        for reading in readings:
            try:
                if reading.binaryValue is None or len(reading.binaryValue) == 0:
                    ctx.logger().error(f"CameraProcessor: processed_frame binaryValue is None or len(reading.binaryValue) == 0")
                    continue
                image_array = np.frombuffer(reading.binaryValue, np.uint8)
                image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

                # 进行图像压缩
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), constants.QUALITY]
                _, encoded_image = cv2.imencode(".jpg", image, encode_param)

                # timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
                # save_path = f"{timestamp}.jpg"
                # with open(save_path, "wb") as image_file:
                #     image_file.write(encoded_image)

                # 将编码后的图像数据转换为 Base64 字符串
                base64_encoded = base64.b64encode(encoded_image.tobytes()).decode("utf-8")
                reading.binaryValue = base64_encoded

                ctx.logger().debug("compress in pipeline '%s', quality: %d", ctx.pipeline_id(), constants.QUALITY)
            except Exception as e:
                ctx.logger().debug(f"Error in compress: {e}")
                return False, errors.new_common_edgex(
                    errors.ErrKind.SERVER_ERROR, f"function compress in pipeline '{ctx.pipeline_id()}': {e}"
                )

        return True, data

    return False, errors.new_common_edgex(
        errors.ErrKind.SERVER_ERROR, f"function compress in pipeline '{ctx.pipeline_id()}': unexpected type received"
    )
