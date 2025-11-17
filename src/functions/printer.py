from typing import Any, Tuple


from app_functions_sdk_py.contracts import errors
from app_functions_sdk_py.contracts.dtos.event import Event
from app_functions_sdk_py.interfaces import AppFunctionContext


def log_event_details(ctx: AppFunctionContext, data: Any) -> Tuple[bool, Any]:
    """
    Print the event data details to the console
    """
    # Leverage the built-in logging service in EdgeX
    if data is None:
        return False, errors.new_common_edgex(errors.ErrKind.CONTRACT_INVALID, "print_to_console: No Data Received")

    if isinstance(data, Event) is False:
        return False, errors.new_common_edgex(
            errors.ErrKind.CONTRACT_INVALID,
            f"log_event_details: type received is not an Event " f"in pipeline '{ctx.pipeline_id()}'",
        )

    event_id = data.id
    ctx.logger().info(f"log_event_details event_id: '{event_id}'")

    for index, reading in enumerate(data.readings):
        value_type = reading.valueType.lower()
        if value_type == "binary":
            ctx.logger().info(
                f"log_event_details: Reading #{index + 1} received in pipeline '{ctx.pipeline_id()}' with ID={reading.id}, Device={reading.deviceName}, "
                f"Resource={reading.resourceName}, Origin={reading.origin}, ValueType={reading.valueType}, "
                f"MediaType={reading.mediaType} and BinaryValue of size=`{len(reading.binaryValue)}`"
            )
        elif value_type == "string":
            ctx.logger().info(
                f"log_event_details: Reading #{index + 1} received in pipeline '{ctx.pipeline_id()}' with ID={reading.id}, Device={reading.deviceName}, "
                f"Resource={reading.resourceName}, Origin={reading.origin}, ValueType={reading.valueType}, "
                f"Value size=`{len(reading.value)}`"
            )
        else:
            ctx.logger().info(
                f"log_event_details: Reading #{index + 1} received in pipeline '{ctx.pipeline_id()}' with ID={reading.id}, Device={reading.deviceName}, "
                f"Resource={reading.resourceName}, Origin={reading.origin}, ValueType={reading.valueType}, "
                f"Value=`{reading.value}`"
            )

    return True, data
