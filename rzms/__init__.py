"""
Red Zone Monitoring System (RZMS)

An enterprise-grade computer vision solution for industrial safety monitoring.
Combines YOLO-based person detection, Visual SLAM, and interactive red zone management.
"""

__version__ = "1.0.0"
__author__ = "RZMS Development Team"

from .core.data_models import (
    Detection,
    CameraPose,
    RedZone,
    TrackedPerson,
    Intrusion,
    CameraIntrinsics,
    SystemState,
    FrameProcessingResult,
    SystemConfiguration
)

from .core.interfaces import (
    DetectorInterface,
    SLAMInterface,
    TrackerInterface,
    CoordinateTransformerInterface,
    ZoneManagerInterface,
    ZoneMonitorInterface,
    UIHandlerInterface
)

__all__ = [
    # Data Models
    "Detection",
    "CameraPose", 
    "RedZone",
    "TrackedPerson",
    "Intrusion",
    "CameraIntrinsics",
    "SystemState",
    "FrameProcessingResult",
    "SystemConfiguration",
    
    # Interfaces
    "DetectorInterface",
    "SLAMInterface", 
    "TrackerInterface",
    "CoordinateTransformerInterface",
    "ZoneManagerInterface",
    "ZoneMonitorInterface",
    "UIHandlerInterface"
]