"""
Core components and data structures for the Red Zone Monitoring System.
"""

from .data_models import *
from .interfaces import *
from .coordinate_transformer import CoordinateTransformer

__all__ = [
    # Re-export from data_models
    "Detection",
    "CameraPose",
    "RedZone", 
    "TrackedPerson",
    "Intrusion",
    "CameraIntrinsics",
    "SystemState",
    "FrameProcessingResult",
    "SystemConfiguration",
    "TrackingStatus",
    "DisplayZone",
    "SLAMResult",
    
    # Re-export from interfaces
    "DetectorInterface",
    "SLAMInterface",
    "TrackerInterface", 
    "CoordinateTransformerInterface",
    "ZoneManagerInterface",
    "ZoneMonitorInterface",
    "UIHandlerInterface",
    
    # Re-export from implementations
    "CoordinateTransformer"
]