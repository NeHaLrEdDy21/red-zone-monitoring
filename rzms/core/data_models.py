"""
Core data models and structures for the Red Zone Monitoring System.

This module defines all the primary data classes used throughout the system,
including detection results, camera poses, red zones, tracked persons, and
system configuration structures.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
from enum import Enum
import numpy as np
import time


class TrackingStatus(Enum):
    """SLAM tracking status enumeration."""
    INITIALIZING = "initializing"
    TRACKING = "tracking"
    LOST = "lost"
    RECOVERING = "recovering"
    FAILED = "failed"


@dataclass
class Detection:
    """
    Person detection result from YOLO.
    
    Attributes:
        bbox: Bounding box coordinates (x, y, width, height)
        confidence: Detection confidence score (0.0 to 1.0)
        center_point: Center point of bounding box (x, y) - calculated automatically
        bottom_center: Bottom center point for ground projection (x, y) - calculated automatically
    """
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float
    center_point: Tuple[float, float] = field(init=False)  # x, y center
    bottom_center: Tuple[float, float] = field(init=False)  # x, y bottom center for ground projection
    
    def __post_init__(self):
        """Calculate center and bottom center points from bbox."""
        x, y, w, h = self.bbox
        self.center_point = (x + w/2, y + h/2)
        self.bottom_center = (x + w/2, y + h)


@dataclass
class CameraPose:
    """
    Camera pose in world coordinates.
    
    Attributes:
        rotation_matrix: 3x3 rotation matrix
        translation_vector: 3x1 translation vector
        timestamp: Timestamp when pose was estimated
    """
    rotation_matrix: np.ndarray  # 3x3
    translation_vector: np.ndarray  # 3x1
    timestamp: float = field(default_factory=time.time)
    
    def __post_init__(self):
        """Validate matrix dimensions."""
        if self.rotation_matrix.shape != (3, 3):
            raise ValueError("Rotation matrix must be 3x3")
        if self.translation_vector.shape != (3, 1):
            raise ValueError("Translation vector must be 3x1")


@dataclass
class CameraIntrinsics:
    """
    Camera intrinsic parameters.
    
    Attributes:
        fx: Focal length x
        fy: Focal length y  
        cx: Principal point x
        cy: Principal point y
        distortion_coeffs: Distortion coefficients array
    """
    fx: float  # Focal length x
    fy: float  # Focal length y
    cx: float  # Principal point x
    cy: float  # Principal point y
    distortion_coeffs: np.ndarray  # Distortion coefficients
    
    def to_matrix(self) -> np.ndarray:
        """Convert to 3x3 camera matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])


@dataclass
class SLAMResult:
    """
    Result from SLAM processing.
    
    Attributes:
        pose: Estimated camera pose (None if tracking failed)
        keypoints: Detected keypoints in current frame
        matches: Feature matches with previous frame
        tracking_status: Current tracking status
        num_features: Number of features detected
        num_matches: Number of successful matches
    """
    pose: Optional[CameraPose]
    keypoints: List[Any]  # cv2.KeyPoint objects
    matches: List[Any]  # cv2.DMatch objects  
    tracking_status: TrackingStatus
    num_features: int = 0
    num_matches: int = 0
    
    def __post_init__(self):
        """Update feature and match counts."""
        self.num_features = len(self.keypoints)
        self.num_matches = len(self.matches)


@dataclass
class TrackedPerson:
    """
    Person being tracked across frames.
    
    Attributes:
        track_id: Unique identifier for this person
        detection: Current detection data
        world_position: Position in world coordinates (x, y, z)
        track_history: History of detections for this person
        last_seen: Timestamp when last detected
        in_zone: Whether currently in a red zone
        zone_entry_time: When person entered current zone
    """
    track_id: int
    detection: Detection
    world_position: Optional[Tuple[float, float, float]] = None
    track_history: List[Detection] = field(default_factory=list)
    last_seen: float = field(default_factory=time.time)
    in_zone: bool = False
    zone_entry_time: Optional[float] = None
    
    def update_detection(self, detection: Detection):
        """Update with new detection."""
        self.detection = detection
        self.track_history.append(detection)
        self.last_seen = time.time()
        
        # Keep history limited to last 30 detections
        if len(self.track_history) > 30:
            self.track_history = self.track_history[-30:]


@dataclass
class RedZone:
    """
    Red zone polygon in world coordinates.
    
    Attributes:
        zone_id: Unique identifier for this zone
        world_points: Polygon vertices in world coordinates
        created_timestamp: When zone was created
        name: Human-readable name for the zone
    """
    zone_id: str
    world_points: List[Tuple[float, float, float]]  # World coordinate polygon
    created_timestamp: float = field(default_factory=time.time)
    name: str = "Red Zone"


@dataclass
class DisplayZone:
    """
    Red zone projected to current camera view for display.
    
    Attributes:
        zone_id: Corresponding RedZone ID
        image_points: Polygon vertices projected to image coordinates
        is_complete: Whether polygon is complete and ready for display
    """
    zone_id: str
    image_points: List[Tuple[float, float]]  # Projected to current view
    is_complete: bool = True


@dataclass
class Intrusion:
    """
    Red zone intrusion event.
    
    Attributes:
        person_id: ID of person who intruded
        zone_id: ID of zone that was intruded
        world_position: Person's world position when intrusion detected
        timestamp: When intrusion was detected
        confidence_frames: Number of consecutive frames confirming intrusion
    """
    person_id: int
    zone_id: str
    world_position: Tuple[float, float, float]
    timestamp: float = field(default_factory=time.time)
    confidence_frames: int = 1


@dataclass
class SystemState:
    """
    Central system state container.
    
    Attributes:
        current_frame: Current video frame being processed
        camera_pose: Current camera pose estimate
        tracked_people: List of currently tracked people
        active_zones: List of active red zones
        current_intrusions: List of current intrusion events
        slam_status: Current SLAM tracking status
        debug_mode: Whether debug visualization is enabled
        frame_count: Total frames processed
        fps: Current processing frame rate
        display_zones: Zones projected to current camera view for display
    """
    current_frame: Optional[np.ndarray] = None
    camera_pose: Optional[CameraPose] = None
    tracked_people: List[TrackedPerson] = field(default_factory=list)
    active_zones: List[RedZone] = field(default_factory=list)
    current_intrusions: List[Intrusion] = field(default_factory=list)
    slam_status: TrackingStatus = TrackingStatus.INITIALIZING
    debug_mode: bool = False
    frame_count: int = 0
    fps: float = 0.0
    display_zones: List[DisplayZone] = field(default_factory=list)


@dataclass
class FrameProcessingResult:
    """
    Result of processing a single frame.
    
    Attributes:
        detections: Person detections found in frame
        slam_result: SLAM processing result
        tracked_people: Updated person tracks
        intrusions: New intrusion events detected
        processing_time_ms: Total processing time in milliseconds
    """
    detections: List[Detection]
    slam_result: SLAMResult
    tracked_people: List[TrackedPerson]
    intrusions: List[Intrusion]
    processing_time_ms: float


@dataclass
class SystemConfiguration:
    """
    System configuration parameters.

    Attributes:
        camera_intrinsics: Camera calibration parameters
        yolo_confidence_threshold: Minimum confidence for person detection
        slam_min_matches: Minimum feature matches required for SLAM
        slam_recovery_attempts: Max recovery attempts before reinitialization
        zone_confirmation_frames: Frames required to confirm intrusion
        performance_target_fps: Target processing frame rate
        debug_enabled: Enable debug visualizations
        log_level: Logging verbosity level
        config_file_path: Path to configuration file
        zone_file_path: Path to zone data file
        log_file_path: Path to log file
        auto_save_enabled: Enable automatic saving of configuration changes
        log_rotation_size_mb: Log file size limit for rotation (MB)
        log_retention_days: Number of days to retain log files
    """
    camera_intrinsics: CameraIntrinsics
    yolo_confidence_threshold: float = 0.5
    slam_min_matches: int = 50
    slam_recovery_attempts: int = 5
    zone_confirmation_frames: int = 3
    performance_target_fps: float = 15.0
    debug_enabled: bool = False
    log_level: str = "INFO"

    # SLAM-specific parameters
    slam_max_features: int = 1000
    slam_lowe_ratio: float = 0.7
    slam_ransac_threshold: float = 1.0

    # UI parameters
    display_scale_factor: float = 1.0
    ui_response_timeout_ms: float = 100.0

    # File paths and persistence settings
    config_file_path: str = "config/system_config.json"
    zone_file_path: str = "config/zones.json"
    log_file_path: str = "logs/rzms.log"
    auto_save_enabled: bool = True
    log_rotation_size_mb: int = 10
    log_retention_days: int = 30

    # Performance monitoring settings
    performance_monitoring_enabled: bool = True
    performance_log_interval_seconds: int = 60
    memory_usage_warning_threshold_mb: int = 500

    def validate(self) -> bool:
        """Validate configuration parameters."""
        if not (0.0 <= self.yolo_confidence_threshold <= 1.0):
            return False
        if self.slam_min_matches < 10:
            return False
        if self.zone_confirmation_frames < 1:
            return False
        if self.performance_target_fps <= 0:
            return False
        if not (0.0 < self.slam_lowe_ratio < 1.0):
            return False
        if self.slam_ransac_threshold <= 0:
            return False
        if self.log_rotation_size_mb <= 0:
            return False
        if self.log_retention_days <= 0:
            return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for serialization."""
        return {
            'camera_intrinsics': {
                'fx': self.camera_intrinsics.fx,
                'fy': self.camera_intrinsics.fy,
                'cx': self.camera_intrinsics.cx,
                'cy': self.camera_intrinsics.cy,
                'distortion_coeffs': self.camera_intrinsics.distortion_coeffs.tolist()
            },
            'yolo_confidence_threshold': self.yolo_confidence_threshold,
            'slam_min_matches': self.slam_min_matches,
            'slam_recovery_attempts': self.slam_recovery_attempts,
            'zone_confirmation_frames': self.zone_confirmation_frames,
            'performance_target_fps': self.performance_target_fps,
            'debug_enabled': self.debug_enabled,
            'log_level': self.log_level,
            'slam_max_features': self.slam_max_features,
            'slam_lowe_ratio': self.slam_lowe_ratio,
            'slam_ransac_threshold': self.slam_ransac_threshold,
            'display_scale_factor': self.display_scale_factor,
            'ui_response_timeout_ms': self.ui_response_timeout_ms,
            'config_file_path': self.config_file_path,
            'zone_file_path': self.zone_file_path,
            'log_file_path': self.log_file_path,
            'auto_save_enabled': self.auto_save_enabled,
            'log_rotation_size_mb': self.log_rotation_size_mb,
            'log_retention_days': self.log_retention_days,
            'performance_monitoring_enabled': self.performance_monitoring_enabled,
            'performance_log_interval_seconds': self.performance_log_interval_seconds,
            'memory_usage_warning_threshold_mb': self.memory_usage_warning_threshold_mb
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SystemConfiguration':
        """Create configuration from dictionary."""
        # Convert camera intrinsics
        intrinsics_data = data.get('camera_intrinsics', {})
        camera_intrinsics = CameraIntrinsics(
            fx=intrinsics_data.get('fx', 800.0),
            fy=intrinsics_data.get('fy', 800.0),
            cx=intrinsics_data.get('cx', 320.0),
            cy=intrinsics_data.get('cy', 240.0),
            distortion_coeffs=np.array(intrinsics_data.get('distortion_coeffs', [0, 0, 0, 0, 0]))
        )

        return cls(
            camera_intrinsics=camera_intrinsics,
            yolo_confidence_threshold=data.get('yolo_confidence_threshold', 0.5),
            slam_min_matches=data.get('slam_min_matches', 50),
            slam_recovery_attempts=data.get('slam_recovery_attempts', 5),
            zone_confirmation_frames=data.get('zone_confirmation_frames', 3),
            performance_target_fps=data.get('performance_target_fps', 15.0),
            debug_enabled=data.get('debug_enabled', False),
            log_level=data.get('log_level', 'INFO'),
            slam_max_features=data.get('slam_max_features', 1000),
            slam_lowe_ratio=data.get('slam_lowe_ratio', 0.7),
            slam_ransac_threshold=data.get('slam_ransac_threshold', 1.0),
            display_scale_factor=data.get('display_scale_factor', 1.0),
            ui_response_timeout_ms=data.get('ui_response_timeout_ms', 100.0),
            config_file_path=data.get('config_file_path', 'config/system_config.json'),
            zone_file_path=data.get('zone_file_path', 'config/zones.json'),
            log_file_path=data.get('log_file_path', 'logs/rzms.log'),
            auto_save_enabled=data.get('auto_save_enabled', True),
            log_rotation_size_mb=data.get('log_rotation_size_mb', 10),
            log_retention_days=data.get('log_retention_days', 30),
            performance_monitoring_enabled=data.get('performance_monitoring_enabled', True),
            performance_log_interval_seconds=data.get('performance_log_interval_seconds', 60),
            memory_usage_warning_threshold_mb=data.get('memory_usage_warning_threshold_mb', 500)
        )
