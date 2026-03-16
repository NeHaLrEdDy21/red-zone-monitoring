"""
ORB-SLAM3 integration for robust Visual SLAM.

This module provides a wrapper around ORB-SLAM3 for production-ready
SLAM capabilities including mapping, loop closure, and relocalization.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple, Dict, Any
import time
import os
from pathlib import Path

try:
    import orbslam3
except ImportError:
    orbslam3 = None
    logging.warning("ORB-SLAM3 not available. Install orbslam3-python package.")

from ..core.interfaces import SLAMInterface
from ..core.data_models import (
    SLAMResult, CameraPose, CameraIntrinsics, TrackingStatus
)
from ..utils.error_handling import get_error_handler, ComponentStatus


class ORBSLAM3System(SLAMInterface):
    """
    ORB-SLAM3 wrapper providing robust Visual SLAM capabilities.
    
    Features:
    - Monocular, stereo, and RGB-D support
    - Loop closure detection and correction
    - Map persistence and loading
    - Relocalization after tracking loss
    - Real-time performance optimization
    """
    
    def __init__(self, 
                 camera_intrinsics: Optional[CameraIntrinsics] = None,
                 vocabulary_path: str = "config/ORBvoc.txt",
                 settings_path: str = "config/monocular.yaml",
                 sensor_type: str = "MONOCULAR",
                 use_viewer: bool = False,
                 save_map: bool = True,
                 map_file: str = "slam_map.bin"):
        """
        Initialize ORB-SLAM3 system.
        
        Args:
            camera_intrinsics: Camera calibration parameters
            vocabulary_path: Path to ORB vocabulary file
            settings_path: Path to ORB-SLAM3 settings file
            sensor_type: MONOCULAR, STEREO, or RGBD
            use_viewer: Enable ORB-SLAM3 viewer
            save_map: Save map for persistence
            map_file: Path to save/load map file
        """
        if orbslam3 is None:
            raise RuntimeError("ORB-SLAM3 not available. Install orbslam3-python package.")
        
        self.camera_intrinsics = camera_intrinsics
        self.vocabulary_path = vocabulary_path
        self.settings_path = settings_path
        self.sensor_type = sensor_type
        self.use_viewer = use_viewer
        self.save_map = save_map
        self.map_file = map_file
        
        # Initialize error handling
        self.error_handler = get_error_handler()
        self.error_handler.register_component("ORB_SLAM3", is_critical=True, max_recovery_attempts=3)
        self.error_handler.register_recovery_strategy("ORB_SLAM3", self._recover_slam)
        
        # State variables
        self.slam_system: Optional[orbslam3.System] = None
        self.current_pose: Optional[CameraPose] = None
        self.tracking_status = TrackingStatus.INITIALIZING
        self.is_initialized = False
        
        # Performance tracking
        self.processing_times: List[float] = []
        self.frame_count = 0
        self.last_keyframe_count = 0
        self.last_map_points_count = 0
        
        # Logging
        self.logger = logging.getLogger("ORBSLAM3System")
        
        # Initialize ORB-SLAM3
        self._initialize_slam()
    
    def _initialize_slam(self) -> None:
        """Initialize ORB-SLAM3 system."""
        try:
            with self.error_handler.handle_component_operation("ORB_SLAM3", "initialization"):
                # Create config files if they don't exist
                self._create_config_files()
                
                # Initialize ORB-SLAM3 system
                self.slam_system = orbslam3.System(
                    self.vocabulary_path,
                    self.settings_path,
                    getattr(orbslam3.Sensor, self.sensor_type),
                    self.use_viewer
                )
                
                # Load existing map if available
                if self.save_map and os.path.exists(self.map_file):
                    try:
                        self.slam_system.load_map(self.map_file)
                        self.logger.info(f"Loaded existing map from {self.map_file}")
                    except Exception as e:
                        self.logger.warning(f"Failed to load map: {e}")
                
                self.is_initialized = True
                self.logger.info("ORB-SLAM3 system initialized successfully")
                
        except Exception as e:
            self.logger.error(f"Failed to initialize ORB-SLAM3: {e}")
            raise RuntimeError(f"ORB-SLAM3 initialization failed: {e}")
    
    def _create_config_files(self) -> None:
        """Create ORB-SLAM3 configuration files if they don't exist."""
        # Create config directory
        config_dir = Path("config")
        config_dir.mkdir(exist_ok=True)
        
        # Create settings file if it doesn't exist
        if not os.path.exists(self.settings_path):
            self._create_settings_file()
        
        # Check vocabulary file
        if not os.path.exists(self.vocabulary_path):
            self.logger.warning(f"Vocabulary file not found: {self.vocabulary_path}")
            self.logger.info("Download ORBvoc.txt from ORB-SLAM3 repository")
    
    def _create_settings_file(self) -> None:
        """Create default ORB-SLAM3 settings file."""
        if self.camera_intrinsics is None:
            # Default camera parameters (should be calibrated for your camera)
            fx, fy = 525.0, 525.0
            cx, cy = 319.5, 239.5
            distortion = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        else:
            fx, fy = self.camera_intrinsics.fx, self.camera_intrinsics.fy
            cx, cy = self.camera_intrinsics.cx, self.camera_intrinsics.cy
            distortion = self.camera_intrinsics.distortion_coeffs
        
        # Extract individual distortion coefficients
        k1 = distortion[0] if len(distortion) > 0 else 0.0
        k2 = distortion[1] if len(distortion) > 1 else 0.0
        p1 = distortion[2] if len(distortion) > 2 else 0.0
        p2 = distortion[3] if len(distortion) > 3 else 0.0
        
        settings_content = f"""# ORB-SLAM3 Settings for Monocular Camera

# Camera Parameters
Camera.fx: {fx}
Camera.fy: {fy}
Camera.cx: {cx}
Camera.cy: {cy}

Camera.k1: {k1}
Camera.k2: {k2}
Camera.p1: {p1}
Camera.p2: {p2}

Camera.width: 640
Camera.height: 480

# Camera frames per second
Camera.fps: 30.0

# Color order of the images (0: BGR, 1: RGB)
Camera.RGB: 1

# ORB Parameters
ORBextractor.nFeatures: 1000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

# Viewer Parameters
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3
Viewer.ViewpointX: 0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500
"""
        
        with open(self.settings_path, 'w') as f:
            f.write(settings_content)
        
        self.logger.info(f"Created ORB-SLAM3 settings file: {self.settings_path}")
    
    def process_frame(self, frame: np.ndarray) -> SLAMResult:
        """
        Process frame through ORB-SLAM3.
        
        Args:
            frame: Input video frame
            
        Returns:
            SLAMResult with pose and tracking information
        """
        start_time = time.time()
        
        if not self.is_initialized or self.slam_system is None:
            return SLAMResult(
                pose=None,
                keypoints=[],
                matches=[],
                tracking_status=TrackingStatus.LOST,
                num_features=0,
                num_matches=0
            )
        
        try:
            with self.error_handler.handle_component_operation("ORB_SLAM3", "frame_processing"):
                # Convert to RGB if needed (ORB-SLAM3 expects RGB)
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                else:
                    rgb_frame = frame
                
                # Get current timestamp
                timestamp = time.time()
                
                # Track frame in ORB-SLAM3
                pose_matrix = self.slam_system.process_image_mono(rgb_frame, timestamp)
                
                # Update frame count
                self.frame_count += 1
                
                # Convert ORB-SLAM3 pose to our format
                if pose_matrix is not None and not np.allclose(pose_matrix, np.eye(4)):
                    # Extract rotation and translation from 4x4 transformation matrix
                    R = pose_matrix[:3, :3]
                    t = pose_matrix[:3, 3].reshape(3, 1)
                    
                    self.current_pose = CameraPose(
                        rotation_matrix=R,
                        translation_vector=t,
                        timestamp=timestamp
                    )
                    self.tracking_status = TrackingStatus.TRACKING
                else:
                    # No pose available - tracking lost or initializing
                    if self.frame_count < 10:
                        self.tracking_status = TrackingStatus.INITIALIZING
                    else:
                        self.tracking_status = TrackingStatus.LOST
                
                # Get tracking state from ORB-SLAM3
                slam_state = self.slam_system.get_tracking_state()
                self._update_tracking_status(slam_state)
                
                # Get map statistics
                num_keyframes = self.slam_system.get_num_keyframes()
                num_map_points = self.slam_system.get_num_map_points()
                
                # Create result
                result = SLAMResult(
                    pose=self.current_pose,
                    keypoints=[],  # ORB-SLAM3 doesn't expose keypoints directly
                    matches=[],    # ORB-SLAM3 doesn't expose matches directly
                    tracking_status=self.tracking_status,
                    num_features=num_map_points,  # Use map points as feature count
                    num_matches=num_keyframes     # Use keyframes as match indicator
                )
                
                # Update performance stats
                self.last_keyframe_count = num_keyframes
                self.last_map_points_count = num_map_points
                
        except Exception as e:
            self.logger.error(f"Error processing frame in ORB-SLAM3: {e}")
            
            # Report error to error handler
            operational = self.error_handler.report_error("ORB_SLAM3", e, "frame_processing")
            
            if not operational:
                self.tracking_status = TrackingStatus.LOST
            
            result = SLAMResult(
                pose=self.current_pose,  # Return last known pose
                keypoints=[],
                matches=[],
                tracking_status=self.tracking_status,
                num_features=0,
                num_matches=0
            )
        
        # Track processing time
        processing_time = (time.time() - start_time) * 1000
        self.processing_times.append(processing_time)
        
        return result
    
    def _update_tracking_status(self, slam_state: int) -> None:
        """Update tracking status based on ORB-SLAM3 state."""
        # ORB-SLAM3 tracking states (approximate mapping)
        if slam_state == 0:  # NO_IMAGES_YET
            self.tracking_status = TrackingStatus.INITIALIZING
        elif slam_state == 1:  # NOT_INITIALIZED
            self.tracking_status = TrackingStatus.INITIALIZING
        elif slam_state == 2:  # OK
            self.tracking_status = TrackingStatus.TRACKING
        elif slam_state == 3:  # LOST
            self.tracking_status = TrackingStatus.LOST
        else:
            self.tracking_status = TrackingStatus.RECOVERING
    
    def get_camera_pose(self) -> Optional[CameraPose]:
        """Get current camera pose."""
        return self.current_pose
    
    def reinitialize(self) -> None:
        """Reinitialize ORB-SLAM3 system."""
        self.logger.info("Reinitializing ORB-SLAM3 system")
        
        try:
            if self.slam_system is not None:
                # Reset ORB-SLAM3
                self.slam_system.reset()
                
            # Reset state
            self.current_pose = None
            self.tracking_status = TrackingStatus.INITIALIZING
            self.frame_count = 0
            
            # Clear performance tracking
            self.processing_times = []
            
            self.logger.info("ORB-SLAM3 reinitialization complete")
            
        except Exception as e:
            self.logger.error(f"Error during ORB-SLAM3 reinitialization: {e}")
    
    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics) -> None:
        """Set camera intrinsic parameters."""
        self.camera_intrinsics = intrinsics
        self.logger.info("Camera intrinsics updated")
        
        # Recreate settings file with new intrinsics
        self._create_settings_file()
    
    def save_map(self, filepath: Optional[str] = None) -> bool:
        """
        Save current map to file.
        
        Args:
            filepath: Path to save map file (uses default if None)
            
        Returns:
            True if save successful
        """
        if not self.slam_system:
            return False
        
        save_path = filepath or self.map_file
        
        try:
            self.slam_system.save_map(save_path)
            self.logger.info(f"Map saved to {save_path}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to save map: {e}")
            return False
    
    def load_map(self, filepath: str) -> bool:
        """
        Load map from file.
        
        Args:
            filepath: Path to map file
            
        Returns:
            True if load successful
        """
        if not self.slam_system:
            return False
        
        try:
            self.slam_system.load_map(filepath)
            self.logger.info(f"Map loaded from {filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load map: {e}")
            return False
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        if not self.processing_times:
            return {}
        
        return {
            'avg_processing_time_ms': np.mean(self.processing_times[-100:]),
            'max_processing_time_ms': np.max(self.processing_times[-100:]),
            'tracking_status': self.tracking_status.value,
            'total_frames_processed': self.frame_count,
            'num_keyframes': self.last_keyframe_count,
            'num_map_points': self.last_map_points_count,
            'is_initialized': self.is_initialized
        }
    
    def _recover_slam(self) -> bool:
        """Attempt to recover ORB-SLAM3 system."""
        try:
            self.logger.info("Attempting ORB-SLAM3 recovery...")
            
            # Try to reset the system
            if self.slam_system:
                self.slam_system.reset()
            
            # Reset state
            self.tracking_status = TrackingStatus.INITIALIZING
            self.frame_count = 0
            
            self.logger.info("ORB-SLAM3 recovery successful")
            return True
            
        except Exception as e:
            self.logger.error(f"ORB-SLAM3 recovery failed: {e}")
            return False
    
    def shutdown(self) -> None:
        """Shutdown ORB-SLAM3 system and save map."""
        if self.slam_system:
            try:
                # Save map before shutdown
                if self.save_map:
                    self.save_map()
                
                # Shutdown ORB-SLAM3
                self.slam_system.shutdown()
                self.logger.info("ORB-SLAM3 system shutdown complete")
                
            except Exception as e:
                self.logger.error(f"Error during ORB-SLAM3 shutdown: {e}")
    
    def __del__(self):
        """Cleanup on destruction."""
        try:
            self.shutdown()
        except:
            pass  # Ignore errors during cleanup