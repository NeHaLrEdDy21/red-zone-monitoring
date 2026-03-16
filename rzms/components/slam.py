"""
SLAM System implementation with ORB-SLAM3 integration.

This module provides a SLAM system that uses ORB-SLAM3 by default for
production-ready Visual SLAM capabilities, with a fallback to a custom
ORB-based implementation if ORB-SLAM3 is not available.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple, Dict, Any
import time

from ..core.interfaces import SLAMInterface
from ..core.data_models import (
    SLAMResult, CameraPose, CameraIntrinsics, TrackingStatus
)
from ..utils.error_handling import get_error_handler, ComponentStatus

# Try to import ORB-SLAM3 implementation
try:
    from .slam_orbslam3 import ORBSLAM3System
    ORBSLAM3_AVAILABLE = True
except ImportError:
    ORBSLAM3_AVAILABLE = False
    logging.warning("ORB-SLAM3 not available, falling back to custom implementation")


class SLAMSystem(SLAMInterface):
    """
    SLAM system with ORB-SLAM3 integration and fallback support.
    
    This implementation provides:
    - ORB-SLAM3 by default for production use
    - Custom ORB implementation as fallback
    - Automatic switching based on availability
    - Consistent interface regardless of backend
    """
    
    def __init__(self, 
                 camera_intrinsics: Optional[CameraIntrinsics] = None,
                 use_orbslam3: bool = True,
                 **kwargs):
        """
        Initialize SLAM system.
        
        Args:
            camera_intrinsics: Camera calibration parameters
            use_orbslam3: Whether to use ORB-SLAM3 (if available)
            **kwargs: Additional arguments passed to the SLAM implementation
        """
        self.camera_intrinsics = camera_intrinsics
        self.use_orbslam3 = use_orbslam3 and ORBSLAM3_AVAILABLE
        
        # Initialize the appropriate SLAM implementation
        if self.use_orbslam3:
            self.logger = logging.getLogger("SLAMSystem")
            self.logger.info("Initializing ORB-SLAM3 system")
            try:
                self._slam_impl = ORBSLAM3System(camera_intrinsics=camera_intrinsics, **kwargs)
            except Exception as e:
                self.logger.warning(f"ORB-SLAM3 initialization failed: {e}, falling back to custom implementation")
                self.use_orbslam3 = False
                self._slam_impl = CustomSLAMSystem(camera_intrinsics=camera_intrinsics, **kwargs)
        else:
            self.logger = logging.getLogger("SLAMSystem")
            if not ORBSLAM3_AVAILABLE:
                self.logger.warning("ORB-SLAM3 not available, using custom implementation")
            else:
                self.logger.info("Using custom SLAM implementation")
            self._slam_impl = CustomSLAMSystem(camera_intrinsics=camera_intrinsics, **kwargs)
    
    def process_frame(self, frame: np.ndarray) -> SLAMResult:
        """Process frame through the active SLAM implementation."""
        return self._slam_impl.process_frame(frame)
    
    def get_camera_pose(self) -> Optional[CameraPose]:
        """Get current camera pose from the active implementation."""
        return self._slam_impl.get_camera_pose()
    
    def reinitialize(self) -> None:
        """Reinitialize the active SLAM implementation."""
        self._slam_impl.reinitialize()
    
    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics) -> None:
        """Set camera intrinsics for the active implementation."""
        self.camera_intrinsics = intrinsics
        self._slam_impl.set_camera_intrinsics(intrinsics)
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics from the active implementation."""
        if hasattr(self._slam_impl, 'get_performance_stats'):
            stats = self._slam_impl.get_performance_stats()
            stats['implementation'] = 'ORB-SLAM3' if self.use_orbslam3 else 'Custom'
            return stats
        return {'implementation': 'ORB-SLAM3' if self.use_orbslam3 else 'Custom'}
    
    def save_map(self, filepath: Optional[str] = None) -> bool:
        """Save map if supported by the implementation."""
        if hasattr(self._slam_impl, 'save_map'):
            return self._slam_impl.save_map(filepath)
        return False
    
    def load_map(self, filepath: str) -> bool:
        """Load map if supported by the implementation."""
        if hasattr(self._slam_impl, 'load_map'):
            return self._slam_impl.load_map(filepath)
        return False
    
    def shutdown(self) -> None:
        """Shutdown the SLAM system."""
        if hasattr(self._slam_impl, 'shutdown'):
            self._slam_impl.shutdown()


class CustomSLAMSystem(SLAMInterface):
    """
    Custom Visual SLAM system with ORB feature detection (fallback implementation).
    
    This implementation provides:
    - ORB feature extraction with 1000+ keypoint capacity
    - KNN feature matching with Lowe ratio test
    - Pose estimation with minimum match thresholds
    - Recovery mechanism for tracking failures
    - Performance monitoring and logging
    """
    
    def __init__(self, 
                 camera_intrinsics: Optional[CameraIntrinsics] = None,
                 max_features: int = 1000,
                 lowe_ratio: float = 0.7,
                 min_matches: int = 50,
                 recovery_attempts: int = 5):
        """
        Initialize SLAM system.
        
        Args:
            camera_intrinsics: Camera calibration parameters
            max_features: Maximum number of ORB features to extract
            lowe_ratio: Lowe ratio test threshold for feature matching
            min_matches: Minimum matches required for pose estimation
            recovery_attempts: Maximum recovery attempts before reinitialization
        """
        self.camera_intrinsics = camera_intrinsics
        self.max_features = max_features
        self.lowe_ratio = lowe_ratio
        self.min_matches = min_matches
        self.recovery_attempts = recovery_attempts
        
        # Initialize error handling
        self.error_handler = get_error_handler()
        self.error_handler.register_component("SLAM", is_critical=True, max_recovery_attempts=3)
        self.error_handler.register_recovery_strategy("SLAM", self._recover_slam)
        
        # Initialize ORB detector with error handling
        try:
            with self.error_handler.handle_component_operation("SLAM", "orb_initialization"):
                self.orb = cv2.ORB_create(nfeatures=self.max_features)
        except Exception as e:
            self.logger.error(f"Failed to initialize ORB detector: {e}")
            raise RuntimeError(f"SLAM initialization failed: {e}")
        
        # Initialize feature matcher
        try:
            with self.error_handler.handle_component_operation("SLAM", "matcher_initialization"):
                self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        except Exception as e:
            self.logger.error(f"Failed to initialize feature matcher: {e}")
            raise RuntimeError(f"SLAM matcher initialization failed: {e}")
        
        # State variables
        self.current_pose: Optional[CameraPose] = None
        self.tracking_status = TrackingStatus.INITIALIZING
        self.previous_frame: Optional[np.ndarray] = None
        self.previous_keypoints: List[cv2.KeyPoint] = []
        self.previous_descriptors: Optional[np.ndarray] = None
        
        # Recovery tracking
        self.recovery_count = 0
        self.last_good_pose: Optional[CameraPose] = None
        
        # Performance tracking
        self.processing_times: List[float] = []
        self.feature_counts: List[int] = []
        self.match_counts: List[int] = []
        
        # Error tracking
        self._consecutive_failures = 0
        self._last_successful_tracking = time.time()
        
        # Logging
        self.logger = logging.getLogger("SLAMSystem")
        
    def process_frame(self, frame: np.ndarray) -> SLAMResult:
        """
        Process a video frame and update camera pose.
        
        Args:
            frame: Input video frame
            
        Returns:
            SLAMResult containing pose estimate and tracking information
        """
        start_time = time.time()
        
        # Check if component is operational
        if not self.error_handler.is_component_operational("SLAM"):
            self.logger.warning("SLAM component not operational, returning empty result")
            return SLAMResult(
                pose=self.last_good_pose,  # Return last known good pose
                keypoints=[],
                matches=[],
                tracking_status=TrackingStatus.LOST,
                num_features=0,
                num_matches=0
            )
        
        try:
            with self.error_handler.handle_component_operation("SLAM", "frame_processing"):
                # Convert to grayscale if needed
                if len(frame.shape) == 3:
                    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray_frame = frame.copy()
                
                # Extract ORB features
                keypoints, descriptors = self.orb.detectAndCompute(gray_frame, None)
                
                # Track feature count
                num_features = len(keypoints) if keypoints else 0
                self.feature_counts.append(num_features)
                
                # Initialize result
                result = SLAMResult(
                    pose=None,
                    keypoints=keypoints if keypoints else [],
                    matches=[],
                    tracking_status=self.tracking_status,
                    num_features=num_features,
                    num_matches=0
                )
                
                # Check if we have enough features
                if num_features < self.min_matches:
                    self.logger.warning(f"Insufficient features detected: {num_features} < {self.min_matches}")
                    self._handle_tracking_failure()
                    result.tracking_status = self.tracking_status
                    return result
                
                # First frame initialization
                if self.tracking_status == TrackingStatus.INITIALIZING:
                    if self._initialize_tracking(gray_frame, keypoints, descriptors):
                        self.tracking_status = TrackingStatus.TRACKING
                        result.tracking_status = TrackingStatus.TRACKING
                        self.logger.info("SLAM tracking initialized successfully")
                    return result
                
                # Match features with previous frame
                if self.previous_descriptors is not None and descriptors is not None:
                    matches = self._match_features(descriptors, self.previous_descriptors)
                    result.matches = matches
                    result.num_matches = len(matches)
                    self.match_counts.append(len(matches))
                    
                    # Estimate pose if we have enough matches
                    if len(matches) >= self.min_matches:
                        pose = self._estimate_pose(keypoints, self.previous_keypoints, matches)
                        if pose is not None:
                            self.current_pose = pose
                            self.last_good_pose = pose
                            result.pose = pose
                            self.tracking_status = TrackingStatus.TRACKING
                            self.recovery_count = 0  # Reset recovery counter
                            self._consecutive_failures = 0  # Reset failure counter
                            self._last_successful_tracking = time.time()
                        else:
                            self._handle_tracking_failure()
                    else:
                        self.logger.warning(f"Insufficient matches: {len(matches)} < {self.min_matches}")
                        self._handle_tracking_failure()
                else:
                    self.logger.warning("No descriptors available for matching")
                    self._handle_tracking_failure()
                
                # Update previous frame data
                self.previous_frame = gray_frame.copy()
                self.previous_keypoints = keypoints if keypoints else []
                self.previous_descriptors = descriptors.copy() if descriptors is not None else None
                
                result.tracking_status = self.tracking_status
                
        except Exception as e:
            self._consecutive_failures += 1
            
            # Report error to error handler
            operational = self.error_handler.report_error("SLAM", e, "frame_processing")
            
            if not operational:
                self.logger.error(f"SLAM component failed, switching to degraded mode")
            
            self._handle_tracking_failure()
            result = SLAMResult(
                pose=self.last_good_pose,  # Return last known good pose
                keypoints=[],
                matches=[],
                tracking_status=self.tracking_status,
                num_features=0,
                num_matches=0
            )
        
        # Track processing time
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        self.processing_times.append(processing_time)
        
        return result
    
    def get_camera_pose(self) -> Optional[CameraPose]:
        """
        Get current camera pose estimate.
        
        Returns:
            Current camera pose or None if tracking is lost
        """
        return self.current_pose
    
    def reinitialize(self) -> None:
        """
        Reinitialize SLAM system after complete tracking failure.
        """
        self.logger.info("Reinitializing SLAM system")
        
        # Reset state
        self.current_pose = None
        self.tracking_status = TrackingStatus.INITIALIZING
        self.previous_frame = None
        self.previous_keypoints = []
        self.previous_descriptors = None
        self.recovery_count = 0
        
        # Clear performance tracking
        self.processing_times = []
        self.feature_counts = []
        self.match_counts = []
    
    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics) -> None:
        """
        Set camera intrinsic parameters.
        
        Args:
            intrinsics: Camera calibration parameters
        """
        self.camera_intrinsics = intrinsics
        self.logger.info("Camera intrinsics updated")
    
    def _initialize_tracking(self, frame: np.ndarray, keypoints: List[cv2.KeyPoint], 
                           descriptors: np.ndarray) -> bool:
        """
        Initialize tracking with first frame.
        
        Args:
            frame: First frame
            keypoints: Detected keypoints
            descriptors: Feature descriptors
            
        Returns:
            True if initialization successful
        """
        if len(keypoints) < self.min_matches:
            return False
        
        # Store first frame data
        self.previous_frame = frame.copy()
        self.previous_keypoints = keypoints
        self.previous_descriptors = descriptors.copy()
        
        # Initialize pose to identity (camera at origin)
        self.current_pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1)),
            timestamp=time.time()
        )
        self.last_good_pose = self.current_pose
        
        return True
    
    def _match_features(self, descriptors1: np.ndarray, 
                       descriptors2: np.ndarray) -> List[cv2.DMatch]:
        """
        Match features between two frames using KNN with Lowe ratio test.
        
        Args:
            descriptors1: Current frame descriptors
            descriptors2: Previous frame descriptors
            
        Returns:
            List of good matches
        """
        if descriptors1 is None or descriptors2 is None:
            return []
        
        try:
            # KNN matching with k=2
            knn_matches = self.matcher.knnMatch(descriptors1, descriptors2, k=2)
            
            # Apply Lowe ratio test
            good_matches = []
            for match_pair in knn_matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < self.lowe_ratio * n.distance:
                        good_matches.append(m)
            
            return good_matches
            
        except Exception as e:
            self.logger.error(f"Error in feature matching: {e}")
            return []
    
    def _estimate_pose(self, keypoints1: List[cv2.KeyPoint], 
                      keypoints2: List[cv2.KeyPoint], 
                      matches: List[cv2.DMatch]) -> Optional[CameraPose]:
        """
        Estimate camera pose from feature matches.
        
        Args:
            keypoints1: Current frame keypoints
            keypoints2: Previous frame keypoints
            matches: Feature matches between frames
            
        Returns:
            Estimated camera pose or None if estimation failed
        """
        if self.camera_intrinsics is None:
            self.logger.warning("Camera intrinsics not set, cannot estimate pose")
            return None
        
        if len(matches) < self.min_matches:
            return None
        
        try:
            # Extract matched points
            pts1 = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            pts2 = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            
            # Camera matrix
            camera_matrix = self.camera_intrinsics.to_matrix()
            
            # Find essential matrix
            essential_matrix, mask = cv2.findEssentialMat(
                pts1, pts2, camera_matrix, 
                method=cv2.RANSAC, 
                prob=0.999, 
                threshold=1.0
            )
            
            if essential_matrix is None:
                return None
            
            # Recover pose from essential matrix
            _, R, t, mask = cv2.recoverPose(essential_matrix, pts1, pts2, camera_matrix)
            
            # Validate pose
            if R is None or t is None:
                return None
            
            # Create pose relative to previous pose
            if self.current_pose is not None:
                # Compose with previous pose
                new_R = R @ self.current_pose.rotation_matrix
                new_t = self.current_pose.translation_vector + self.current_pose.rotation_matrix @ t
            else:
                new_R = R
                new_t = t.reshape(3, 1)
            
            return CameraPose(
                rotation_matrix=new_R,
                translation_vector=new_t,
                timestamp=time.time()
            )
            
        except Exception as e:
            self.logger.error(f"Error in pose estimation: {e}")
            return None
    
    def _handle_tracking_failure(self) -> None:
        """
        Handle tracking failure with recovery mechanism.
        """
        self.recovery_count += 1
        
        if self.recovery_count <= self.recovery_attempts:
            self.tracking_status = TrackingStatus.RECOVERING
            self.logger.warning(f"Tracking failure, attempting recovery {self.recovery_count}/{self.recovery_attempts}")
        else:
            self.tracking_status = TrackingStatus.LOST
            self.logger.error("Tracking lost, reinitialize required")
            
            # Auto-reinitialize after complete failure
            if self.recovery_count > self.recovery_attempts + 5:
                self.reinitialize()
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """
        Get performance statistics.
        
        Returns:
            Dictionary containing performance metrics
        """
        if not self.processing_times:
            return {}
        
        return {
            'avg_processing_time_ms': np.mean(self.processing_times[-100:]),  # Last 100 frames
            'max_processing_time_ms': np.max(self.processing_times[-100:]),
            'avg_features': np.mean(self.feature_counts[-100:]) if self.feature_counts else 0,
            'avg_matches': np.mean(self.match_counts[-100:]) if self.match_counts else 0,
            'tracking_status': self.tracking_status.value,
            'recovery_count': self.recovery_count,
            'total_frames_processed': len(self.processing_times),
            'consecutive_failures': self._consecutive_failures,
            'last_successful_tracking': self._last_successful_tracking
        }
    
    def _recover_slam(self) -> bool:
        """
        Attempt to recover SLAM system from failure.
        
        Returns:
            True if recovery successful, False otherwise
        """
        try:
            self.logger.info("Attempting SLAM recovery...")
            
            # Reset ORB detector
            self.orb = cv2.ORB_create(nfeatures=self.max_features)
            
            # Reset matcher
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            
            # Reset tracking state
            self.tracking_status = TrackingStatus.INITIALIZING
            self.previous_frame = None
            self.previous_keypoints = []
            self.previous_descriptors = None
            self.recovery_count = 0
            
            # Clear recent performance data but keep some history
            if len(self.processing_times) > 50:
                self.processing_times = self.processing_times[-25:]
            if len(self.feature_counts) > 50:
                self.feature_counts = self.feature_counts[-25:]
            if len(self.match_counts) > 50:
                self.match_counts = self.match_counts[-25:]
            
            self.logger.info("SLAM recovery successful")
            return True
            
        except Exception as e:
            self.logger.error(f"SLAM recovery failed: {e}")
            return False