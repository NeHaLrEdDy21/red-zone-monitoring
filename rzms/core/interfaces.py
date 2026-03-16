"""
Abstract interfaces for all major components in the Red Zone Monitoring System.

This module defines the contracts that each component must implement,
ensuring clear separation of concerns and enabling independent development
and testing of components.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Any, Dict
import numpy as np

from .data_models import (
    Detection, CameraPose, RedZone, TrackedPerson, Intrusion,
    SLAMResult, DisplayZone, CameraIntrinsics
)


class DetectorInterface(ABC):
    """
    Abstract interface for person detection components.
    
    Implementations should provide YOLO-based person detection with
    configurable confidence thresholds and real-time performance.
    """
    
    @abstractmethod
    def detect_people(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect people in the given frame.
        
        Args:
            frame: Input video frame as numpy array
            
        Returns:
            List of Detection objects with bounding boxes and confidence scores
            
        Requirements: 1.1, 1.2, 1.4
        """
        pass
    
    @abstractmethod
    def set_confidence_threshold(self, threshold: float) -> None:
        """
        Configure detection confidence threshold.
        
        Args:
            threshold: Minimum confidence score (0.0 to 1.0)
            
        Requirements: 1.1
        """
        pass
    
    @abstractmethod
    def get_performance_stats(self) -> dict:
        """
        Get performance statistics for monitoring.
        
        Returns:
            Dictionary with timing and throughput metrics
            
        Requirements: 1.5, 13.2
        """
        pass


class SLAMInterface(ABC):
    """
    Abstract interface for SLAM (Simultaneous Localization and Mapping) components.
    
    Implementations should provide robust camera pose estimation using
    Visual SLAM/Visual Odometry with enhanced feature matching.
    """
    
    @abstractmethod
    def process_frame(self, frame: np.ndarray) -> SLAMResult:
        """
        Process frame and update camera pose estimation.
        
        Args:
            frame: Input video frame as numpy array
            
        Returns:
            SLAMResult containing pose estimate and tracking status
            
        Requirements: 5.1, 5.2, 5.3
        """
        pass
    
    @abstractmethod
    def get_camera_pose(self) -> Optional[CameraPose]:
        """
        Get current camera pose in world coordinates.
        
        Returns:
            Current camera pose or None if tracking is lost
            
        Requirements: 5.4
        """
        pass
    
    @abstractmethod
    def reinitialize(self) -> None:
        """
        Reinitialize SLAM after tracking failure.
        
        Requirements: 5.4, 10.1
        """
        pass
    
    @abstractmethod
    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics) -> None:
        """
        Set camera calibration parameters.
        
        Args:
            intrinsics: Camera intrinsic parameters
            
        Requirements: 14.1
        """
        pass


class TrackerInterface(ABC):
    """
    Abstract interface for person tracking components.
    
    Implementations should provide multi-object tracking with ID assignment
    and track maintenance across frames.
    """
    
    @abstractmethod
    def update_tracks(self, detections: List[Detection]) -> List[TrackedPerson]:
        """
        Update person tracks with new detections.
        
        Args:
            detections: List of person detections from current frame
            
        Returns:
            List of updated TrackedPerson objects
            
        Requirements: 1.3
        """
        pass
    
    @abstractmethod
    def get_active_tracks(self) -> List[TrackedPerson]:
        """
        Get all currently active person tracks.
        
        Returns:
            List of active TrackedPerson objects
            
        Requirements: 1.3
        """
        pass
    
    @abstractmethod
    def remove_stale_tracks(self, max_age_seconds: float) -> None:
        """
        Remove tracks that haven't been updated recently.
        
        Args:
            max_age_seconds: Maximum age before track removal
        """
        pass


class CoordinateTransformerInterface(ABC):
    """
    Abstract interface for coordinate transformation components.
    
    Implementations should handle all coordinate system conversions with
    mathematical precision and proper error handling.
    """
    
    @abstractmethod
    def set_display_scale(self, original_size: Tuple[int, int], 
                         display_size: Tuple[int, int]) -> None:
        """
        Update scaling factors for display frame conversion.
        
        Args:
            original_size: Original processing frame size (width, height)
            display_size: Display frame size (width, height)
            
        Requirements: 3.1, 3.2
        """
        pass
    
    @abstractmethod
    def display_to_processing_coords(self, x: float, y: float) -> Tuple[float, float]:
        """
        Convert display frame coordinates to processing frame coordinates.
        
        Args:
            x: Display frame x coordinate
            y: Display frame y coordinate
            
        Returns:
            Processing frame coordinates (x, y)
            
        Requirements: 3.1, 3.2, 3.4
        """
        pass
    
    @abstractmethod
    def image_to_world_coords(self, image_point: Tuple[float, float],
                             camera_pose: CameraPose, z_plane: float = 0.0) -> Tuple[float, float, float]:
        """
        Project image coordinates to world coordinates on specified z-plane.
        
        Args:
            image_point: Image coordinates (x, y)
            camera_pose: Current camera pose
            z_plane: Z-plane for projection (default: ground plane at 0.0)
            
        Returns:
            World coordinates (x, y, z)
            
        Requirements: 4.1, 4.2, 7.1, 7.2, 8.2
        """
        pass
    
    @abstractmethod
    def world_to_image_coords(self, world_point: Tuple[float, float, float],
                             camera_pose: CameraPose) -> Tuple[float, float]:
        """
        Project world coordinates to image coordinates.
        
        Args:
            world_point: World coordinates (x, y, z)
            camera_pose: Current camera pose
            
        Returns:
            Image coordinates (x, y)
            
        Requirements: 4.3, 4.4, 7.1, 7.2
        """
        pass
    
    @abstractmethod
    def validate_transformation_matrices(self, camera_pose: CameraPose) -> bool:
        """
        Validate transformation matrices for mathematical correctness.
        
        Args:
            camera_pose: Camera pose to validate
            
        Returns:
            True if matrices are valid, False otherwise
            
        Requirements: 7.5
        """
        pass


class ZoneManagerInterface(ABC):
    """
    Abstract interface for red zone management components.
    
    Implementations should handle zone creation, storage, and coordinate conversion
    with persistent storage capabilities.
    """
    
    @abstractmethod
    def start_zone_drawing(self) -> None:
        """
        Begin interactive zone drawing mode.
        
        Requirements: 2.1, 2.2
        """
        pass
    
    @abstractmethod
    def add_zone_point(self, display_coords: Tuple[float, float],
                      camera_pose: CameraPose) -> None:
        """
        Add point to current zone being drawn.
        
        Args:
            display_coords: Click coordinates in display frame
            camera_pose: Current camera pose for coordinate conversion
            
        Requirements: 2.1, 4.1, 4.2
        """
        pass
    
    @abstractmethod
    def complete_zone(self) -> Optional[RedZone]:
        """
        Complete current zone and store in world coordinates.
        
        Returns:
            Completed RedZone object or None if insufficient points
            
        Requirements: 2.3, 4.1, 4.5, 15.1
        """
        pass
    
    @abstractmethod
    def get_zones_for_display(self, camera_pose: CameraPose) -> List[DisplayZone]:
        """
        Get zones projected to current camera view for display.
        
        Args:
            camera_pose: Current camera pose for projection
            
        Returns:
            List of DisplayZone objects for rendering
            
        Requirements: 4.3, 4.4
        """
        pass
    
    @abstractmethod
    def load_zones(self, file_path: str) -> bool:
        """
        Load zones from persistent storage.
        
        Args:
            file_path: Path to zone storage file
            
        Returns:
            True if successful, False otherwise
            
        Requirements: 15.4
        """
        pass
    
    @abstractmethod
    def save_zones(self, file_path: str) -> bool:
        """
        Save zones to persistent storage.
        
        Args:
            file_path: Path to zone storage file
            
        Returns:
            True if successful, False otherwise
            
        Requirements: 15.1
        """
        pass
    
    @abstractmethod
    def get_all_zones(self) -> List[RedZone]:
        """
        Get all stored zones.
        
        Returns:
            List of all RedZone objects
        """
        pass


class ZoneMonitorInterface(ABC):
    """
    Abstract interface for zone monitoring and intrusion detection components.
    
    Implementations should provide real-time intrusion detection with
    world coordinate comparison and alert management.
    """
    
    @abstractmethod
    def check_intrusions(self, tracked_people: List[TrackedPerson],
                        zones: List[RedZone]) -> List[Intrusion]:
        """
        Check if any people are in red zones.
        
        Args:
            tracked_people: List of currently tracked people
            zones: List of active red zones
            
        Returns:
            List of new intrusion events
            
        Requirements: 9.1, 9.3, 9.4
        """
        pass
    
    @abstractmethod
    def is_point_in_zone(self, point: Tuple[float, float, float],
                        zone: RedZone) -> bool:
        """
        Test if world coordinate point is inside zone polygon.
        
        Args:
            point: World coordinates (x, y, z)
            zone: Red zone to test against
            
        Returns:
            True if point is inside zone, False otherwise
            
        Requirements: 9.1
        """
        pass
    
    @abstractmethod
    def update_intrusion_states(self, intrusions: List[Intrusion]) -> None:
        """
        Update intrusion state tracking and confirmation.
        
        Args:
            intrusions: Current intrusion events
            
        Requirements: 9.2, 9.5
        """
        pass
    
    @abstractmethod
    def get_active_intrusions(self) -> List[Intrusion]:
        """
        Get currently active intrusion events.
        
        Returns:
            List of active intrusions
            
        Requirements: 9.3
        """
        pass


class UIHandlerInterface(ABC):
    """
    Abstract interface for user interface handling components.
    
    Implementations should manage user interactions with accurate
    coordinate conversion and drawing mode state management.
    """
    
    @abstractmethod
    def handle_mouse_click(self, display_x: float, display_y: float) -> None:
        """
        Handle mouse click with proper coordinate conversion.
        
        Args:
            display_x: Mouse x coordinate in display frame
            display_y: Mouse y coordinate in display frame
            
        Requirements: 2.1, 3.1, 3.2
        """
        pass
    
    @abstractmethod
    def set_drawing_mode(self, enabled: bool) -> None:
        """
        Enable/disable zone drawing mode.
        
        Args:
            enabled: Whether to enable drawing mode
            
        Requirements: 2.2
        """
        pass
    
    @abstractmethod
    def get_preview_zone(self) -> Optional[List[Tuple[float, float]]]:
        """
        Get current zone being drawn for preview display.
        
        Returns:
            List of points for preview or None if not drawing
            
        Requirements: 2.2
        """
        pass
    
    @abstractmethod
    def handle_keyboard_input(self, key: int) -> str:
        """
        Handle keyboard input and return action command.
        
        Args:
            key: Keyboard key code
            
        Returns:
            Action command string
            
        Requirements: 13.5
        """
        pass


class FrameRendererInterface(ABC):
    """
    Interface for frame rendering and visualization components.
    
    This interface defines methods for rendering debug overlays, zone visualizations,
    and diagnostic information on video frames. Supports toggleable overlay components
    for comprehensive debugging and monitoring.
    
    Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 11.1, 11.2, 11.3, 11.4, 11.5
    """
    
    @abstractmethod
    def render_frame(self, frame: np.ndarray, system_state: 'SystemState') -> np.ndarray:
        """
        Render frame with all enabled overlays.
        
        Args:
            frame: Input video frame
            system_state: Current system state with all component data
            
        Returns:
            Frame with rendered overlays
            
        Requirements: 6.1, 6.4, 11.1, 11.4
        """
        pass
    
    @abstractmethod
    def render_slam_debug(self, frame: np.ndarray, slam_result: 'SLAMResult') -> np.ndarray:
        """
        Render SLAM debugging overlays (keypoints, matches, pose axes).
        
        Args:
            frame: Input video frame
            slam_result: SLAM processing result with keypoints and matches
            
        Returns:
            Frame with SLAM debug overlays
            
        Requirements: 6.1, 6.2, 11.1, 11.4
        """
        pass
    
    @abstractmethod
    def render_zones(self, frame: np.ndarray, display_zones: List['DisplayZone'], 
                    intrusions: List['Intrusion']) -> np.ndarray:
        """
        Render red zones and intrusion alerts.
        
        Args:
            frame: Input video frame
            display_zones: Zones projected to current camera view
            intrusions: Current intrusion events
            
        Returns:
            Frame with zone overlays and alerts
            
        Requirements: 6.4, 9.2, 11.3
        """
        pass
    
    @abstractmethod
    def render_detections(self, frame: np.ndarray, tracked_people: List['TrackedPerson']) -> np.ndarray:
        """
        Render person detections and tracking information.
        
        Args:
            frame: Input video frame
            tracked_people: List of tracked people with bounding boxes
            
        Returns:
            Frame with detection overlays
            
        Requirements: 1.1, 1.3, 11.1
        """
        pass
    
    @abstractmethod
    def render_trajectory_map(self, camera_poses: List['CameraPose'], 
                            zones: List['RedZone']) -> np.ndarray:
        """
        Render bird's-eye view trajectory map.
        
        Args:
            camera_poses: History of camera poses
            zones: Red zones in world coordinates
            
        Returns:
            Bird's-eye view map image
            
        Requirements: 6.3, 6.5
        """
        pass
    
    @abstractmethod
    def set_overlay_enabled(self, overlay_name: str, enabled: bool) -> None:
        """
        Toggle individual overlay components.
        
        Args:
            overlay_name: Name of overlay component
            enabled: Whether to enable the overlay
            
        Requirements: 11.5
        """
        pass
    
    @abstractmethod
    def get_overlay_status(self) -> Dict[str, bool]:
        """
        Get status of all overlay components.
        
        Returns:
            Dictionary mapping overlay names to enabled status
            
        Requirements: 11.5
        """
        pass