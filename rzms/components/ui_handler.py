"""
User interface handling component.

This module implements the UIHandlerInterface for managing user
interactions with accurate coordinate conversion and drawing mode state management.
"""

import time
import logging
from typing import List, Tuple, Optional, Dict, Any
import cv2

from ..core.interfaces import UIHandlerInterface, ZoneManagerInterface, CoordinateTransformerInterface
from ..core.data_models import CameraPose


class UIHandler(UIHandlerInterface):
    """
    User interface handler for mouse interactions and drawing mode management.
    
    Handles mouse clicks with accurate coordinate conversion, manages drawing mode state,
    and provides preview zone visualization during drawing. Integrates with zone manager
    for polygon creation and maintains UI response times under 100ms.
    """
    
    def __init__(self, zone_manager: ZoneManagerInterface, coordinate_transformer: CoordinateTransformerInterface):
        """
        Initialize UI handler with zone manager and coordinate transformer.
        
        Args:
            zone_manager: Zone manager for polygon creation
            coordinate_transformer: Coordinate transformer for accurate conversions
        """
        self.zone_manager = zone_manager
        self.coordinate_transformer = coordinate_transformer
        self.drawing_mode = False
        self.preview_points: List[Tuple[float, float]] = []
        self.current_camera_pose: Optional[CameraPose] = None
        self.logger = logging.getLogger(__name__)
        
        # Performance tracking for UI response time requirement (13.5)
        self.last_click_time = 0.0
        self.response_times: List[float] = []
        
    def handle_mouse_click(self, display_x: float, display_y: float) -> None:
        """
        Handle mouse click with proper coordinate conversion.
        
        Converts display frame coordinates to processing frame coordinates using
        accurate scaling factors, then integrates with zone manager for polygon creation.
        Maintains UI response time under 100ms as per requirement 13.5.
        
        Args:
            display_x: Mouse x coordinate in display frame
            display_y: Mouse y coordinate in display frame
            
        Requirements: 2.1, 3.1, 3.2, 13.5
        """
        start_time = time.time()
        
        try:
            # Convert display coordinates to processing coordinates with scaling correction
            # Requirement 3.1, 3.2: Apply correct coordinate scaling
            processing_x, processing_y = self.coordinate_transformer.display_to_processing_coords(
                display_x, display_y
            )
            
            self.logger.debug(f"Mouse click: display({display_x:.1f}, {display_y:.1f}) -> "
                            f"processing({processing_x:.1f}, {processing_y:.1f})")
            
            # Only process clicks if in drawing mode
            if self.drawing_mode:
                # Add point to preview for real-time visualization (use processing coords)
                self.preview_points.append((processing_x, processing_y))
                
                # Add point to zone manager (pass display coordinates as expected)
                # Requirement 2.1: Capture click coordinates accurately
                self.zone_manager.add_zone_point(
                    (display_x, display_y),  # Pass display coordinates
                    self.current_camera_pose  # Can be None
                )
                
                self.logger.info(f"Added zone point: display({display_x:.2f}, {display_y:.2f}) -> processing({processing_x:.2f}, {processing_y:.2f})")
            else:
                self.logger.debug("Mouse click ignored: not in drawing mode")
                
        except Exception as e:
            self.logger.error(f"Error handling mouse click: {e}")
            
        finally:
            # Track response time for performance requirement 13.5
            response_time = (time.time() - start_time) * 1000  # Convert to milliseconds
            self.response_times.append(response_time)
            
            # Keep only last 100 measurements for rolling average
            if len(self.response_times) > 100:
                self.response_times = self.response_times[-100:]
                
            # Log warning if response time exceeds 100ms requirement
            if response_time > 100.0:
                self.logger.warning(f"UI response time exceeded 100ms: {response_time:.1f}ms")
    
    def set_drawing_mode(self, enabled: bool) -> None:
        """
        Enable/disable zone drawing mode.
        
        When enabled, mouse clicks will be captured for zone drawing.
        When disabled, mouse clicks are ignored. Manages drawing state
        and coordinates with zone manager.
        
        Args:
            enabled: Whether to enable drawing mode
            
        Requirements: 2.2
        """
        previous_mode = self.drawing_mode
        self.drawing_mode = enabled
        
        if enabled and not previous_mode:
            # Starting new drawing session
            self.preview_points.clear()
            self.zone_manager.start_zone_drawing()
            self.logger.info("Zone drawing mode enabled - UI handler ready for clicks")
            
        elif not enabled and previous_mode:
            # Ending drawing session
            points_cleared = len(self.preview_points)
            self.preview_points.clear()
            self.logger.info(f"Zone drawing mode disabled - cleared {points_cleared} preview points")
            
    def get_preview_zone(self) -> Optional[List[Tuple[float, float]]]:
        """
        Get current zone being drawn for preview display.
        
        Returns the list of points currently being drawn for real-time
        preview visualization. Points are in processing frame coordinates.
        
        Returns:
            List of points for preview or None if not drawing
            
        Requirements: 2.2
        """
        if self.drawing_mode and len(self.preview_points) > 0:
            return self.preview_points.copy()
        return None
    
    def handle_keyboard_input(self, key: int) -> str:
        """
        Handle keyboard input and return action command.
        
        Processes keyboard shortcuts for common UI actions like completing
        zones, canceling drawing, toggling debug mode, etc.
        
        Args:
            key: Keyboard key code (OpenCV key codes)
            
        Returns:
            Action command string
            
        Requirements: 13.5
        """
        start_time = time.time()
        action = "none"
        
        try:
            # Convert key code to action
            if key == ord('c') or key == ord('C'):
                # Complete current zone
                if self.drawing_mode and len(self.preview_points) >= 3:
                    completed_zone = self.zone_manager.complete_zone()
                    if completed_zone:
                        self.preview_points.clear()
                        self.drawing_mode = False
                        action = "zone_completed"
                        self.logger.info(f"Zone completed: {completed_zone.zone_id}")
                    else:
                        action = "zone_completion_failed"
                        self.logger.warning("Failed to complete zone")
                else:
                    action = "insufficient_points"
                    
            elif key == 27:  # ESC key
                # Cancel current drawing
                if self.drawing_mode:
                    # Since cancel_zone_drawing is not in interface, just reset local state
                    self.preview_points.clear()
                    self.drawing_mode = False
                    action = "drawing_cancelled"
                    self.logger.info("Zone drawing cancelled")
                else:
                    action = "escape_pressed"
                    
            elif key == ord('d') or key == ord('D'):
                # Toggle debug mode
                action = "toggle_debug"
                
            elif key == ord('z') or key == ord('Z'):
                # Start zone drawing
                if not self.drawing_mode:
                    self.set_drawing_mode(True)
                    action = "drawing_started"
                else:
                    action = "already_drawing"
                    
            elif key == ord('q') or key == ord('Q'):
                # Quit application
                action = "quit"
                
            else:
                # Unknown key
                action = "unknown_key"
                
        except Exception as e:
            self.logger.error(f"Error handling keyboard input: {e}")
            action = "error"
            
        finally:
            # Track response time for performance requirement 13.5
            response_time = (time.time() - start_time) * 1000
            if response_time > 100.0:
                self.logger.warning(f"Keyboard response time exceeded 100ms: {response_time:.1f}ms")
                
        return action
    
    def update_camera_pose(self, camera_pose: Optional[CameraPose]) -> None:
        """
        Update current camera pose for coordinate transformations.
        
        Args:
            camera_pose: Current camera pose or None if tracking lost
        """
        self.current_camera_pose = camera_pose
        
    def get_drawing_state(self) -> Dict[str, Any]:
        """
        Get current drawing state information.
        
        Returns:
            Dictionary containing drawing mode, point count, and performance stats
        """
        avg_response_time = sum(self.response_times) / len(self.response_times) if self.response_times else 0.0
        
        return {
            "drawing_mode": self.drawing_mode,
            "preview_point_count": len(self.preview_points),
            "has_camera_pose": self.current_camera_pose is not None,
            "avg_response_time_ms": avg_response_time,
            "max_response_time_ms": max(self.response_times) if self.response_times else 0.0
        }
    
    def clear_preview(self) -> None:
        """Clear preview points without affecting zone manager state."""
        self.preview_points.clear()
        
    def get_performance_stats(self) -> Dict[str, float]:
        """
        Get UI performance statistics.
        
        Returns:
            Dictionary with response time statistics
        """
        if not self.response_times:
            return {
                "avg_response_time_ms": 0.0,
                "max_response_time_ms": 0.0,
                "min_response_time_ms": 0.0,
                "samples": 0
            }
            
        return {
            "avg_response_time_ms": sum(self.response_times) / len(self.response_times),
            "max_response_time_ms": max(self.response_times),
            "min_response_time_ms": min(self.response_times),
            "samples": len(self.response_times)
        }