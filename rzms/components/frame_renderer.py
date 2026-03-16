"""
Frame rendering and visualization component for the Red Zone Monitoring System.

This module provides comprehensive visualization capabilities including SLAM debugging,
red zone overlays, person detection visualization, and trajectory mapping. Supports
toggleable overlay components for flexible debugging and monitoring.

Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 11.1, 11.2, 11.3, 11.4, 11.5
"""

import cv2
import numpy as np
import time
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass

from ..core.interfaces import FrameRendererInterface
from ..core.data_models import (
    SystemState, SLAMResult, DisplayZone, Intrusion, TrackedPerson,
    CameraPose, RedZone, TrackingStatus
)


@dataclass
class OverlayConfig:
    """Configuration for overlay rendering."""
    keypoints_enabled: bool = True
    matches_enabled: bool = True
    pose_axes_enabled: bool = True
    zones_enabled: bool = True
    detections_enabled: bool = True
    trajectory_enabled: bool = True
    intrusion_alerts_enabled: bool = True
    coordinate_debug_enabled: bool = False
    performance_stats_enabled: bool = False


class FrameRenderer(FrameRendererInterface):
    """
    Frame rendering implementation with comprehensive visualization overlays.
    
    This class provides debug overlay system for keypoints, matches, trajectory,
    red zone projection and display, pose axes visualization, and toggleable
    overlay components for comprehensive debugging and monitoring.
    
    Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 11.1, 11.2, 11.3, 11.4, 11.5
    """
    
    def __init__(self):
        """Initialize frame renderer with default overlay configuration."""
        self.overlay_config = OverlayConfig()
        
        # Color scheme for consistent visualization
        self.colors = {
            'keypoints': (0, 255, 0),      # Green
            'matches': (255, 255, 0),      # Cyan
            'pose_x': (0, 0, 255),         # Red (X-axis)
            'pose_y': (0, 255, 0),         # Green (Y-axis)
            'pose_z': (255, 0, 0),         # Blue (Z-axis)
            'zone_normal': (0, 255, 255),  # Yellow
            'zone_intrusion': (0, 0, 255), # Red
            'detection_box': (255, 0, 255), # Magenta
            'track_id': (255, 255, 255),   # White
            'trajectory': (128, 128, 255), # Light purple
            'alert_text': (0, 0, 255),     # Red
            'debug_text': (255, 255, 255), # White
        }
        
        # Trajectory history for bird's-eye view
        self.trajectory_history: List[CameraPose] = []
        self.max_trajectory_points = 100
        
        # Performance tracking
        self.render_times: List[float] = []
        self.max_render_time_samples = 30
    
    def render_frame(self, frame: np.ndarray, system_state: SystemState) -> np.ndarray:
        """
        Render frame with all enabled overlays.
        
        Combines all visualization components based on current overlay configuration
        and system state. Provides comprehensive visual debugging and monitoring.
        
        Args:
            frame: Input video frame
            system_state: Current system state with all component data
            
        Returns:
            Frame with rendered overlays
            
        Requirements: 6.1, 6.4, 11.1, 11.4
        """
        if frame is None or frame.size == 0:
            return frame
        
        start_time = time.time()
        rendered_frame = frame.copy()
        
        try:
            # Render person detections and tracking
            if self.overlay_config.detections_enabled and system_state.tracked_people:
                rendered_frame = self.render_detections(rendered_frame, system_state.tracked_people)
            
            # Render red zones and intrusion alerts
            if self.overlay_config.zones_enabled:
                # Use display zones from system state (already projected to current camera view)
                display_zones = getattr(system_state, 'display_zones', [])
                if display_zones:
                    rendered_frame = self.render_zones(
                        rendered_frame, display_zones, system_state.current_intrusions
                    )
            
            # Render SLAM debug information
            if system_state.camera_pose and hasattr(system_state, 'slam_result'):
                rendered_frame = self.render_slam_debug(rendered_frame, system_state.slam_result)
            
            # Render performance statistics
            if self.overlay_config.performance_stats_enabled:
                rendered_frame = self._render_performance_stats(rendered_frame, system_state)
            
            # Render system status
            rendered_frame = self._render_system_status(rendered_frame, system_state)
            
        except Exception as e:
            # Graceful error handling - render error message but don't crash
            cv2.putText(rendered_frame, f"Render Error: {str(e)[:50]}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['alert_text'], 2)
        
        # Track rendering performance
        render_time = time.time() - start_time
        self._update_render_performance(render_time)
        
        return rendered_frame
    
    def render_slam_debug(self, frame: np.ndarray, slam_result: SLAMResult) -> np.ndarray:
        """
        Render SLAM debugging overlays (keypoints, matches, pose axes).
        
        Displays detected keypoints, feature matches between frames, and camera
        pose axes for comprehensive SLAM debugging and verification.
        
        Args:
            frame: Input video frame
            slam_result: SLAM processing result with keypoints and matches
            
        Returns:
            Frame with SLAM debug overlays
            
        Requirements: 6.1, 6.2, 11.1, 11.4
        """
        if frame is None or slam_result is None:
            return frame
        
        rendered_frame = frame.copy()
        
        try:
            # Render keypoints
            if self.overlay_config.keypoints_enabled and slam_result.keypoints:
                rendered_frame = self._render_keypoints(rendered_frame, slam_result.keypoints)
            
            # Render feature matches (would need previous frame keypoints in real implementation)
            if self.overlay_config.matches_enabled and slam_result.matches:
                rendered_frame = self._render_matches(rendered_frame, slam_result.matches)
            
            # Render pose axes
            if self.overlay_config.pose_axes_enabled and slam_result.pose:
                rendered_frame = self._render_pose_axes(rendered_frame, slam_result.pose)
            
            # Render SLAM status
            rendered_frame = self._render_slam_status(rendered_frame, slam_result)
            
        except Exception as e:
            cv2.putText(rendered_frame, f"SLAM Render Error: {str(e)[:40]}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['alert_text'], 1)
        
        return rendered_frame
    
    def render_zones(self, frame: np.ndarray, display_zones: List[DisplayZone], 
                    intrusions: List[Intrusion]) -> np.ndarray:
        """
        Render red zones and intrusion alerts.
        
        Displays red zone boundaries projected to current camera view and
        highlights zones with active intrusions using different colors.
        
        Args:
            frame: Input video frame
            display_zones: Zones projected to current camera view
            intrusions: Current intrusion events
            
        Returns:
            Frame with zone overlays and alerts
            
        Requirements: 6.4, 9.2, 11.3
        """
        if frame is None:
            return frame
        
        rendered_frame = frame.copy()
        
        try:
            # Get zones with intrusions for highlighting
            intrusion_zone_ids = {intrusion.zone_id for intrusion in intrusions}
            
            # Render each zone
            for zone in display_zones:
                if not zone.is_complete or len(zone.image_points) < 3:
                    continue
                
                # Choose color based on intrusion status
                color = (self.colors['zone_intrusion'] if zone.zone_id in intrusion_zone_ids 
                        else self.colors['zone_normal'])
                
                # Convert points to integer coordinates
                points = np.array([(int(x), int(y)) for x, y in zone.image_points], dtype=np.int32)
                
                # Draw zone polygon
                cv2.polylines(rendered_frame, [points], True, color, 2)
                
                # Fill zone with semi-transparent overlay
                overlay = rendered_frame.copy()
                cv2.fillPoly(overlay, [points], color)
                cv2.addWeighted(rendered_frame, 0.8, overlay, 0.2, 0, rendered_frame)
                
                # Add zone label
                if len(points) > 0:
                    label_pos = tuple(points[0])
                    cv2.putText(rendered_frame, f"Zone {zone.zone_id}", 
                               label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Render intrusion alerts
            if self.overlay_config.intrusion_alerts_enabled and intrusions:
                rendered_frame = self._render_intrusion_alerts(rendered_frame, intrusions)
            
        except Exception as e:
            cv2.putText(rendered_frame, f"Zone Render Error: {str(e)[:40]}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['alert_text'], 1)
        
        return rendered_frame
    
    def render_detections(self, frame: np.ndarray, tracked_people: List[TrackedPerson]) -> np.ndarray:
        """
        Render person detections and tracking information.
        
        Displays bounding boxes around detected people with track IDs,
        confidence scores, and world position information.
        
        Args:
            frame: Input video frame
            tracked_people: List of tracked people with bounding boxes
            
        Returns:
            Frame with detection overlays
            
        Requirements: 1.1, 1.3, 11.1
        """
        if frame is None or not tracked_people:
            return frame
        
        rendered_frame = frame.copy()
        
        try:
            for person in tracked_people:
                detection = person.detection
                x, y, w, h = detection.bbox
                
                # Draw bounding box
                cv2.rectangle(rendered_frame, (x, y), (x + w, y + h), 
                             self.colors['detection_box'], 2)
                
                # Draw center point
                center_x, center_y = detection.center_point
                cv2.circle(rendered_frame, (int(center_x), int(center_y)), 3, 
                          self.colors['detection_box'], -1)
                
                # Draw bottom center (ground projection point)
                bottom_x, bottom_y = detection.bottom_center
                cv2.circle(rendered_frame, (int(bottom_x), int(bottom_y)), 5, 
                          self.colors['pose_z'], -1)
                
                # Add track ID and confidence
                label = f"ID:{person.track_id} ({detection.confidence:.2f})"
                cv2.putText(rendered_frame, label, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['track_id'], 1)
                
                # Add world position if available
                if person.world_position:
                    world_x, world_y, world_z = person.world_position
                    pos_label = f"({world_x:.1f}, {world_y:.1f})"
                    cv2.putText(rendered_frame, pos_label, (x, y + h + 15), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors['debug_text'], 1)
                
                # Highlight if person is in zone
                if person.in_zone:
                    cv2.rectangle(rendered_frame, (x - 2, y - 2), (x + w + 2, y + h + 2), 
                                 self.colors['zone_intrusion'], 3)
            
        except Exception as e:
            cv2.putText(rendered_frame, f"Detection Render Error: {str(e)[:40]}", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['alert_text'], 1)
        
        return rendered_frame
    
    def render_trajectory_map(self, camera_poses: List[CameraPose], 
                            zones: List[RedZone]) -> np.ndarray:
        """
        Render bird's-eye view trajectory map.
        
        Creates a top-down view showing camera trajectory and red zones
        in world coordinates for spatial understanding and debugging.
        
        Args:
            camera_poses: History of camera poses
            zones: Red zones in world coordinates
            
        Returns:
            Bird's-eye view map image
            
        Requirements: 6.3, 6.5
        """
        # Create map canvas
        map_size = 800
        map_canvas = np.zeros((map_size, map_size, 3), dtype=np.uint8)
        
        try:
            if not camera_poses:
                cv2.putText(map_canvas, "No trajectory data", (map_size//2 - 100, map_size//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, self.colors['debug_text'], 2)
                return map_canvas
            
            # Calculate bounds for scaling
            positions = [pose.translation_vector.flatten() for pose in camera_poses]
            if positions:
                x_coords = [pos[0] for pos in positions]
                y_coords = [pos[1] for pos in positions]
                
                # Add zone points to bounds calculation
                for zone in zones:
                    for point in zone.world_points:
                        x_coords.append(point[0])
                        y_coords.append(point[1])
                
                if x_coords and y_coords:
                    min_x, max_x = min(x_coords), max(x_coords)
                    min_y, max_y = min(y_coords), max(y_coords)
                    
                    # Add padding
                    padding = max(max_x - min_x, max_y - min_y) * 0.1
                    min_x -= padding
                    max_x += padding
                    min_y -= padding
                    max_y += padding
                    
                    # Scale factor
                    scale_x = (map_size - 40) / (max_x - min_x) if max_x != min_x else 1
                    scale_y = (map_size - 40) / (max_y - min_y) if max_y != min_y else 1
                    scale = min(scale_x, scale_y)
                    
                    # Draw coordinate axes
                    self._draw_map_axes(map_canvas, min_x, min_y, scale)
                    
                    # Draw red zones
                    for zone in zones:
                        self._draw_zone_on_map(map_canvas, zone, min_x, min_y, scale)
                    
                    # Draw trajectory
                    self._draw_trajectory_on_map(map_canvas, camera_poses, min_x, min_y, scale)
            
        except Exception as e:
            cv2.putText(map_canvas, f"Map Error: {str(e)[:30]}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['alert_text'], 2)
        
        return map_canvas
    
    def set_overlay_enabled(self, overlay_name: str, enabled: bool) -> None:
        """
        Toggle individual overlay components.
        
        Allows independent control of visualization components for
        flexible debugging and monitoring configuration.
        
        Args:
            overlay_name: Name of overlay component
            enabled: Whether to enable the overlay
            
        Requirements: 11.5
        """
        overlay_map = {
            'keypoints': 'keypoints_enabled',
            'matches': 'matches_enabled',
            'pose_axes': 'pose_axes_enabled',
            'zones': 'zones_enabled',
            'detections': 'detections_enabled',
            'trajectory': 'trajectory_enabled',
            'intrusion_alerts': 'intrusion_alerts_enabled',
            'coordinate_debug': 'coordinate_debug_enabled',
            'performance_stats': 'performance_stats_enabled'
        }
        
        if overlay_name in overlay_map:
            setattr(self.overlay_config, overlay_map[overlay_name], enabled)
        else:
            raise ValueError(f"Unknown overlay: {overlay_name}")
    
    def get_overlay_status(self) -> Dict[str, bool]:
        """
        Get status of all overlay components.
        
        Returns current enabled/disabled status of all visualization
        components for UI display and configuration management.
        
        Returns:
            Dictionary mapping overlay names to enabled status
            
        Requirements: 11.5
        """
        return {
            'keypoints': self.overlay_config.keypoints_enabled,
            'matches': self.overlay_config.matches_enabled,
            'pose_axes': self.overlay_config.pose_axes_enabled,
            'zones': self.overlay_config.zones_enabled,
            'detections': self.overlay_config.detections_enabled,
            'trajectory': self.overlay_config.trajectory_enabled,
            'intrusion_alerts': self.overlay_config.intrusion_alerts_enabled,
            'coordinate_debug': self.overlay_config.coordinate_debug_enabled,
            'performance_stats': self.overlay_config.performance_stats_enabled
        }
    
    # Private helper methods
    
    def _render_keypoints(self, frame: np.ndarray, keypoints: List[Any]) -> np.ndarray:
        """Render SLAM keypoints on frame."""
        for kp in keypoints:
            if hasattr(kp, 'pt'):  # cv2.KeyPoint object
                x, y = int(kp.pt[0]), int(kp.pt[1])
                cv2.circle(frame, (x, y), 2, self.colors['keypoints'], -1)
        return frame
    
    def _render_matches(self, frame: np.ndarray, matches: List[Any]) -> np.ndarray:
        """Render feature matches (simplified - would need previous frame in real implementation)."""
        # In real implementation, this would draw lines between matched keypoints
        # For now, just show match count
        if matches:
            cv2.putText(frame, f"Matches: {len(matches)}", (10, frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['matches'], 1)
        return frame
    
    def _render_pose_axes(self, frame: np.ndarray, camera_pose: CameraPose) -> np.ndarray:
        """Render camera pose axes on frame."""
        try:
            # Project 3D axes to image coordinates (simplified implementation)
            # In real implementation, would use camera intrinsics for proper projection
            center = (frame.shape[1] // 2, frame.shape[0] // 2)
            axis_length = 50
            
            # X-axis (red)
            cv2.arrowedLine(frame, center, 
                           (center[0] + axis_length, center[1]), 
                           self.colors['pose_x'], 3)
            cv2.putText(frame, 'X', (center[0] + axis_length + 5, center[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['pose_x'], 2)
            
            # Y-axis (green)
            cv2.arrowedLine(frame, center, 
                           (center[0], center[1] - axis_length), 
                           self.colors['pose_y'], 3)
            cv2.putText(frame, 'Y', (center[0], center[1] - axis_length - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['pose_y'], 2)
            
            # Z-axis (blue) - pointing into screen
            cv2.circle(frame, center, 5, self.colors['pose_z'], -1)
            cv2.putText(frame, 'Z', (center[0] + 10, center[1] + 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['pose_z'], 2)
            
        except Exception as e:
            pass  # Fail silently for pose rendering errors
        
        return frame
    
    def _render_slam_status(self, frame: np.ndarray, slam_result: SLAMResult) -> np.ndarray:
        """Render SLAM tracking status."""
        status_text = f"SLAM: {slam_result.tracking_status.value}"
        color = (self.colors['keypoints'] if slam_result.tracking_status == TrackingStatus.TRACKING 
                else self.colors['alert_text'])
        
        cv2.putText(frame, status_text, (10, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Show feature count
        feature_text = f"Features: {slam_result.num_features}"
        cv2.putText(frame, feature_text, (10, 170), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['debug_text'], 1)
        
        return frame
    
    def _render_intrusion_alerts(self, frame: np.ndarray, intrusions: List[Intrusion]) -> np.ndarray:
        """Render intrusion alert messages."""
        if not intrusions:
            return frame
        
        alert_text = f"INTRUSION ALERT! {len(intrusions)} person(s) in red zone(s)"
        text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        
        # Draw background rectangle
        cv2.rectangle(frame, (10, 10), (text_size[0] + 20, text_size[1] + 20), 
                     self.colors['alert_text'], -1)
        
        # Draw alert text
        cv2.putText(frame, alert_text, (15, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return frame
    
    def _render_performance_stats(self, frame: np.ndarray, system_state: SystemState) -> np.ndarray:
        """Render performance statistics."""
        y_offset = frame.shape[0] - 100
        
        # FPS
        cv2.putText(frame, f"FPS: {system_state.fps:.1f}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['debug_text'], 1)
        
        # Frame count
        cv2.putText(frame, f"Frames: {system_state.frame_count}", (10, y_offset + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['debug_text'], 1)
        
        # Render time
        if self.render_times:
            avg_render_time = sum(self.render_times) / len(self.render_times)
            cv2.putText(frame, f"Render: {avg_render_time*1000:.1f}ms", (10, y_offset + 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['debug_text'], 1)
        
        return frame
    
    def _render_system_status(self, frame: np.ndarray, system_state: SystemState) -> np.ndarray:
        """Render overall system status."""
        status_text = f"People: {len(system_state.tracked_people)} | Zones: {len(system_state.active_zones)}"
        cv2.putText(frame, status_text, (frame.shape[1] - 300, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['debug_text'], 1)
        
        return frame
    
    def _convert_zones_to_display(self, zones: List[RedZone], 
                                 camera_pose: Optional[CameraPose]) -> List[DisplayZone]:
        """Convert world coordinate zones to display zones (simplified)."""
        # In real implementation, this would use coordinate transformer
        display_zones = []
        for zone in zones:
            # Simplified conversion - just use first few points
            image_points = [(100 + i*50, 100 + i*30) for i in range(min(4, len(zone.world_points)))]
            display_zones.append(DisplayZone(
                zone_id=zone.zone_id,
                image_points=image_points,
                is_complete=True
            ))
        return display_zones
    
    def _draw_map_axes(self, canvas: np.ndarray, min_x: float, min_y: float, scale: float) -> None:
        """Draw coordinate axes on trajectory map."""
        # Draw X and Y axes
        cv2.line(canvas, (20, canvas.shape[0] - 20), (100, canvas.shape[0] - 20), 
                self.colors['pose_x'], 2)
        cv2.line(canvas, (20, canvas.shape[0] - 20), (20, canvas.shape[0] - 100), 
                self.colors['pose_y'], 2)
        
        cv2.putText(canvas, 'X', (105, canvas.shape[0] - 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['pose_x'], 1)
        cv2.putText(canvas, 'Y', (25, canvas.shape[0] - 105), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['pose_y'], 1)
    
    def _draw_zone_on_map(self, canvas: np.ndarray, zone: RedZone, 
                         min_x: float, min_y: float, scale: float) -> None:
        """Draw red zone on trajectory map."""
        if len(zone.world_points) < 3:
            return
        
        points = []
        for world_point in zone.world_points:
            map_x = int((world_point[0] - min_x) * scale + 20)
            map_y = int(canvas.shape[0] - 20 - (world_point[1] - min_y) * scale)
            points.append((map_x, map_y))
        
        if points:
            points_array = np.array(points, dtype=np.int32)
            cv2.polylines(canvas, [points_array], True, self.colors['zone_normal'], 2)
            cv2.fillPoly(canvas, [points_array], (*self.colors['zone_normal'], 50))
    
    def _draw_trajectory_on_map(self, canvas: np.ndarray, poses: List[CameraPose], 
                               min_x: float, min_y: float, scale: float) -> None:
        """Draw camera trajectory on map."""
        trajectory_points = []
        
        for pose in poses:
            pos = pose.translation_vector.flatten()
            map_x = int((pos[0] - min_x) * scale + 20)
            map_y = int(canvas.shape[0] - 20 - (pos[1] - min_y) * scale)
            trajectory_points.append((map_x, map_y))
        
        # Draw trajectory line
        if len(trajectory_points) > 1:
            for i in range(1, len(trajectory_points)):
                cv2.line(canvas, trajectory_points[i-1], trajectory_points[i], 
                        self.colors['trajectory'], 2)
        
        # Draw current position
        if trajectory_points:
            cv2.circle(canvas, trajectory_points[-1], 5, self.colors['pose_z'], -1)
    
    def _update_render_performance(self, render_time: float) -> None:
        """Update rendering performance metrics."""
        self.render_times.append(render_time)
        if len(self.render_times) > self.max_render_time_samples:
            self.render_times = self.render_times[-self.max_render_time_samples:]