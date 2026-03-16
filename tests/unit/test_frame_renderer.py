"""
Unit tests for FrameRenderer component.

This module provides unit tests for the FrameRenderer class,
testing specific functionality and edge cases for visualization
and debugging overlays.
"""

import pytest
import numpy as np
import cv2
from unittest.mock import Mock, MagicMock

from rzms.components.frame_renderer import FrameRenderer, OverlayConfig
from rzms.core.data_models import (
    SystemState, SLAMResult, DisplayZone, Intrusion, TrackedPerson,
    CameraPose, RedZone, TrackingStatus, Detection
)


class TestFrameRenderer:
    """Unit tests for FrameRenderer component."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.renderer = FrameRenderer()
        self.test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_initialization(self):
        """Test FrameRenderer initialization."""
        renderer = FrameRenderer()
        
        assert isinstance(renderer.overlay_config, OverlayConfig)
        assert renderer.overlay_config.keypoints_enabled is True
        assert renderer.overlay_config.zones_enabled is True
        assert len(renderer.colors) > 0
        assert renderer.max_trajectory_points == 100
    
    def test_render_frame_with_empty_state(self):
        """Test frame rendering with empty system state."""
        system_state = SystemState()
        system_state.current_frame = self.test_frame
        
        rendered_frame = self.renderer.render_frame(self.test_frame, system_state)
        
        assert rendered_frame is not None
        assert rendered_frame.shape == self.test_frame.shape
        assert rendered_frame.dtype == np.uint8
    
    def test_render_frame_with_none_input(self):
        """Test frame rendering with None input."""
        system_state = SystemState()
        
        rendered_frame = self.renderer.render_frame(None, system_state)
        
        assert rendered_frame is None
    
    def test_overlay_toggling(self):
        """Test overlay enable/disable functionality."""
        # Test enabling overlay
        self.renderer.set_overlay_enabled('keypoints', True)
        status = self.renderer.get_overlay_status()
        assert status['keypoints'] is True
        
        # Test disabling overlay
        self.renderer.set_overlay_enabled('keypoints', False)
        status = self.renderer.get_overlay_status()
        assert status['keypoints'] is False
    
    def test_invalid_overlay_name(self):
        """Test handling of invalid overlay names."""
        with pytest.raises(ValueError, match="Unknown overlay"):
            self.renderer.set_overlay_enabled('invalid_overlay', True)
    
    def test_render_detections_empty_list(self):
        """Test detection rendering with empty list."""
        rendered_frame = self.renderer.render_detections(self.test_frame, [])
        
        assert rendered_frame is not None
        assert rendered_frame.shape == self.test_frame.shape
    
    def test_render_detections_with_people(self):
        """Test detection rendering with tracked people."""
        detection = Detection(bbox=(100, 100, 50, 100), confidence=0.8)
        person = TrackedPerson(
            track_id=1,
            detection=detection,
            world_position=(1.0, 2.0, 0.0),
            in_zone=False
        )
        
        rendered_frame = self.renderer.render_detections(self.test_frame, [person])
        
        assert rendered_frame is not None
        assert rendered_frame.shape == self.test_frame.shape
        # Frame should be modified (not identical to input)
        assert not np.array_equal(rendered_frame, self.test_frame)
    
    def test_render_zones_empty_list(self):
        """Test zone rendering with empty lists."""
        rendered_frame = self.renderer.render_zones(self.test_frame, [], [])
        
        assert rendered_frame is not None
        assert rendered_frame.shape == self.test_frame.shape
    
    def test_render_zones_with_data(self):
        """Test zone rendering with zones and intrusions."""
        zone = DisplayZone(
            zone_id="zone_1",
            image_points=[(100, 100), (200, 100), (200, 200), (100, 200)],
            is_complete=True
        )
        
        intrusion = Intrusion(
            person_id=1,
            zone_id="zone_1",
            world_position=(1.0, 2.0, 0.0)
        )
        
        rendered_frame = self.renderer.render_zones(self.test_frame, [zone], [intrusion])
        
        assert rendered_frame is not None
        assert rendered_frame.shape == self.test_frame.shape
    
    def test_render_slam_debug_with_tracking(self):
        """Test SLAM debug rendering with tracking data."""
        # Create mock keypoints
        keypoints = []
        for i in range(5):
            kp = Mock()
            kp.pt = (100 + i * 20, 100 + i * 10)
            keypoints.append(kp)
        
        camera_pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.array([[0], [0], [1]])
        )
        
        slam_result = SLAMResult(
            pose=camera_pose,
            keypoints=keypoints,
            matches=[Mock() for _ in range(3)],
            tracking_status=TrackingStatus.TRACKING
        )
        
        rendered_frame = self.renderer.render_slam_debug(self.test_frame, slam_result)
        
        assert rendered_frame is not None
        assert rendered_frame.shape == self.test_frame.shape
    
    def test_render_slam_debug_with_lost_tracking(self):
        """Test SLAM debug rendering with lost tracking."""
        slam_result = SLAMResult(
            pose=None,
            keypoints=[],
            matches=[],
            tracking_status=TrackingStatus.LOST
        )
        
        rendered_frame = self.renderer.render_slam_debug(self.test_frame, slam_result)
        
        assert rendered_frame is not None
        assert rendered_frame.shape == self.test_frame.shape
    
    def test_trajectory_map_empty_poses(self):
        """Test trajectory map with empty pose list."""
        map_image = self.renderer.render_trajectory_map([], [])
        
        assert map_image is not None
        assert map_image.shape == (800, 800, 3)
        assert map_image.dtype == np.uint8
    
    def test_trajectory_map_with_poses(self):
        """Test trajectory map with camera poses."""
        poses = []
        for i in range(5):
            pose = CameraPose(
                rotation_matrix=np.eye(3),
                translation_vector=np.array([[i], [i], [1]])
            )
            poses.append(pose)
        
        zone = RedZone(
            zone_id="zone_1",
            world_points=[(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)]
        )
        
        map_image = self.renderer.render_trajectory_map(poses, [zone])
        
        assert map_image is not None
        assert map_image.shape == (800, 800, 3)
        assert map_image.dtype == np.uint8
    
    def test_overlay_status_completeness(self):
        """Test that all expected overlays are in status."""
        status = self.renderer.get_overlay_status()
        
        expected_overlays = {
            'keypoints', 'matches', 'pose_axes', 'zones', 'detections',
            'trajectory', 'intrusion_alerts', 'coordinate_debug', 'performance_stats'
        }
        
        assert set(status.keys()) == expected_overlays
        
        # All values should be boolean
        for overlay_name, enabled in status.items():
            assert isinstance(enabled, bool)
    
    def test_error_handling_in_render_frame(self):
        """Test error handling during frame rendering."""
        # Create a system state that might cause issues
        system_state = SystemState()
        system_state.current_frame = self.test_frame
        
        # Add a person with invalid detection data
        invalid_detection = Mock()
        invalid_detection.bbox = None  # This should cause an error
        
        person = TrackedPerson(
            track_id=1,
            detection=invalid_detection
        )
        system_state.tracked_people = [person]
        
        # Should not crash, should handle error gracefully
        rendered_frame = self.renderer.render_frame(self.test_frame, system_state)
        
        assert rendered_frame is not None
        assert rendered_frame.shape == self.test_frame.shape
    
    def test_color_scheme_consistency(self):
        """Test that color scheme is properly defined."""
        colors = self.renderer.colors
        
        required_colors = [
            'keypoints', 'matches', 'pose_x', 'pose_y', 'pose_z',
            'zone_normal', 'zone_intrusion', 'detection_box', 'track_id',
            'trajectory', 'alert_text', 'debug_text'
        ]
        
        for color_name in required_colors:
            assert color_name in colors
            color = colors[color_name]
            assert isinstance(color, tuple)
            assert len(color) == 3
            # All color values should be in valid range
            assert all(0 <= c <= 255 for c in color)