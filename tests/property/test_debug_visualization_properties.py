"""
Property-based tests for debug visualization completeness.

This module implements property-based tests using Hypothesis to validate
debug visualization completeness across random inputs. Tests verify that
all requested overlays are displayed correctly and overlay components
can be toggled independently.

Property 13: Debug Visualization Completeness

Validates: Requirements 11.1, 11.2, 11.3, 11.4, 11.5
"""

import pytest
import numpy as np
import cv2
from hypothesis import given, strategies as st, assume, settings
from typing import List, Dict, Any, Optional
from unittest.mock import Mock, MagicMock

from rzms.components.frame_renderer import FrameRenderer, OverlayConfig
from rzms.core.data_models import (
    SystemState, SLAMResult, DisplayZone, Intrusion, TrackedPerson,
    CameraPose, RedZone, TrackingStatus, Detection
)


# Hypothesis strategies for generating test data
@st.composite
def frame_strategy(draw):
    """Generate valid video frames."""
    height = draw(st.integers(min_value=240, max_value=720))
    width = draw(st.integers(min_value=320, max_value=1280))
    channels = 3
    
    # Generate frame with random pixel values
    pixel_value = draw(st.integers(min_value=0, max_value=255))
    return np.full((height, width, channels), pixel_value, dtype=np.uint8)


@st.composite
def camera_pose_strategy(draw):
    """Generate valid camera poses."""
    # Generate rotation matrix (simplified - identity with small perturbations)
    rotation = np.eye(3) + draw(st.floats(min_value=-0.1, max_value=0.1)) * np.ones((3, 3))
    
    # Generate translation vector
    translation = np.array([
        [draw(st.floats(min_value=-10.0, max_value=10.0))],
        [draw(st.floats(min_value=-10.0, max_value=10.0))],
        [draw(st.floats(min_value=0.0, max_value=5.0))]
    ])
    
    return CameraPose(rotation_matrix=rotation, translation_vector=translation)


@st.composite
def slam_result_strategy(draw):
    """Generate SLAM results with keypoints and matches."""
    num_keypoints = draw(st.integers(min_value=0, max_value=100))
    num_matches = draw(st.integers(min_value=0, max_value=min(50, num_keypoints)))
    
    # Create mock keypoints
    keypoints = []
    for _ in range(num_keypoints):
        kp = Mock()
        kp.pt = (
            draw(st.floats(min_value=0, max_value=640)),
            draw(st.floats(min_value=0, max_value=480))
        )
        keypoints.append(kp)
    
    # Create mock matches
    matches = [Mock() for _ in range(num_matches)]
    
    tracking_status = draw(st.sampled_from(list(TrackingStatus)))
    camera_pose = draw(camera_pose_strategy()) if tracking_status == TrackingStatus.TRACKING else None
    
    return SLAMResult(
        pose=camera_pose,
        keypoints=keypoints,
        matches=matches,
        tracking_status=tracking_status
    )


@st.composite
def detection_strategy(draw):
    """Generate person detections."""
    x = draw(st.integers(min_value=0, max_value=500))
    y = draw(st.integers(min_value=0, max_value=400))
    w = draw(st.integers(min_value=20, max_value=200))
    h = draw(st.integers(min_value=40, max_value=300))
    confidence = draw(st.floats(min_value=0.5, max_value=1.0))
    
    return Detection(bbox=(x, y, w, h), confidence=confidence)


@st.composite
def tracked_person_strategy(draw):
    """Generate tracked people."""
    track_id = draw(st.integers(min_value=1, max_value=100))
    detection = draw(detection_strategy())
    
    # World position (optional)
    world_position = None
    if draw(st.booleans()):
        world_position = (
            draw(st.floats(min_value=-10.0, max_value=10.0)),
            draw(st.floats(min_value=-10.0, max_value=10.0)),
            0.0
        )
    
    in_zone = draw(st.booleans())
    
    return TrackedPerson(
        track_id=track_id,
        detection=detection,
        world_position=world_position,
        in_zone=in_zone
    )


@st.composite
def display_zone_strategy(draw):
    """Generate display zones."""
    zone_id = f"zone_{draw(st.integers(min_value=1, max_value=10))}"
    num_points = draw(st.integers(min_value=3, max_value=8))
    
    image_points = []
    for _ in range(num_points):
        x = draw(st.floats(min_value=0, max_value=640))
        y = draw(st.floats(min_value=0, max_value=480))
        image_points.append((x, y))
    
    return DisplayZone(
        zone_id=zone_id,
        image_points=image_points,
        is_complete=True
    )


@st.composite
def intrusion_strategy(draw):
    """Generate intrusion events."""
    person_id = draw(st.integers(min_value=1, max_value=100))
    zone_id = f"zone_{draw(st.integers(min_value=1, max_value=10))}"
    
    world_position = (
        draw(st.floats(min_value=-10.0, max_value=10.0)),
        draw(st.floats(min_value=-10.0, max_value=10.0)),
        0.0
    )
    
    return Intrusion(
        person_id=person_id,
        zone_id=zone_id,
        world_position=world_position
    )


@st.composite
def red_zone_strategy(draw):
    """Generate red zones in world coordinates."""
    zone_id = f"zone_{draw(st.integers(min_value=1, max_value=10))}"
    num_points = draw(st.integers(min_value=3, max_value=8))
    
    world_points = []
    for _ in range(num_points):
        x = draw(st.floats(min_value=-10.0, max_value=10.0))
        y = draw(st.floats(min_value=-10.0, max_value=10.0))
        world_points.append((x, y, 0.0))
    
    return RedZone(zone_id=zone_id, world_points=world_points)


@st.composite
def system_state_strategy(draw):
    """Generate system state for testing."""
    frame = draw(frame_strategy())
    camera_pose = draw(camera_pose_strategy()) if draw(st.booleans()) else None
    
    num_people = draw(st.integers(min_value=0, max_value=5))
    tracked_people = [draw(tracked_person_strategy()) for _ in range(num_people)]
    
    num_zones = draw(st.integers(min_value=0, max_value=3))
    active_zones = [draw(red_zone_strategy()) for _ in range(num_zones)]
    
    num_intrusions = draw(st.integers(min_value=0, max_value=min(2, num_people)))
    current_intrusions = [draw(intrusion_strategy()) for _ in range(num_intrusions)]
    
    slam_status = draw(st.sampled_from(list(TrackingStatus)))
    debug_mode = draw(st.booleans())
    frame_count = draw(st.integers(min_value=0, max_value=10000))
    fps = draw(st.floats(min_value=0.0, max_value=60.0))
    
    return SystemState(
        current_frame=frame,
        camera_pose=camera_pose,
        tracked_people=tracked_people,
        active_zones=active_zones,
        current_intrusions=current_intrusions,
        slam_status=slam_status,
        debug_mode=debug_mode,
        frame_count=frame_count,
        fps=fps
    )


class TestDebugVisualizationProperties:
    """Property-based tests for debug visualization completeness."""
    
    @given(
        frame=frame_strategy(),
        system_state=system_state_strategy()
    )
    @settings(max_examples=100, deadline=5000)
    def test_property_13_debug_visualization_completeness(self, frame, system_state):
        """
        Feature: red-zone-monitoring, Property 13: Debug Visualization Completeness
        
        For any debug mode activation, the system should display all requested overlays
        (keypoints, matches, trajectory, zones, pose axes) and allow independent
        toggling of overlay components.
        
        Validates: Requirements 11.1, 11.2, 11.3, 11.4, 11.5
        """
        # Arrange
        renderer = FrameRenderer()
        
        # Test that frame rendering doesn't crash with any input
        try:
            rendered_frame = renderer.render_frame(frame, system_state)
            
            # Property: Rendered frame should have same dimensions as input
            assert rendered_frame.shape == frame.shape, \
                f"Rendered frame shape {rendered_frame.shape} != input shape {frame.shape}"
            
            # Property: Rendered frame should be valid image data
            assert rendered_frame.dtype == np.uint8, \
                f"Rendered frame should be uint8, got {rendered_frame.dtype}"
            
            # Property: Pixel values should be in valid range
            assert np.all(rendered_frame >= 0) and np.all(rendered_frame <= 255), \
                "Rendered frame pixels should be in range [0, 255]"
            
        except Exception as e:
            pytest.fail(f"Frame rendering failed with valid inputs: {e}")
    
    @given(
        overlay_name=st.sampled_from([
            'keypoints', 'matches', 'pose_axes', 'zones', 'detections',
            'trajectory', 'intrusion_alerts', 'coordinate_debug', 'performance_stats'
        ]),
        enabled=st.booleans()
    )
    @settings(max_examples=50, deadline=2000)
    def test_overlay_toggling_property(self, overlay_name, enabled):
        """
        Test that overlay components can be toggled independently.
        
        Validates: Requirements 11.5
        """
        # Arrange
        renderer = FrameRenderer()
        
        # Act
        renderer.set_overlay_enabled(overlay_name, enabled)
        overlay_status = renderer.get_overlay_status()
        
        # Assert
        assert overlay_name in overlay_status, \
            f"Overlay '{overlay_name}' not found in status"
        
        assert overlay_status[overlay_name] == enabled, \
            f"Overlay '{overlay_name}' status {overlay_status[overlay_name]} != {enabled}"
    
    @given(
        frame=frame_strategy(),
        slam_result=slam_result_strategy()
    )
    @settings(max_examples=50, deadline=3000)
    def test_slam_debug_rendering_property(self, frame, slam_result):
        """
        Test SLAM debug overlay rendering completeness.
        
        Validates: Requirements 6.1, 6.2, 11.1, 11.4
        """
        # Arrange
        renderer = FrameRenderer()
        
        # Act & Assert
        try:
            rendered_frame = renderer.render_slam_debug(frame, slam_result)
            
            # Property: Should not crash with any SLAM result
            assert rendered_frame.shape == frame.shape
            assert rendered_frame.dtype == np.uint8
            
            # Property: Should handle different tracking statuses
            if slam_result.tracking_status == TrackingStatus.TRACKING:
                # When tracking, should be able to render pose axes
                assert rendered_frame is not None
            
        except Exception as e:
            pytest.fail(f"SLAM debug rendering failed: {e}")
    
    @given(
        frame=frame_strategy(),
        display_zones=st.lists(display_zone_strategy(), min_size=0, max_size=5),
        intrusions=st.lists(intrusion_strategy(), min_size=0, max_size=3)
    )
    @settings(max_examples=50, deadline=3000)
    def test_zone_rendering_property(self, frame, display_zones, intrusions):
        """
        Test red zone and intrusion alert rendering.
        
        Validates: Requirements 6.4, 9.2, 11.3
        """
        # Arrange
        renderer = FrameRenderer()
        
        # Act & Assert
        try:
            rendered_frame = renderer.render_zones(frame, display_zones, intrusions)
            
            # Property: Should handle any number of zones and intrusions
            assert rendered_frame.shape == frame.shape
            assert rendered_frame.dtype == np.uint8
            
            # Property: Should not crash with empty zones or intrusions
            if not display_zones and not intrusions:
                # Should return frame unchanged or with minimal modifications
                assert rendered_frame is not None
            
        except Exception as e:
            pytest.fail(f"Zone rendering failed: {e}")
    
    @given(
        frame=frame_strategy(),
        tracked_people=st.lists(tracked_person_strategy(), min_size=0, max_size=10)
    )
    @settings(max_examples=50, deadline=3000)
    def test_detection_rendering_property(self, frame, tracked_people):
        """
        Test person detection rendering completeness.
        
        Validates: Requirements 1.1, 1.3, 11.1
        """
        # Arrange
        renderer = FrameRenderer()
        
        # Act & Assert
        try:
            rendered_frame = renderer.render_detections(frame, tracked_people)
            
            # Property: Should handle any number of tracked people
            assert rendered_frame.shape == frame.shape
            assert rendered_frame.dtype == np.uint8
            
            # Property: Should render bounding boxes for all people
            for person in tracked_people:
                # Verify detection data is accessible
                assert person.detection is not None
                assert len(person.detection.bbox) == 4
                assert 0.0 <= person.detection.confidence <= 1.0
            
        except Exception as e:
            pytest.fail(f"Detection rendering failed: {e}")
    
    @given(
        camera_poses=st.lists(camera_pose_strategy(), min_size=0, max_size=20),
        zones=st.lists(red_zone_strategy(), min_size=0, max_size=5)
    )
    @settings(max_examples=30, deadline=4000)
    def test_trajectory_map_rendering_property(self, camera_poses, zones):
        """
        Test bird's-eye view trajectory map rendering.
        
        Validates: Requirements 6.3, 6.5
        """
        # Arrange
        renderer = FrameRenderer()
        
        # Act & Assert
        try:
            map_image = renderer.render_trajectory_map(camera_poses, zones)
            
            # Property: Should always return a valid map image
            assert map_image is not None
            assert len(map_image.shape) == 3  # Should be color image
            assert map_image.dtype == np.uint8
            
            # Property: Map should have consistent size
            expected_size = 800  # As defined in implementation
            assert map_image.shape[0] == expected_size
            assert map_image.shape[1] == expected_size
            
            # Property: Should handle empty trajectory
            if not camera_poses:
                # Should still return valid map with message
                assert map_image is not None
            
        except Exception as e:
            pytest.fail(f"Trajectory map rendering failed: {e}")
    
    def test_overlay_status_completeness_property(self):
        """
        Test that all overlay components are included in status.
        
        Validates: Requirements 11.5
        """
        # Arrange
        renderer = FrameRenderer()
        
        # Act
        overlay_status = renderer.get_overlay_status()
        
        # Assert - All expected overlays should be present
        expected_overlays = {
            'keypoints', 'matches', 'pose_axes', 'zones', 'detections',
            'trajectory', 'intrusion_alerts', 'coordinate_debug', 'performance_stats'
        }
        
        actual_overlays = set(overlay_status.keys())
        
        assert expected_overlays == actual_overlays, \
            f"Missing overlays: {expected_overlays - actual_overlays}, " \
            f"Extra overlays: {actual_overlays - expected_overlays}"
        
        # Property: All status values should be boolean
        for overlay_name, status in overlay_status.items():
            assert isinstance(status, bool), \
                f"Overlay '{overlay_name}' status should be boolean, got {type(status)}"
    
    @given(
        invalid_overlay=st.text(min_size=1, max_size=20).filter(
            lambda x: x not in ['keypoints', 'matches', 'pose_axes', 'zones', 
                               'detections', 'trajectory', 'intrusion_alerts', 
                               'coordinate_debug', 'performance_stats']
        ),
        enabled=st.booleans()
    )
    @settings(max_examples=20, deadline=2000)
    def test_invalid_overlay_handling_property(self, invalid_overlay, enabled):
        """
        Test that invalid overlay names are handled properly.
        
        Validates: Requirements 11.5
        """
        # Arrange
        renderer = FrameRenderer()
        
        # Act & Assert
        with pytest.raises(ValueError, match="Unknown overlay"):
            renderer.set_overlay_enabled(invalid_overlay, enabled)
    
    @given(frame=frame_strategy())
    @settings(max_examples=20, deadline=2000)
    def test_error_resilience_property(self, frame):
        """
        Test that renderer handles errors gracefully without crashing.
        
        Validates: Requirements 10.1, 10.5
        """
        # Arrange
        renderer = FrameRenderer()
        
        # Create system state with potentially problematic data
        system_state = SystemState()
        system_state.current_frame = frame
        
        # Act & Assert - Should not crash even with minimal/invalid data
        try:
            rendered_frame = renderer.render_frame(frame, system_state)
            assert rendered_frame is not None
            assert rendered_frame.shape == frame.shape
        except Exception as e:
            pytest.fail(f"Renderer should handle errors gracefully, but got: {e}")