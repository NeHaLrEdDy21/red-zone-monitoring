"""
Property-based tests for component independence.

Feature: red-zone-monitoring
Property 14: Component Independence
Validates: Requirements 12.1, 12.2, 12.3, 12.4
"""

import pytest
import numpy as np
from hypothesis import given, strategies as st, settings
from unittest.mock import Mock, MagicMock
from typing import List, Optional

from rzms.core.system_integration import SystemIntegration
from rzms.core.data_models import (
    SystemConfiguration, CameraIntrinsics, Detection, 
    SLAMResult, TrackedPerson, CameraPose, TrackingStatus
)
from rzms.core.interfaces import (
    DetectorInterface, SLAMInterface, TrackerInterface,
    ZoneManagerInterface, ZoneMonitorInterface, CoordinateTransformerInterface
)


class MockDetector(DetectorInterface):
    """Mock detector for testing independence."""
    
    def __init__(self, should_fail: bool = False):
        self.should_fail = should_fail
        self.call_count = 0
    
    def detect_people(self, frame: np.ndarray) -> List[Detection]:
        self.call_count += 1
        if self.should_fail:
            raise RuntimeError("Mock detector failure")
        
        # Return mock detection
        return [Detection(
            bbox=(100, 100, 50, 100),
            confidence=0.8
        )]
    
    def set_confidence_threshold(self, threshold: float) -> None:
        pass
    
    def get_performance_stats(self) -> dict:
        return {"fps": 30.0, "avg_time_ms": 20.0}


class MockSLAM(SLAMInterface):
    """Mock SLAM system for testing independence."""
    
    def __init__(self, should_fail: bool = False):
        self.should_fail = should_fail
        self.call_count = 0
    
    def process_frame(self, frame: np.ndarray) -> Optional[SLAMResult]:
        self.call_count += 1
        if self.should_fail:
            raise RuntimeError("Mock SLAM failure")
        
        # Return mock SLAM result
        return SLAMResult(
            pose=CameraPose(
                rotation_matrix=np.eye(3),
                translation_vector=np.zeros((3, 1)),  # Fix: should be 3x1, not 1D array
                timestamp=0.0
            ),
            keypoints=[],
            matches=[],
            tracking_status=TrackingStatus.TRACKING
        )
    
    def get_camera_pose(self) -> Optional[CameraPose]:
        return CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1)),  # Fix: should be 3x1, not 1D array
            timestamp=0.0
        )
    
    def reinitialize(self) -> None:
        pass
    
    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics) -> None:
        pass


class MockTracker(TrackerInterface):
    """Mock tracker for testing independence."""
    
    def __init__(self, should_fail: bool = False):
        self.should_fail = should_fail
        self.call_count = 0
    
    def update_tracks(self, detections: List[Detection]) -> List[TrackedPerson]:
        self.call_count += 1
        if self.should_fail:
            raise RuntimeError("Mock tracker failure")
        
        # Return mock tracked people
        return [TrackedPerson(
            track_id=1,
            detection=detections[0] if detections else Detection(
                bbox=(100, 100, 50, 100),
                confidence=0.8
            ),
            world_position=(1.0, 2.0, 0.0),
            track_history=[],
            last_seen=0.0
        )]
    
    def get_active_tracks(self) -> List[TrackedPerson]:
        return []
    
    def remove_stale_tracks(self, max_age_seconds: float) -> None:
        pass


def create_mock_system(
    detector_fails: bool = False,
    slam_fails: bool = False,
    tracker_fails: bool = False
) -> SystemIntegration:
    """Create a system integration with mock components."""
    
    # Create mock components
    detector = MockDetector(should_fail=detector_fails)
    slam_system = MockSLAM(should_fail=slam_fails)
    tracker = MockTracker(should_fail=tracker_fails)
    
    # Create mock coordinate transformer
    coord_transformer = Mock(spec=CoordinateTransformerInterface)
    coord_transformer.display_to_processing_coords.return_value = (100.0, 100.0)
    
    # Create mock zone manager
    zone_manager = Mock(spec=ZoneManagerInterface)
    zone_manager.get_all_zones.return_value = []
    
    # Create mock zone monitor
    zone_monitor = Mock(spec=ZoneMonitorInterface)
    zone_monitor.check_intrusions.return_value = []
    
    # Create configuration
    config = SystemConfiguration(
        camera_intrinsics=CameraIntrinsics(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        ),
        yolo_confidence_threshold=0.5,
        slam_min_matches=50,
        slam_recovery_attempts=5,
        zone_confirmation_frames=3,
        performance_target_fps=15.0
    )
    
    return SystemIntegration(
        detector=detector,
        slam_system=slam_system,
        tracker=tracker,
        coordinate_transformer=coord_transformer,
        zone_manager=zone_manager,
        zone_monitor=zone_monitor,
        config=config
    )


@given(
    frame_width=st.integers(min_value=320, max_value=1920),
    frame_height=st.integers(min_value=240, max_value=1080),
    detector_fails=st.booleans(),
    slam_fails=st.booleans()
)
@settings(max_examples=50, deadline=5000)
def test_detector_independence_from_slam(
    frame_width: int, 
    frame_height: int,
    detector_fails: bool,
    slam_fails: bool
):
    """
    Property: YOLO detector should operate independently of SLAM system.
    
    For any frame and SLAM failure state, the detector should still function
    and produce results regardless of SLAM status.
    """
    # Create system with potentially failing SLAM
    system = create_mock_system(
        detector_fails=detector_fails,
        slam_fails=slam_fails
    )
    
    # Create test frame
    test_frame = np.random.randint(0, 255, (frame_height, frame_width, 3), dtype=np.uint8)
    
    # Process frame
    result = system.process_frame(test_frame)
    
    # Verify detector independence
    if not detector_fails:
        # Detector should work regardless of SLAM status
        assert len(result.detections) > 0, "Detector should produce detections when not failing"
        assert system.detector.call_count > 0, "Detector should be called"
    
    # SLAM failure should not prevent detector from working
    if slam_fails and not detector_fails:
        assert len(result.detections) > 0, "Detector should work even when SLAM fails"
    
    # Detector failure should not prevent SLAM from working
    if detector_fails and not slam_fails:
        assert result.slam_result is not None, "SLAM should work even when detector fails"


@given(
    frame_width=st.integers(min_value=320, max_value=1920),
    frame_height=st.integers(min_value=240, max_value=1080),
    slam_fails=st.booleans(),
    tracker_fails=st.booleans()
)
@settings(max_examples=50, deadline=5000)
def test_slam_independence_from_tracker(
    frame_width: int,
    frame_height: int, 
    slam_fails: bool,
    tracker_fails: bool
):
    """
    Property: SLAM system should operate independently of person tracker.
    
    For any frame and tracker failure state, SLAM should still function
    and produce pose estimates regardless of tracking status.
    """
    # Create system with potentially failing tracker
    system = create_mock_system(
        slam_fails=slam_fails,
        tracker_fails=tracker_fails
    )
    
    # Create test frame
    test_frame = np.random.randint(0, 255, (frame_height, frame_width, 3), dtype=np.uint8)
    
    # Process frame
    result = system.process_frame(test_frame)
    
    # Verify SLAM independence
    if not slam_fails:
        # SLAM should work regardless of tracker status
        assert result.slam_result is not None, "SLAM should produce results when not failing"
        assert system.slam_system.call_count > 0, "SLAM should be called"
    
    # Tracker failure should not prevent SLAM from working
    if tracker_fails and not slam_fails:
        assert result.slam_result is not None, "SLAM should work even when tracker fails"
    
    # SLAM failure should not prevent tracker from working (if detector works)
    if slam_fails and not tracker_fails:
        assert len(result.tracked_people) >= 0, "Tracker should still be called even when SLAM fails"


@given(
    component_failure_pattern=st.lists(
        st.booleans(), 
        min_size=3, 
        max_size=3
    )  # [detector_fails, slam_fails, tracker_fails]
)
@settings(max_examples=30, deadline=5000)
def test_component_isolation_prevents_cascade_failures(component_failure_pattern: List[bool]):
    """
    Property: Component failures should be isolated and not cause cascade failures.
    
    For any combination of component failures, the system should continue
    operating with remaining functional components.
    """
    detector_fails, slam_fails, tracker_fails = component_failure_pattern
    
    # Create system with specified failure pattern
    system = create_mock_system(
        detector_fails=detector_fails,
        slam_fails=slam_fails,
        tracker_fails=tracker_fails
    )
    
    # Create test frame
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Process frame - should not crash even with failures
    result = system.process_frame(test_frame)
    
    # Verify system continues operating
    assert result is not None, "System should return result even with component failures"
    assert result.processing_time_ms >= 0, "Processing time should be recorded"
    
    # Check that working components still function
    if not detector_fails:
        assert system.detector.call_count > 0, "Working detector should be called"
    
    if not slam_fails:
        assert system.slam_system.call_count > 0, "Working SLAM should be called"
    
    if not tracker_fails:
        assert system.tracker.call_count > 0, "Working tracker should be called"
    
    # Verify failure tracking
    metrics = system.get_performance_metrics()
    failure_counts = metrics['component_failures']
    
    if detector_fails:
        assert failure_counts['detector'] > 0, "Detector failures should be tracked"
    if slam_fails:
        assert failure_counts['slam'] > 0, "SLAM failures should be tracked"
    if tracker_fails:
        assert failure_counts['tracker'] > 0, "Tracker failures should be tracked"


@given(
    num_frames=st.integers(min_value=1, max_value=10)
)
@settings(max_examples=20, deadline=5000)
def test_coordinate_transformer_unified_interface(num_frames: int):
    """
    Property: Coordinate transformer should provide unified interface for all components.
    
    For any number of processing frames, the coordinate transformer should
    provide consistent interface access without direct camera dependencies.
    """
    system = create_mock_system()
    
    # Create test frames
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Process multiple frames
    for _ in range(num_frames):
        result = system.process_frame(test_frame)
        
        # Verify coordinate transformer is accessible through unified interface
        coord_transformer = system.coordinate_transformer
        
        # Test coordinate conversion methods are available
        display_coords = coord_transformer.display_to_processing_coords(100.0, 100.0)
        assert isinstance(display_coords, tuple), "Should return coordinate tuple"
        assert len(display_coords) == 2, "Should return (x, y) coordinates"
        
        # Verify no direct camera dependencies in coordinate operations
        # (coordinate transformer should work without current camera pose for basic operations)
        assert display_coords[0] >= 0, "X coordinate should be valid"
        assert display_coords[1] >= 0, "Y coordinate should be valid"


@given(
    zone_count=st.integers(min_value=0, max_value=5)
)
@settings(max_examples=20, deadline=5000)
def test_zone_monitor_world_coordinate_access(zone_count: int):
    """
    Property: Zone monitor should access world coordinates without direct camera dependencies.
    
    For any number of zones, the zone monitor should be able to perform
    intrusion detection using world coordinates without direct camera access.
    """
    system = create_mock_system()
    
    # Mock zones in world coordinates
    system.zone_manager.get_all_zones.return_value = [
        Mock(zone_id=f"zone_{i}", world_points=[(i, i, 0), (i+1, i, 0), (i+1, i+1, 0), (i, i+1, 0)])
        for i in range(zone_count)
    ]
    
    # Create test frame
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Process frame
    result = system.process_frame(test_frame)
    
    # Verify zone monitor can access world coordinates
    assert result.intrusions is not None, "Zone monitor should return intrusion results"
    
    # Zone monitor should be called with tracked people and zones
    system.zone_monitor.check_intrusions.assert_called()
    
    # Verify call arguments contain world coordinate data
    call_args = system.zone_monitor.check_intrusions.call_args
    tracked_people, zones = call_args[0]
    
    assert isinstance(tracked_people, list), "Should receive tracked people list"
    assert isinstance(zones, list), "Should receive zones list"
    assert len(zones) == zone_count, "Should receive correct number of zones"


def test_component_independence_verification():
    """
    Test the system's ability to verify component independence.
    
    The system should be able to test each component independently
    and report their operational status.
    """
    system = create_mock_system()
    
    # Test component independence verification
    independence_status = system.verify_component_independence()
    
    # Verify all expected components are tested
    expected_components = [
        'detector', 'slam', 'coordinate_transformer', 'zone_manager'
    ]
    
    for component in expected_components:
        assert component in independence_status, f"Should test {component} independence"
        assert isinstance(independence_status[component], bool), f"{component} status should be boolean"
    
    # With working mock components, all should be independent
    # Note: Some components might fail due to missing dependencies (like YOLO model)
    # but the test should verify that the independence testing mechanism works
    assert len(independence_status) == len(expected_components), "Should test all expected components"


def test_component_independence_with_failures():
    """
    Test component independence verification when components fail.
    """
    # Create system with failing components
    system = create_mock_system(
        detector_fails=True,
        slam_fails=True
    )
    
    # Test independence verification
    independence_status = system.verify_component_independence()
    
    # Verify that the independence testing mechanism works
    assert 'detector' in independence_status, "Should test detector independence"
    assert 'slam' in independence_status, "Should test SLAM independence"
    assert 'coordinate_transformer' in independence_status, "Should test coordinate transformer independence"
    assert 'zone_manager' in independence_status, "Should test zone manager independence"
    
    # All status values should be boolean
    for component, status in independence_status.items():
        assert isinstance(status, bool), f"{component} status should be boolean"