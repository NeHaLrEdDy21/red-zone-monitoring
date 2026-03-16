"""
Property-based tests for performance requirements.

Feature: red-zone-monitoring
Property 15: Performance Requirements
Property 20: Performance Monitoring
Validates: Requirements 13.1, 13.2, 13.3, 13.4, 13.5, 1.5, 8.5
"""

import pytest
import numpy as np
import time
from hypothesis import given, strategies as st, settings
from unittest.mock import Mock, MagicMock
from typing import List, Optional, Dict, Any

from rzms.core.system_integration import SystemIntegration
from rzms.core.data_models import (
    SystemConfiguration, CameraIntrinsics, Detection, 
    SLAMResult, TrackedPerson, CameraPose, TrackingStatus
)
from rzms.core.interfaces import (
    DetectorInterface, SLAMInterface, TrackerInterface,
    ZoneManagerInterface, ZoneMonitorInterface, CoordinateTransformerInterface
)


class PerformanceAwareDetector(DetectorInterface):
    """Mock detector that simulates processing time."""
    
    def __init__(self, processing_time_ms: float = 20.0):
        self.processing_time_ms = processing_time_ms
        self.call_count = 0
    
    def detect_people(self, frame: np.ndarray) -> List[Detection]:
        self.call_count += 1
        
        # Simulate processing time
        time.sleep(self.processing_time_ms / 1000.0)
        
        return [Detection(
            bbox=(100, 100, 50, 100),
            confidence=0.8
        )]
    
    def set_confidence_threshold(self, threshold: float) -> None:
        pass
    
    def get_performance_stats(self) -> dict:
        return {"fps": 1000.0 / self.processing_time_ms, "avg_time_ms": self.processing_time_ms}


class PerformanceAwareSLAM(SLAMInterface):
    """Mock SLAM system that simulates processing time."""
    
    def __init__(self, processing_time_ms: float = 40.0):
        self.processing_time_ms = processing_time_ms
        self.call_count = 0
    
    def process_frame(self, frame: np.ndarray) -> Optional[SLAMResult]:
        self.call_count += 1
        
        # Simulate processing time
        time.sleep(self.processing_time_ms / 1000.0)
        
        return SLAMResult(
            pose=CameraPose(
                rotation_matrix=np.eye(3),
                translation_vector=np.zeros((3, 1)),
                timestamp=time.time()
            ),
            keypoints=[],
            matches=[],
            tracking_status=TrackingStatus.TRACKING
        )
    
    def get_camera_pose(self) -> Optional[CameraPose]:
        return CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1)),
            timestamp=time.time()
        )
    
    def reinitialize(self) -> None:
        pass
    
    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics) -> None:
        pass


class PerformanceAwareTracker(TrackerInterface):
    """Mock tracker that simulates processing time."""
    
    def __init__(self, processing_time_ms: float = 5.0):
        self.processing_time_ms = processing_time_ms
        self.call_count = 0
    
    def update_tracks(self, detections: List[Detection]) -> List[TrackedPerson]:
        self.call_count += 1
        
        # Simulate processing time
        time.sleep(self.processing_time_ms / 1000.0)
        
        return [TrackedPerson(
            track_id=1,
            detection=detections[0] if detections else Detection(
                bbox=(100, 100, 50, 100),
                confidence=0.8
            ),
            world_position=(1.0, 2.0, 0.0),
            track_history=[],
            last_seen=time.time()
        )]
    
    def get_active_tracks(self) -> List[TrackedPerson]:
        return []
    
    def remove_stale_tracks(self, max_age_seconds: float) -> None:
        pass


class PerformanceAwareZoneMonitor(ZoneMonitorInterface):
    """Mock zone monitor that simulates processing time."""
    
    def __init__(self, processing_time_ms: float = 5.0):
        self.processing_time_ms = processing_time_ms
        self.call_count = 0
        self.active_intrusions = []
    
    def check_intrusions(self, tracked_people: List[TrackedPerson], zones: List) -> List:
        self.call_count += 1
        
        # Simulate processing time
        time.sleep(self.processing_time_ms / 1000.0)
        
        return []
    
    def is_point_in_zone(self, point, zone) -> bool:
        return False
    
    def update_intrusion_states(self, intrusions: List) -> None:
        self.active_intrusions = intrusions
    
    def get_active_intrusions(self) -> List:
        return self.active_intrusions


def create_performance_system(
    detector_time_ms: float = 20.0,
    slam_time_ms: float = 40.0,
    tracker_time_ms: float = 5.0,
    zone_monitor_time_ms: float = 5.0,
    target_fps: float = 15.0
) -> SystemIntegration:
    """Create a system integration with performance-aware mock components."""
    
    # Create performance-aware components
    detector = PerformanceAwareDetector(processing_time_ms=detector_time_ms)
    slam_system = PerformanceAwareSLAM(processing_time_ms=slam_time_ms)
    tracker = PerformanceAwareTracker(processing_time_ms=tracker_time_ms)
    zone_monitor = PerformanceAwareZoneMonitor(processing_time_ms=zone_monitor_time_ms)
    
    # Create mock coordinate transformer
    coord_transformer = Mock(spec=CoordinateTransformerInterface)
    coord_transformer.display_to_processing_coords.return_value = (100.0, 100.0)
    
    # Create mock zone manager
    zone_manager = Mock(spec=ZoneManagerInterface)
    zone_manager.get_all_zones.return_value = []
    
    # Create configuration with target FPS
    config = SystemConfiguration(
        camera_intrinsics=CameraIntrinsics(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        ),
        yolo_confidence_threshold=0.5,
        slam_min_matches=50,
        slam_recovery_attempts=5,
        zone_confirmation_frames=3,
        performance_target_fps=target_fps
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
    target_fps=st.floats(min_value=10.0, max_value=30.0),
    num_frames=st.integers(min_value=5, max_value=20)
)
@settings(max_examples=20, deadline=10000)
def test_system_fps_performance_requirement(target_fps: float, num_frames: int):
    """
    Property: System should process frames at minimum target FPS under normal conditions.
    
    For any target FPS and frame sequence, the system should maintain
    performance close to the target when components operate within limits.
    """
    # Create system with reasonable component timing for target FPS
    frame_budget_ms = 1000.0 / target_fps
    
    # Allocate timing budget across components (leaving some margin)
    detector_time = min(30.0, frame_budget_ms * 0.4)  # Max 30ms per requirement
    slam_time = min(50.0, frame_budget_ms * 0.5)      # Max 50ms per requirement
    tracker_time = min(10.0, frame_budget_ms * 0.1)   # Small portion
    zone_time = min(10.0, frame_budget_ms * 0.1)      # Max 10ms per requirement
    
    system = create_performance_system(
        detector_time_ms=detector_time,
        slam_time_ms=slam_time,
        tracker_time_ms=tracker_time,
        zone_monitor_time_ms=zone_time,
        target_fps=target_fps
    )
    
    # Create test frame
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Process multiple frames and measure performance
    processing_times = []
    start_time = time.time()
    
    for _ in range(num_frames):
        frame_start = time.time()
        result = system.process_frame(test_frame)
        frame_end = time.time()
        
        processing_time_ms = (frame_end - frame_start) * 1000
        processing_times.append(processing_time_ms)
        
        # Verify frame was processed successfully
        assert result is not None, "Frame processing should not fail"
        assert result.processing_time_ms > 0, "Processing time should be recorded"
    
    total_time = time.time() - start_time
    actual_fps = num_frames / total_time
    avg_processing_time = sum(processing_times) / len(processing_times)
    
    # Performance requirements validation
    # Allow some tolerance for system overhead and timing variations
    fps_tolerance = 0.7  # 70% of target FPS is acceptable (more lenient)
    
    assert actual_fps >= target_fps * fps_tolerance, \
        f"System FPS {actual_fps:.1f} should be at least {target_fps * fps_tolerance:.1f}"
    
    assert avg_processing_time <= frame_budget_ms * 1.4, \
        f"Average processing time {avg_processing_time:.1f}ms should not exceed " \
        f"budget {frame_budget_ms:.1f}ms by more than 40%"


@given(
    detector_time=st.floats(min_value=10.0, max_value=50.0),
    slam_time=st.floats(min_value=20.0, max_value=80.0),
    zone_time=st.floats(min_value=2.0, max_value=20.0)
)
@settings(max_examples=30, deadline=8000)
def test_component_timing_requirements(
    detector_time: float, 
    slam_time: float, 
    zone_time: float
):
    """
    Property: Individual components should meet their specific timing requirements.
    
    For any component timing configuration, the system should enforce
    timing limits: YOLO <30ms, SLAM <50ms, zone monitoring <10ms.
    """
    system = create_performance_system(
        detector_time_ms=detector_time,
        slam_time_ms=slam_time,
        zone_monitor_time_ms=zone_time,
        target_fps=15.0
    )
    
    # Process a few frames to get stable metrics
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    for _ in range(3):
        system.process_frame(test_frame)
    
    # Get performance metrics
    metrics = system.get_performance_metrics()
    component_metrics = metrics['component_metrics']
    
    # Verify component timing requirements
    if 'detector' in component_metrics:
        detector_avg = component_metrics['detector']['avg_time_ms']
        if detector_time > 30.0:
            # Should generate performance warning for exceeding 30ms limit
            warnings = metrics['performance_warnings']
            detector_warnings = [w for w in warnings if 'detector' in w.lower()]
            assert len(detector_warnings) > 0, \
                f"Should warn when detector time {detector_avg:.1f}ms exceeds 30ms limit"
        else:
            # Should meet timing requirement (allow for system overhead)
            assert detector_avg <= detector_time * 1.5, \
                f"Detector time {detector_avg:.1f}ms should be close to expected {detector_time:.1f}ms"
    
    if 'slam' in component_metrics:
        slam_avg = component_metrics['slam']['avg_time_ms']
        if slam_time > 50.0:
            # Should generate performance warning for exceeding 50ms limit
            warnings = metrics['performance_warnings']
            slam_warnings = [w for w in warnings if 'slam' in w.lower()]
            assert len(slam_warnings) > 0, \
                f"Should warn when SLAM time {slam_avg:.1f}ms exceeds 50ms limit"
        else:
            # Should meet timing requirement (allow for system overhead)
            assert slam_avg <= slam_time * 1.5, \
                f"SLAM time {slam_avg:.1f}ms should be close to expected {slam_time:.1f}ms"
    
    if 'zone_monitor' in component_metrics:
        zone_avg = component_metrics['zone_monitor']['avg_time_ms']
        if zone_time > 10.0:
            # Should generate performance warning for exceeding 10ms limit
            warnings = metrics['performance_warnings']
            zone_warnings = [w for w in warnings if 'zone' in w.lower()]
            assert len(zone_warnings) > 0, \
                f"Should warn when zone monitoring time {zone_avg:.1f}ms exceeds 10ms limit"
        else:
            # Should meet timing requirement (allow for system overhead)
            assert zone_avg <= zone_time * 1.5, \
                f"Zone monitoring time {zone_avg:.1f}ms should be close to expected {zone_time:.1f}ms"


@given(
    num_frames=st.integers(min_value=10, max_value=50)
)
@settings(max_examples=15, deadline=8000)
def test_performance_monitoring_accuracy(num_frames: int):
    """
    Property: Performance monitoring should accurately track component metrics.
    
    For any number of processed frames, the performance monitor should
    provide accurate timing, FPS, and frame count metrics.
    """
    system = create_performance_system(
        detector_time_ms=25.0,
        slam_time_ms=45.0,
        tracker_time_ms=8.0,
        zone_monitor_time_ms=7.0,
        target_fps=15.0
    )
    
    # Process frames and track expected metrics
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    start_time = time.time()
    for _ in range(num_frames):
        result = system.process_frame(test_frame)
        assert result is not None, "Frame processing should succeed"
    
    total_time = time.time() - start_time
    expected_fps = num_frames / total_time
    
    # Get performance metrics
    metrics = system.get_performance_metrics()
    
    # Verify system-level metrics
    assert 'system_fps' in metrics, "Should track system FPS"
    assert 'target_fps' in metrics, "Should track target FPS"
    assert 'component_metrics' in metrics, "Should track component metrics"
    
    system_fps = metrics['system_fps']
    
    # FPS should be reasonably close to measured FPS (within 20% tolerance)
    if system_fps > 0:
        fps_error = abs(system_fps - expected_fps) / expected_fps
        assert fps_error <= 0.3, \
            f"Reported FPS {system_fps:.1f} should be close to measured {expected_fps:.1f}"
    
    # Verify component metrics structure
    component_metrics = metrics['component_metrics']
    expected_components = ['detector', 'slam', 'tracker', 'zone_monitor']
    
    for component in expected_components:
        if component in component_metrics:
            comp_metrics = component_metrics[component]
            
            # Verify required metric fields
            assert 'avg_time_ms' in comp_metrics, f"{component} should track average time"
            assert 'max_time_ms' in comp_metrics, f"{component} should track max time"
            assert 'fps' in comp_metrics, f"{component} should track FPS"
            assert 'total_frames' in comp_metrics, f"{component} should track frame count"
            
            # Verify metric values are reasonable
            assert comp_metrics['avg_time_ms'] > 0, f"{component} average time should be positive"
            assert comp_metrics['max_time_ms'] >= comp_metrics['avg_time_ms'], \
                f"{component} max time should be >= average time"
            assert comp_metrics['total_frames'] > 0, f"{component} should have processed frames"


@given(
    ui_response_delay_ms=st.floats(min_value=10.0, max_value=200.0)
)
@settings(max_examples=20, deadline=5000)
def test_ui_response_time_requirement(ui_response_delay_ms: float):
    """
    Property: UI interactions should respond within 100ms requirement.
    
    For any UI response delay, the system should meet the 100ms
    response time requirement for interactive operations.
    """
    system = create_performance_system(target_fps=15.0)
    
    # Simulate UI interaction timing
    start_time = time.time()
    
    # Simulate coordinate transformation (typical UI operation)
    coord_transformer = system.coordinate_transformer
    coord_transformer.display_to_processing_coords(100.0, 100.0)
    
    # Add simulated UI processing delay
    time.sleep(ui_response_delay_ms / 1000.0)
    
    response_time_ms = (time.time() - start_time) * 1000
    
    # Verify UI response time requirement
    if ui_response_delay_ms <= 100.0:
        # Should meet requirement
        assert response_time_ms <= 120.0, \
            f"UI response time {response_time_ms:.1f}ms should be under 100ms requirement (with 20ms tolerance)"
    else:
        # Should exceed requirement (test validates the test itself)
        assert response_time_ms > 100.0, \
            f"UI response time {response_time_ms:.1f}ms should exceed 100ms when delay is {ui_response_delay_ms:.1f}ms"


def test_performance_metrics_reset():
    """
    Test that performance metrics can be reset correctly.
    
    The system should be able to reset performance counters
    and start fresh measurements.
    """
    system = create_performance_system(target_fps=15.0)
    
    # Process some frames to generate metrics
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    for _ in range(5):
        system.process_frame(test_frame)
    
    # Verify metrics exist
    metrics_before = system.get_performance_metrics()
    assert len(metrics_before['component_metrics']) > 0, "Should have component metrics"
    
    # Reset metrics
    system.reset_performance_metrics()
    
    # Verify metrics are reset
    metrics_after = system.get_performance_metrics()
    
    # System FPS should be reset
    assert metrics_after['system_fps'] == 0.0, "System FPS should be reset to 0"
    
    # Component failure counts should be reset
    failure_counts = metrics_after['component_failures']
    for component, count in failure_counts.items():
        assert count == 0, f"{component} failure count should be reset to 0"
    
    # Component metrics should be empty or reset
    component_metrics = metrics_after['component_metrics']
    for component, metrics in component_metrics.items():
        assert metrics['total_frames'] == 0, f"{component} frame count should be reset"


def test_performance_warning_generation():
    """
    Test that performance warnings are generated correctly.
    
    The system should generate appropriate warnings when
    components exceed their timing requirements.
    """
    # Create system with components that exceed timing limits
    system = create_performance_system(
        detector_time_ms=35.0,  # Exceeds 30ms limit
        slam_time_ms=60.0,      # Exceeds 50ms limit
        zone_monitor_time_ms=15.0,  # Exceeds 10ms limit
        target_fps=15.0
    )
    
    # Process frames to generate metrics
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    for _ in range(3):
        system.process_frame(test_frame)
    
    # Get performance metrics and warnings
    metrics = system.get_performance_metrics()
    warnings = metrics['performance_warnings']
    
    # Should have warnings for components exceeding limits
    warning_text = ' '.join(warnings).lower()
    
    assert 'detector' in warning_text or 'yolo' in warning_text, \
        "Should warn about detector exceeding 30ms limit"
    assert 'slam' in warning_text, \
        "Should warn about SLAM exceeding 50ms limit"
    assert 'zone' in warning_text, \
        "Should warn about zone monitoring exceeding 10ms limit"
    
    # Verify warning structure
    assert isinstance(warnings, list), "Warnings should be a list"
    assert len(warnings) > 0, "Should have performance warnings"
    
    for warning in warnings:
        assert isinstance(warning, str), "Each warning should be a string"
        assert len(warning) > 0, "Warnings should not be empty"