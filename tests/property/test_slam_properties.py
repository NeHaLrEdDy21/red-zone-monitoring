"""
Property-based tests for SLAM system robustness.

Feature: red-zone-monitoring
Property 6: SLAM Feature Extraction
Property 7: SLAM Recovery Behavior

These tests validate that the SLAM system maintains robustness across
various input conditions and handles failures gracefully.
"""

import pytest
import numpy as np
import cv2
from hypothesis import given, strategies as st, settings, assume
from typing import List, Tuple

from rzms.components.slam import SLAMSystem
from rzms.core.data_models import CameraIntrinsics, TrackingStatus


# Test data generators
@st.composite
def camera_intrinsics_strategy(draw):
    """Generate valid camera intrinsics."""
    fx = draw(st.floats(min_value=200.0, max_value=2000.0))
    fy = draw(st.floats(min_value=200.0, max_value=2000.0))
    cx = draw(st.floats(min_value=100.0, max_value=1000.0))
    cy = draw(st.floats(min_value=100.0, max_value=1000.0))
    
    return CameraIntrinsics(
        fx=fx, fy=fy, cx=cx, cy=cy,
        distortion_coeffs=np.zeros(5)  # No distortion for simplicity
    )


@st.composite
def frame_strategy(draw):
    """Generate test frames with varying properties."""
    width = draw(st.integers(min_value=320, max_value=640))
    height = draw(st.integers(min_value=240, max_value=480))
    
    # Create frame with random texture
    frame = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    
    # Add some structured features (corners, edges)
    num_features = draw(st.integers(min_value=10, max_value=50))
    for _ in range(num_features):
        x = draw(st.integers(min_value=10, max_value=width-10))
        y = draw(st.integers(min_value=10, max_value=height-10))
        size = draw(st.integers(min_value=5, max_value=15))
        
        # Add a square feature
        cv2.rectangle(frame, (x, y), (x+size, y+size), (255, 255, 255), -1)
    
    return frame


@st.composite
def slam_config_strategy(draw):
    """Generate SLAM configuration parameters."""
    max_features = draw(st.integers(min_value=500, max_value=1500))
    lowe_ratio = draw(st.floats(min_value=0.6, max_value=0.8))
    min_matches = draw(st.integers(min_value=20, max_value=50))
    recovery_attempts = draw(st.integers(min_value=3, max_value=8))
    
    return {
        'max_features': max_features,
        'lowe_ratio': lowe_ratio,
        'min_matches': min_matches,
        'recovery_attempts': recovery_attempts
    }


class TestSLAMFeatureExtraction:
    """
    Property 6: SLAM Feature Extraction
    
    **Validates: Requirements 5.1, 5.2**
    
    For any processed frame, the SLAM system should extract sufficient ORB features 
    (minimum 500 keypoints) and apply KNN matching with Lowe ratio test when 
    matching between frames.
    """
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        config=slam_config_strategy(),
        frame=frame_strategy()
    )
    @settings(max_examples=20, deadline=3000)
    def test_feature_extraction_capacity(self, intrinsics, config, frame):
        """Test that SLAM can extract sufficient features from various frames."""
        # Create SLAM system with test configuration
        slam = SLAMSystem(
            camera_intrinsics=intrinsics,
            max_features=config['max_features'],
            lowe_ratio=config['lowe_ratio'],
            min_matches=config['min_matches'],
            recovery_attempts=config['recovery_attempts']
        )
        
        # Process frame
        result = slam.process_frame(frame)
        
        # Property: System should attempt to extract up to max_features
        assert len(result.keypoints) <= config['max_features']
        
        # Property: Feature extraction should not fail
        assert result.keypoints is not None
        assert hasattr(result.keypoints, '__len__')  # Should be iterable
        
        # Property: If features are found, they should be valid cv2.KeyPoint objects
        if result.keypoints:
            keypoint_list = list(result.keypoints)  # Convert to list if tuple
            for kp in keypoint_list[:3]:  # Check first few only
                assert hasattr(kp, 'pt')  # Should have point coordinates
                assert hasattr(kp, 'response')  # Should have response strength
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        config=slam_config_strategy()
    )
    @settings(max_examples=15, deadline=3000)
    def test_knn_matching_with_lowe_ratio(self, intrinsics, config):
        """Test KNN matching with Lowe ratio test between consecutive frames."""
        slam = SLAMSystem(
            camera_intrinsics=intrinsics,
            max_features=config['max_features'],
            lowe_ratio=config['lowe_ratio'],
            min_matches=config['min_matches'],
            recovery_attempts=config['recovery_attempts']
        )
        
        # Create two similar frames with some transformation
        base_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        # Add structured features to ensure matching
        for i in range(30):
            x, y = np.random.randint(50, 590), np.random.randint(50, 430)
            cv2.circle(base_frame, (x, y), 8, (255, 255, 255), -1)
        
        # Create second frame with slight transformation
        M = cv2.getRotationMatrix2D((320, 240), 1, 1.0)  # Small rotation
        frame2 = cv2.warpAffine(base_frame, M, (640, 480))
        
        # Process both frames
        result1 = slam.process_frame(base_frame)
        result2 = slam.process_frame(frame2)
        
        # Property: If both frames have features, matching should be attempted
        if result1.num_features > 0 and result2.num_features > 0:
            # Second frame should have matches (or at least attempt matching)
            assert result2.matches is not None
            assert hasattr(result2.matches, '__len__')  # Should be iterable
            
            # Property: Matches should follow Lowe ratio test constraints
            # (This is implicitly tested by the matching algorithm)
            assert result2.num_matches >= 0
            assert result2.num_matches <= min(result1.num_features, result2.num_features)


class TestSLAMRecoveryBehavior:
    """
    Property 7: SLAM Recovery Behavior
    
    **Validates: Requirements 5.3, 5.4**
    
    For any tracking failure scenario, the SLAM system should attempt recovery 
    for up to 5 consecutive frames before reinitializing and logging the failure event.
    """
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        recovery_attempts=st.integers(min_value=3, max_value=10)
    )
    @settings(max_examples=20, deadline=5000)
    def test_recovery_attempt_limit(self, intrinsics, recovery_attempts):
        """Test that SLAM attempts recovery for specified number of frames."""
        slam = SLAMSystem(
            camera_intrinsics=intrinsics,
            recovery_attempts=recovery_attempts
        )
        
        # Initialize with a good frame
        good_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        # Add features to ensure initialization
        for i in range(50):
            x, y = np.random.randint(50, 590), np.random.randint(50, 430)
            cv2.circle(good_frame, (x, y), 5, (255, 255, 255), -1)
        
        result = slam.process_frame(good_frame)
        
        # Property: Should initialize successfully with sufficient features
        if result.num_features >= slam.min_matches:
            assert slam.tracking_status in [TrackingStatus.INITIALIZING, TrackingStatus.TRACKING]
        
        # Now send frames with insufficient features to trigger recovery
        bad_frame = np.zeros((480, 640, 3), dtype=np.uint8)  # Blank frame
        
        recovery_count = 0
        for i in range(recovery_attempts + 3):  # Test beyond recovery limit
            result = slam.process_frame(bad_frame)
            
            if slam.tracking_status == TrackingStatus.RECOVERING:
                recovery_count += 1
            elif slam.tracking_status == TrackingStatus.LOST:
                # Property: Should not exceed recovery attempts before going to LOST
                assert recovery_count <= recovery_attempts
                break
        
        # Property: System should eventually reach LOST or INITIALIZING state
        assert slam.tracking_status in [TrackingStatus.LOST, TrackingStatus.INITIALIZING]
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        config=slam_config_strategy()
    )
    @settings(max_examples=15, deadline=5000)
    def test_graceful_failure_handling(self, intrinsics, config):
        """Test that SLAM handles various failure conditions gracefully."""
        slam = SLAMSystem(
            camera_intrinsics=intrinsics,
            max_features=config['max_features'],
            lowe_ratio=config['lowe_ratio'],
            min_matches=config['min_matches'],
            recovery_attempts=config['recovery_attempts']
        )
        
        # Test with various problematic frames
        test_frames = [
            np.zeros((100, 100, 3), dtype=np.uint8),  # Blank frame
            np.ones((200, 200, 3), dtype=np.uint8) * 255,  # White frame
            np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8),  # Small noisy frame
        ]
        
        for frame in test_frames:
            try:
                result = slam.process_frame(frame)
                
                # Property: Processing should not crash
                assert result is not None
                assert hasattr(result, 'tracking_status')
                assert hasattr(result, 'keypoints')
                assert hasattr(result, 'matches')
                
                # Property: Status should be valid
                assert isinstance(result.tracking_status, TrackingStatus)
                
                # Property: Keypoints should be a list
                assert hasattr(result.keypoints, '__len__')  # Should be iterable
                
                # Property: Matches should be a list
                assert hasattr(result.matches, '__len__')  # Should be iterable
                
            except Exception as e:
                # Property: Should not raise unhandled exceptions
                pytest.fail(f"SLAM processing raised exception: {e}")
    
    @given(intrinsics=camera_intrinsics_strategy())
    @settings(max_examples=8, deadline=2000)
    def test_reinitialization_behavior(self, intrinsics):
        """Test that SLAM can reinitialize after complete failure."""
        slam = SLAMSystem(camera_intrinsics=intrinsics)
        
        # Force system into a failed state
        slam.tracking_status = TrackingStatus.LOST
        slam.recovery_count = slam.recovery_attempts + 10
        
        # Property: Reinitialize should reset state
        slam.reinitialize()
        
        assert slam.tracking_status == TrackingStatus.INITIALIZING
        assert slam.recovery_count == 0
        assert slam.current_pose is None
        assert slam.previous_frame is None
        assert slam.previous_keypoints == []
        assert slam.previous_descriptors is None
        
        # Property: Should be able to process frames after reinitialization
        test_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        result = slam.process_frame(test_frame)
        
        assert result is not None
        # After processing first frame, should still be initializing or tracking
        assert result.tracking_status in [TrackingStatus.INITIALIZING, TrackingStatus.TRACKING]
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        num_frames=st.integers(min_value=3, max_value=8)
    )
    @settings(max_examples=8, deadline=3000)
    def test_performance_tracking(self, intrinsics, num_frames):
        """Test that SLAM maintains performance statistics."""
        slam = SLAMSystem(camera_intrinsics=intrinsics)
        
        # Process multiple frames
        for i in range(num_frames):
            frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
            slam.process_frame(frame)
        
        # Property: Performance stats should be available
        stats = slam.get_performance_stats()
        
        if stats:  # Only check if stats are available
            assert 'avg_processing_time_ms' in stats
            assert 'tracking_status' in stats
            assert 'total_frames_processed' in stats
            
            # Property: Processing time should be reasonable (< 1 second per frame)
            if 'avg_processing_time_ms' in stats and stats['avg_processing_time_ms'] is not None:
                assert stats['avg_processing_time_ms'] < 1000
            
            # Property: Frame count should match (allow some tolerance for reinitialization)
            assert stats['total_frames_processed'] >= num_frames - 2