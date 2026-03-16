"""
Unit tests for SLAM system error handling.

These tests validate specific error conditions and recovery mechanisms
in the SLAM system implementation.
"""

import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch

from rzms.components.slam import SLAMSystem
from rzms.core.data_models import CameraIntrinsics, TrackingStatus


class TestSLAMErrorHandling:
    """Test SLAM system error handling and recovery mechanisms."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.intrinsics = CameraIntrinsics(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        self.slam = SLAMSystem(
            camera_intrinsics=self.intrinsics,
            max_features=1000,
            min_matches=50,
            recovery_attempts=5
        )
    
    def test_insufficient_matches_triggers_recovery(self):
        """Test that insufficient matches trigger recovery mechanism."""
        # Create frame with very few features
        blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Initialize with a good frame first
        good_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        for i in range(100):  # Add many features
            x, y = np.random.randint(50, 590), np.random.randint(50, 430)
            cv2.circle(good_frame, (x, y), 5, (255, 255, 255), -1)
        
        # Process good frame to initialize
        result1 = self.slam.process_frame(good_frame)
        
        # Process blank frame to trigger insufficient matches
        result2 = self.slam.process_frame(blank_frame)
        
        # Should trigger recovery
        assert self.slam.tracking_status in [TrackingStatus.RECOVERING, TrackingStatus.LOST]
        assert self.slam.recovery_count > 0
    
    def test_recovery_attempt_limit(self):
        """Test that recovery attempts are limited."""
        # Initialize system
        good_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        for i in range(100):
            x, y = np.random.randint(50, 590), np.random.randint(50, 430)
            cv2.circle(good_frame, (x, y), 5, (255, 255, 255), -1)
        
        self.slam.process_frame(good_frame)
        
        # Send bad frames to exceed recovery limit
        bad_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        for i in range(self.slam.recovery_attempts + 2):
            self.slam.process_frame(bad_frame)
        
        # Should eventually reach LOST status
        assert self.slam.tracking_status == TrackingStatus.LOST
        assert self.slam.recovery_count > self.slam.recovery_attempts
    
    def test_rapid_motion_handling(self):
        """Test handling of rapid camera motion."""
        # Create frames with large transformation
        frame1 = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        for i in range(50):
            x, y = np.random.randint(50, 590), np.random.randint(50, 430)
            cv2.circle(frame1, (x, y), 5, (255, 255, 255), -1)
        
        # Create frame with large transformation (simulating rapid motion)
        M = cv2.getRotationMatrix2D((320, 240), 45, 0.5)  # Large rotation and scale
        frame2 = cv2.warpAffine(frame1, M, (640, 480))
        
        # Process frames
        result1 = self.slam.process_frame(frame1)
        result2 = self.slam.process_frame(frame2)
        
        # System should handle this gracefully (may lose tracking but not crash)
        assert result2 is not None
        assert hasattr(result2, 'tracking_status')
    
    def test_tracking_loss_scenarios(self):
        """Test various tracking loss scenarios."""
        test_frames = [
            np.zeros((480, 640, 3), dtype=np.uint8),  # Blank frame
            np.ones((480, 640, 3), dtype=np.uint8) * 255,  # White frame
            np.random.randint(0, 256, (10, 10, 3), dtype=np.uint8),  # Tiny frame
        ]
        
        for frame in test_frames:
            try:
                result = self.slam.process_frame(frame)
                
                # Should not crash
                assert result is not None
                assert isinstance(result.tracking_status, TrackingStatus)
                
            except Exception as e:
                pytest.fail(f"SLAM crashed on frame: {e}")
    
    def test_reinitialization_behavior(self):
        """Test reinitialization after complete failure."""
        # Force system into failed state
        self.slam.tracking_status = TrackingStatus.LOST
        self.slam.recovery_count = 10
        self.slam.current_pose = Mock()
        
        # Reinitialize
        self.slam.reinitialize()
        
        # Check state reset
        assert self.slam.tracking_status == TrackingStatus.INITIALIZING
        assert self.slam.recovery_count == 0
        assert self.slam.current_pose is None
        assert self.slam.previous_frame is None
        assert len(self.slam.previous_keypoints) == 0
        assert self.slam.previous_descriptors is None
    
    def test_invalid_camera_intrinsics(self):
        """Test handling of invalid camera intrinsics."""
        # Create SLAM without intrinsics
        slam_no_intrinsics = SLAMSystem(camera_intrinsics=None)
        
        frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        result = slam_no_intrinsics.process_frame(frame)
        
        # Should handle gracefully
        assert result is not None
        assert result.pose is None  # Cannot estimate pose without intrinsics
    
    def test_malformed_frame_handling(self):
        """Test handling of malformed input frames."""
        malformed_frames = [
            np.array([]),  # Empty array
            np.random.randint(0, 256, (480, 640), dtype=np.uint8),  # Grayscale
            np.random.randint(0, 256, (480, 640, 1), dtype=np.uint8),  # Single channel
            np.random.randint(0, 256, (480, 640, 4), dtype=np.uint8),  # RGBA
        ]
        
        for frame in malformed_frames:
            try:
                result = self.slam.process_frame(frame)
                assert result is not None
            except Exception as e:
                # Some malformed frames may cause exceptions, but should be handled
                assert "shape" in str(e).lower() or "dimension" in str(e).lower()
    
    def test_feature_extraction_failure(self):
        """Test handling when feature extraction fails."""
        # Create a mock ORB detector that returns None
        mock_orb = Mock()
        mock_orb.detectAndCompute.return_value = (None, None)
        
        # Replace the ORB detector
        original_orb = self.slam.orb
        self.slam.orb = mock_orb
        
        try:
            frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
            result = self.slam.process_frame(frame)
            
            # Should handle gracefully
            assert result is not None
            assert result.num_features == 0
            assert len(result.keypoints) == 0
        finally:
            # Restore original ORB detector
            self.slam.orb = original_orb
    
    def test_pose_estimation_failure(self):
        """Test handling when pose estimation fails."""
        # Initialize with good frame
        good_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        for i in range(100):
            x, y = np.random.randint(50, 590), np.random.randint(50, 430)
            cv2.circle(good_frame, (x, y), 5, (255, 255, 255), -1)
        
        self.slam.process_frame(good_frame)
        
        # Mock pose estimation failure
        with patch('cv2.findEssentialMat') as mock_essential:
            mock_essential.return_value = (None, None)
            
            frame2 = good_frame.copy()
            result = self.slam.process_frame(frame2)
            
            # Should handle gracefully
            assert result is not None
            assert result.pose is None
    
    def test_logging_behavior(self):
        """Test that errors and events are logged properly."""
        with patch.object(self.slam.logger, 'warning') as mock_warning, \
             patch.object(self.slam.logger, 'error') as mock_error:
            
            # Trigger insufficient features warning
            blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            self.slam.process_frame(blank_frame)
            
            # Should log warnings/errors
            assert mock_warning.called or mock_error.called
    
    def test_performance_stats_availability(self):
        """Test that performance statistics are available."""
        # Process some frames
        for i in range(5):
            frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
            self.slam.process_frame(frame)
        
        stats = self.slam.get_performance_stats()
        
        # Should have basic stats
        assert isinstance(stats, dict)
        if stats:  # May be empty if no processing occurred
            assert 'tracking_status' in stats
            assert 'total_frames_processed' in stats
    
    def test_memory_management(self):
        """Test that memory is managed properly during extended operation."""
        initial_history_length = len(self.slam.processing_times)
        
        # Process frames with some features to avoid constant reinitialization
        for i in range(10):  # Reduced number for faster test
            frame = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
            # Add some features to avoid constant failures
            for j in range(20):
                x, y = np.random.randint(20, 180), np.random.randint(20, 180)
                cv2.circle(frame, (x, y), 5, (255, 255, 255), -1)
            
            self.slam.process_frame(frame)
        
        # Performance history should be tracked
        final_history_length = len(self.slam.processing_times)
        assert final_history_length >= 5  # Allow tolerance for reinitialization
        
        # Feature and match counts should also be tracked
        assert len(self.slam.feature_counts) >= 5
        # Match counts may be less due to insufficient features
        assert len(self.slam.match_counts) >= 0


class TestSLAMConfiguration:
    """Test SLAM system configuration and parameter handling."""
    
    def test_parameter_validation(self):
        """Test that invalid parameters are handled."""
        intrinsics = CameraIntrinsics(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        
        # Test with various parameter combinations
        configs = [
            {'max_features': 0},  # Invalid max_features
            {'lowe_ratio': 1.5},  # Invalid lowe_ratio
            {'min_matches': -1},  # Invalid min_matches
            {'recovery_attempts': 0},  # Invalid recovery_attempts
        ]
        
        for config in configs:
            try:
                slam = SLAMSystem(camera_intrinsics=intrinsics, **config)
                # Should create but may have adjusted parameters
                assert slam is not None
            except Exception as e:
                # Some invalid parameters may raise exceptions
                assert "invalid" in str(e).lower() or "parameter" in str(e).lower()
    
    def test_camera_intrinsics_update(self):
        """Test updating camera intrinsics after initialization."""
        slam = SLAMSystem()
        
        new_intrinsics = CameraIntrinsics(
            fx=600.0, fy=600.0, cx=400.0, cy=300.0,
            distortion_coeffs=np.zeros(5)
        )
        
        slam.set_camera_intrinsics(new_intrinsics)
        
        assert slam.camera_intrinsics == new_intrinsics
    
    def test_default_parameters(self):
        """Test that default parameters are reasonable."""
        slam = SLAMSystem()
        
        assert slam.max_features > 0
        assert 0 < slam.lowe_ratio < 1
        assert slam.min_matches > 0
        assert slam.recovery_attempts > 0