"""
Unit tests for core data models.
"""

import pytest
import numpy as np
import time

from rzms.core.data_models import (
    Detection, CameraPose, CameraIntrinsics, TrackedPerson,
    RedZone, SystemConfiguration, TrackingStatus
)


class TestDetection:
    """Test Detection data model."""
    
    def test_detection_creation(self):
        """Test basic detection creation."""
        detection = Detection(
            bbox=(100, 100, 50, 100),
            confidence=0.85
        )
        
        assert detection.bbox == (100, 100, 50, 100)
        assert detection.confidence == 0.85
        assert detection.center_point == (125.0, 150.0)
        assert detection.bottom_center == (125.0, 200.0)
    
    def test_detection_center_calculation(self):
        """Test center point calculations."""
        detection = Detection(
            bbox=(0, 0, 100, 200),
            confidence=0.9
        )
        
        assert detection.center_point == (50.0, 100.0)
        assert detection.bottom_center == (50.0, 200.0)


class TestCameraPose:
    """Test CameraPose data model."""
    
    def test_camera_pose_creation(self):
        """Test camera pose creation with valid matrices."""
        rotation = np.eye(3)
        translation = np.array([[1.0], [2.0], [3.0]])
        
        pose = CameraPose(
            rotation_matrix=rotation,
            translation_vector=translation
        )
        
        assert np.array_equal(pose.rotation_matrix, rotation)
        assert np.array_equal(pose.translation_vector, translation)
        assert isinstance(pose.timestamp, float)
    
    def test_camera_pose_invalid_rotation(self):
        """Test camera pose with invalid rotation matrix."""
        invalid_rotation = np.ones((2, 2))  # Wrong size
        translation = np.array([[1.0], [2.0], [3.0]])
        
        with pytest.raises(ValueError, match="Rotation matrix must be 3x3"):
            CameraPose(
                rotation_matrix=invalid_rotation,
                translation_vector=translation
            )
    
    def test_camera_pose_invalid_translation(self):
        """Test camera pose with invalid translation vector."""
        rotation = np.eye(3)
        invalid_translation = np.array([1.0, 2.0])  # Wrong shape
        
        with pytest.raises(ValueError, match="Translation vector must be 3x1"):
            CameraPose(
                rotation_matrix=rotation,
                translation_vector=invalid_translation
            )


class TestCameraIntrinsics:
    """Test CameraIntrinsics data model."""
    
    def test_camera_intrinsics_creation(self):
        """Test camera intrinsics creation."""
        intrinsics = CameraIntrinsics(
            fx=800.0,
            fy=800.0,
            cx=320.0,
            cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        
        assert intrinsics.fx == 800.0
        assert intrinsics.fy == 800.0
        assert intrinsics.cx == 320.0
        assert intrinsics.cy == 240.0
        assert len(intrinsics.distortion_coeffs) == 5
    
    def test_camera_matrix_conversion(self):
        """Test conversion to camera matrix."""
        intrinsics = CameraIntrinsics(
            fx=800.0,
            fy=600.0,
            cx=320.0,
            cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        
        expected_matrix = np.array([
            [800.0, 0, 320.0],
            [0, 600.0, 240.0],
            [0, 0, 1]
        ])
        
        assert np.array_equal(intrinsics.to_matrix(), expected_matrix)


class TestTrackedPerson:
    """Test TrackedPerson data model."""
    
    def test_tracked_person_creation(self):
        """Test tracked person creation."""
        detection = Detection(bbox=(100, 100, 50, 100), confidence=0.8)
        person = TrackedPerson(track_id=1, detection=detection)
        
        assert person.track_id == 1
        assert person.detection == detection
        assert person.world_position is None
        assert len(person.track_history) == 0
        assert not person.in_zone
    
    def test_update_detection(self):
        """Test detection update functionality."""
        initial_detection = Detection(bbox=(100, 100, 50, 100), confidence=0.8)
        person = TrackedPerson(track_id=1, detection=initial_detection)
        
        new_detection = Detection(bbox=(110, 110, 50, 100), confidence=0.9)
        person.update_detection(new_detection)
        
        assert person.detection == new_detection
        assert len(person.track_history) == 1
        assert person.track_history[0] == new_detection
    
    def test_track_history_limit(self):
        """Test track history size limiting."""
        detection = Detection(bbox=(100, 100, 50, 100), confidence=0.8)
        person = TrackedPerson(track_id=1, detection=detection)
        
        # Add 35 detections (more than the 30 limit)
        for i in range(35):
            new_detection = Detection(bbox=(100+i, 100, 50, 100), confidence=0.8)
            person.update_detection(new_detection)
        
        # Should keep only the last 30
        assert len(person.track_history) == 30


class TestRedZone:
    """Test RedZone data model."""
    
    def test_red_zone_creation(self):
        """Test red zone creation."""
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
        zone = RedZone(
            zone_id="test_zone",
            world_points=points,
            name="Test Zone"
        )
        
        assert zone.zone_id == "test_zone"
        assert zone.world_points == points
        assert zone.name == "Test Zone"
        assert isinstance(zone.created_timestamp, float)


class TestSystemConfiguration:
    """Test SystemConfiguration data model."""
    
    def test_system_config_creation(self, default_camera_intrinsics):
        """Test system configuration creation."""
        config = SystemConfiguration(
            camera_intrinsics=default_camera_intrinsics,
            yolo_confidence_threshold=0.6,
            slam_min_matches=60
        )
        
        assert config.camera_intrinsics == default_camera_intrinsics
        assert config.yolo_confidence_threshold == 0.6
        assert config.slam_min_matches == 60
    
    def test_config_validation_valid(self, default_camera_intrinsics):
        """Test configuration validation with valid parameters."""
        config = SystemConfiguration(
            camera_intrinsics=default_camera_intrinsics,
            yolo_confidence_threshold=0.5,
            slam_min_matches=50,
            zone_confirmation_frames=3,
            performance_target_fps=15.0
        )
        
        assert config.validate() is True
    
    def test_config_validation_invalid_confidence(self, default_camera_intrinsics):
        """Test configuration validation with invalid confidence threshold."""
        config = SystemConfiguration(
            camera_intrinsics=default_camera_intrinsics,
            yolo_confidence_threshold=1.5  # Invalid: > 1.0
        )
        
        assert config.validate() is False
    
    def test_config_validation_invalid_matches(self, default_camera_intrinsics):
        """Test configuration validation with invalid match count."""
        config = SystemConfiguration(
            camera_intrinsics=default_camera_intrinsics,
            slam_min_matches=5  # Invalid: < 10
        )
        
        assert config.validate() is False