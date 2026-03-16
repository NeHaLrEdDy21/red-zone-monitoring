"""
Unit tests for PersonTracker component.

Tests track creation, association, update, and deletion functionality.
"""

import pytest
import time
import numpy as np
from unittest.mock import Mock, MagicMock

from rzms.components.tracker import PersonTracker, SimplePersonTracker
from rzms.core.data_models import Detection, TrackedPerson, CameraPose, CameraIntrinsics
from rzms.core.coordinate_transformer import CoordinateTransformer


class TestPersonTracker:
    """Test cases for PersonTracker class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Create mock coordinate transformer
        self.mock_transformer = Mock()
        self.mock_transformer.image_to_world_coords.return_value = (1.0, 2.0, 0.0)
        
        self.tracker = PersonTracker(
            coordinate_transformer=self.mock_transformer,
            max_distance_threshold=50.0,
            max_track_age=2.0
        )
    
    def test_initialization(self):
        """Test tracker initialization."""
        assert self.tracker.coordinate_transformer == self.mock_transformer
        assert self.tracker.max_distance_threshold == 50.0
        assert self.tracker.max_track_age == 2.0
        assert len(self.tracker.get_active_tracks()) == 0
    
    def test_create_first_track(self):
        """Test creating the first track from detection."""
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        
        tracks = self.tracker.update_tracks([detection])
        
        assert len(tracks) == 1
        assert tracks[0].track_id == 1
        assert tracks[0].detection == detection
        assert len(tracks[0].track_history) == 1
    
    def test_create_multiple_tracks(self):
        """Test creating multiple tracks from multiple detections."""
        detections = [
            Detection(bbox=(100, 100, 50, 80), confidence=0.8),
            Detection(bbox=(200, 150, 60, 90), confidence=0.9),
            Detection(bbox=(300, 200, 55, 85), confidence=0.7)
        ]
        
        tracks = self.tracker.update_tracks(detections)
        
        assert len(tracks) == 3
        track_ids = [track.track_id for track in tracks]
        assert track_ids == [1, 2, 3]
    
    def test_track_association_close_detection(self):
        """Test track association with close detection."""
        # Create initial track
        initial_detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        self.tracker.update_tracks([initial_detection])
        
        # Update with close detection (should associate)
        close_detection = Detection(bbox=(105, 105, 50, 80), confidence=0.9)
        tracks = self.tracker.update_tracks([close_detection])
        
        assert len(tracks) == 1
        assert tracks[0].track_id == 1  # Same track ID
        assert tracks[0].detection == close_detection  # Updated detection
        assert len(tracks[0].track_history) == 2  # History updated
    
    def test_track_association_far_detection(self):
        """Test track creation with far detection."""
        # Create initial track
        initial_detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        self.tracker.update_tracks([initial_detection])
        
        # Update with far detection (should create new track)
        far_detection = Detection(bbox=(300, 300, 50, 80), confidence=0.9)
        tracks = self.tracker.update_tracks([far_detection])
        
        assert len(tracks) == 2
        track_ids = [track.track_id for track in tracks]
        assert 1 in track_ids and 2 in track_ids
    
    def test_empty_detections(self):
        """Test update with empty detections list."""
        # Create initial track
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        self.tracker.update_tracks([detection])
        
        # Update with empty detections
        tracks = self.tracker.update_tracks([])
        
        assert len(tracks) == 1  # Track should remain
        assert tracks[0].track_id == 1
    
    def test_remove_stale_tracks(self):
        """Test removal of stale tracks."""
        # Create track
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        tracks = self.tracker.update_tracks([detection])
        assert len(tracks) == 1
        
        # Manually set old timestamp
        tracks[0].last_seen = time.time() - 5.0  # 5 seconds ago
        
        # Remove stale tracks (max age 2 seconds)
        self.tracker.remove_stale_tracks(2.0)
        
        remaining_tracks = self.tracker.get_active_tracks()
        assert len(remaining_tracks) == 0
    
    def test_world_position_update(self):
        """Test world position calculation."""
        # Create track
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        self.tracker.update_tracks([detection])
        
        # Create mock camera pose
        camera_pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1))
        )
        
        # Update world positions
        self.tracker.update_world_positions(camera_pose)
        
        tracks = self.tracker.get_active_tracks()
        assert len(tracks) == 1
        assert tracks[0].world_position == (1.0, 2.0, 0.0)
        
        # Verify coordinate transformer was called with bottom center
        expected_point = detection.bottom_center
        self.mock_transformer.image_to_world_coords.assert_called_with(
            expected_point, camera_pose, z_plane=0.0
        )
    
    def test_world_position_update_no_transformer(self):
        """Test world position update without transformer."""
        tracker = PersonTracker()  # No transformer
        
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        tracker.update_tracks([detection])
        
        camera_pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1))
        )
        
        # Should not crash
        tracker.update_world_positions(camera_pose)
        
        tracks = tracker.get_active_tracks()
        assert tracks[0].world_position is None
    
    def test_world_position_update_no_pose(self):
        """Test world position update without camera pose."""
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        self.tracker.update_tracks([detection])
        
        # Should not crash
        self.tracker.update_world_positions(None)
        
        tracks = self.tracker.get_active_tracks()
        assert tracks[0].world_position is None
    
    def test_performance_stats(self):
        """Test performance statistics."""
        stats = self.tracker.get_performance_stats()
        
        assert "component_name" in stats
        assert stats["component_name"] == "PersonTracker"
        assert "active_tracks" in stats
        assert "total_tracks_created" in stats
        assert "total_tracks_removed" in stats
    
    def test_get_track_by_id(self):
        """Test retrieving track by ID."""
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        tracks = self.tracker.update_tracks([detection])
        track_id = tracks[0].track_id
        
        retrieved_track = self.tracker.get_track_by_id(track_id)
        assert retrieved_track is not None
        assert retrieved_track.track_id == track_id
        
        # Test non-existent ID
        assert self.tracker.get_track_by_id(999) is None
    
    def test_clear_all_tracks(self):
        """Test clearing all tracks."""
        detections = [
            Detection(bbox=(100, 100, 50, 80), confidence=0.8),
            Detection(bbox=(200, 150, 60, 90), confidence=0.9)
        ]
        self.tracker.update_tracks(detections)
        assert len(self.tracker.get_active_tracks()) == 2
        
        self.tracker.clear_all_tracks()
        assert len(self.tracker.get_active_tracks()) == 0
    
    def test_set_distance_threshold(self):
        """Test setting distance threshold."""
        self.tracker.set_distance_threshold(100.0)
        assert self.tracker.max_distance_threshold == 100.0
        
        with pytest.raises(ValueError):
            self.tracker.set_distance_threshold(-10.0)
    
    def test_set_max_track_age(self):
        """Test setting maximum track age."""
        self.tracker.set_max_track_age(5.0)
        assert self.tracker.max_track_age == 5.0
        
        with pytest.raises(ValueError):
            self.tracker.set_max_track_age(-1.0)
    
    def test_distance_calculation(self):
        """Test distance calculation between points."""
        # Access private method for testing
        distance = self.tracker._calculate_distance((0, 0), (3, 4))
        assert distance == 5.0  # 3-4-5 triangle
        
        distance = self.tracker._calculate_distance((1, 1), (1, 1))
        assert distance == 0.0  # Same point


class TestSimplePersonTracker:
    """Test cases for SimplePersonTracker class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.tracker = SimplePersonTracker()
    
    def test_simple_tracker_initialization(self):
        """Test simple tracker initialization."""
        assert len(self.tracker.get_active_tracks()) == 0
    
    def test_simple_tracker_update(self):
        """Test simple tracker update."""
        detections = [
            Detection(bbox=(100, 100, 50, 80), confidence=0.8),
            Detection(bbox=(200, 150, 60, 90), confidence=0.9)
        ]
        
        tracks = self.tracker.update_tracks(detections)
        
        assert len(tracks) == 2
        assert tracks[0].track_id == 1
        assert tracks[1].track_id == 2
    
    def test_simple_tracker_no_persistence(self):
        """Test that simple tracker doesn't persist tracks."""
        # First update
        detections1 = [Detection(bbox=(100, 100, 50, 80), confidence=0.8)]
        tracks1 = self.tracker.update_tracks(detections1)
        assert len(tracks1) == 1
        assert tracks1[0].track_id == 1
        
        # Second update - should create new tracks
        detections2 = [Detection(bbox=(200, 150, 60, 90), confidence=0.9)]
        tracks2 = self.tracker.update_tracks(detections2)
        assert len(tracks2) == 1
        assert tracks2[0].track_id == 2  # New track ID
    
    def test_simple_tracker_remove_stale_tracks(self):
        """Test remove stale tracks (no-op)."""
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        self.tracker.update_tracks([detection])
        
        # Should not remove anything
        self.tracker.remove_stale_tracks(0.1)
        assert len(self.tracker.get_active_tracks()) == 1


class TestPersonTrackerIntegration:
    """Integration tests with real coordinate transformer."""
    
    def setup_method(self):
        """Set up test fixtures with real coordinate transformer."""
        intrinsics = CameraIntrinsics(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        self.transformer = CoordinateTransformer(intrinsics)
        self.tracker = PersonTracker(coordinate_transformer=self.transformer)
    
    def test_integration_with_real_transformer(self):
        """Test integration with real coordinate transformer."""
        detection = Detection(bbox=(300, 400, 50, 80), confidence=0.8)
        tracks = self.tracker.update_tracks([detection])
        
        camera_pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.array([[0], [0], [1]])  # 1 meter above ground
        )
        
        # Should not crash with real transformer
        self.tracker.update_world_positions(camera_pose)
        
        assert len(tracks) == 1
        assert tracks[0].world_position is not None
        assert len(tracks[0].world_position) == 3  # x, y, z coordinates