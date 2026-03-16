"""
Property-based tests for person tracking consistency.

Tests universal properties that should hold across all valid tracking scenarios.
"""

import pytest
import time
import numpy as np
from hypothesis import given, strategies as st, assume, settings
from unittest.mock import Mock

from rzms.components.tracker import PersonTracker
from rzms.core.data_models import Detection, CameraPose, CameraIntrinsics
from rzms.core.coordinate_transformer import CoordinateTransformer


# Test data generators
@st.composite
def detection_strategy(draw):
    """Generate valid Detection objects."""
    x = draw(st.integers(min_value=0, max_value=1000))
    y = draw(st.integers(min_value=0, max_value=1000))
    w = draw(st.integers(min_value=10, max_value=200))
    h = draw(st.integers(min_value=10, max_value=300))
    confidence = draw(st.floats(min_value=0.1, max_value=1.0))
    
    return Detection(bbox=(x, y, w, h), confidence=confidence)


@st.composite
def detection_sequence_strategy(draw):
    """Generate sequence of detections for tracking tests."""
    num_people = draw(st.integers(min_value=1, max_value=5))
    num_frames = draw(st.integers(min_value=2, max_value=10))
    
    # Generate initial positions for each person
    initial_positions = []
    for _ in range(num_people):
        x = draw(st.integers(min_value=50, max_value=800))
        y = draw(st.integers(min_value=50, max_value=600))
        initial_positions.append((x, y))
    
    # Generate detection sequences with small movements
    detection_sequences = []
    for frame_idx in range(num_frames):
        frame_detections = []
        for person_idx, (init_x, init_y) in enumerate(initial_positions):
            # Small random movement (within tracking threshold)
            movement_x = draw(st.integers(min_value=-20, max_value=20))
            movement_y = draw(st.integers(min_value=-20, max_value=20))
            
            new_x = max(0, min(1000, init_x + movement_x))
            new_y = max(0, min(1000, init_y + movement_y))
            
            w = draw(st.integers(min_value=30, max_value=80))
            h = draw(st.integers(min_value=50, max_value=120))
            confidence = draw(st.floats(min_value=0.5, max_value=1.0))
            
            detection = Detection(bbox=(new_x, new_y, w, h), confidence=confidence)
            frame_detections.append(detection)
            
            # Update position for next frame
            initial_positions[person_idx] = (new_x, new_y)
        
        detection_sequences.append(frame_detections)
    
    return detection_sequences


@st.composite
def camera_pose_strategy(draw):
    """Generate valid camera poses."""
    # Generate rotation matrix (simplified - identity with small perturbations)
    rotation = np.eye(3)
    
    # Generate translation vector
    tx = draw(st.floats(min_value=-5.0, max_value=5.0))
    ty = draw(st.floats(min_value=-5.0, max_value=5.0))
    tz = draw(st.floats(min_value=0.5, max_value=3.0))  # Camera above ground
    
    translation = np.array([[tx], [ty], [tz]])
    
    return CameraPose(rotation_matrix=rotation, translation_vector=translation)


class TestPersonTrackingProperties:
    """Property-based tests for person tracking consistency."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Create mock coordinate transformer
        self.mock_transformer = Mock()
        self.mock_transformer.image_to_world_coords.return_value = (1.0, 2.0, 0.0)
        
        # Create fresh tracker for each test
        self.tracker = PersonTracker(
            coordinate_transformer=self.mock_transformer,
            max_distance_threshold=50.0,
            max_track_age=5.0
        )
    
    @given(detection_strategy())
    @settings(max_examples=50)
    def test_single_detection_creates_single_track(self, detection):
        """
        Property 2: Person Tracking Consistency (Single Detection Case)
        
        For any single detection, exactly one track should be created.
        **Validates: Requirements 1.3**
        """
        # Reset tracker state for this test
        self.tracker.clear_all_tracks()
        
        tracks = self.tracker.update_tracks([detection])
        
        assert len(tracks) == 1
        assert tracks[0].track_id >= 1  # Track ID should be positive
        assert tracks[0].detection == detection
        assert len(tracks[0].track_history) == 1
    
    @given(st.lists(detection_strategy(), min_size=1, max_size=10))
    @settings(max_examples=50)
    def test_detection_count_matches_track_count_initially(self, detections):
        """
        Property 2: Person Tracking Consistency (Initial Frame)
        
        For any list of detections in the first frame, the number of tracks
        created should equal the number of detections.
        **Validates: Requirements 1.3**
        """
        # Reset tracker state for this test
        self.tracker.clear_all_tracks()
        
        tracks = self.tracker.update_tracks(detections)
        
        assert len(tracks) == len(detections)
        
        # All tracks should have unique IDs
        track_ids = [track.track_id for track in tracks]
        assert len(set(track_ids)) == len(track_ids)
    
    @given(detection_sequence_strategy())
    @settings(max_examples=30)
    def test_track_consistency_across_frames(self, detection_sequences):
        """
        Property 2: Person Tracking Consistency (Multi-Frame)
        
        For any sequence of frames with people making small movements,
        track IDs should be maintained consistently across consecutive frames.
        **Validates: Requirements 1.3**
        """
        assume(len(detection_sequences) >= 2)
        
        # Reset tracker state for this test
        self.tracker.clear_all_tracks()
        
        # Process first frame
        first_frame_tracks = self.tracker.update_tracks(detection_sequences[0])
        initial_track_count = len(first_frame_tracks)
        initial_track_ids = set(track.track_id for track in first_frame_tracks)
        
        # Process subsequent frames
        for frame_detections in detection_sequences[1:]:
            current_tracks = self.tracker.update_tracks(frame_detections)
            current_track_ids = set(track.track_id for track in current_tracks)
            
            # Track count should remain stable (allowing for small variations due to association)
            assert abs(len(current_tracks) - initial_track_count) <= 1
            
            # Most track IDs should be preserved (at least 70% for small movements)
            preserved_ids = initial_track_ids.intersection(current_track_ids)
            if initial_track_count > 0:
                preservation_ratio = len(preserved_ids) / initial_track_count
                assert preservation_ratio >= 0.7, f"Only {preservation_ratio:.2f} of tracks preserved"
    
    @given(detection_strategy(), st.integers(min_value=1, max_value=5))
    @settings(max_examples=50)
    def test_track_history_accumulation(self, detection, num_updates):
        """
        Property 2: Person Tracking Consistency (History)
        
        For any track updated multiple times, the track history should
        accumulate all detections in chronological order.
        **Validates: Requirements 1.3**
        """
        # Reset tracker state for this test
        self.tracker.clear_all_tracks()
        
        # Create initial track
        tracks = self.tracker.update_tracks([detection])
        initial_track_id = tracks[0].track_id
        
        # Update track multiple times with slight variations
        for i in range(num_updates):
            # Create slightly modified detection
            x, y, w, h = detection.bbox
            new_detection = Detection(
                bbox=(x + i, y + i, w, h),
                confidence=detection.confidence
            )
            
            tracks = self.tracker.update_tracks([new_detection])
            
            # Find the same track
            updated_track = None
            for track in tracks:
                if track.track_id == initial_track_id:
                    updated_track = track
                    break
            
            assert updated_track is not None
            assert len(updated_track.track_history) == i + 2  # Initial + updates
    
    @given(camera_pose_strategy())
    @settings(max_examples=50)
    def test_world_position_estimation_property(self, camera_pose):
        """
        Property 9: Person Position Estimation
        
        For any detected person and valid camera pose, world position
        should be computed using bottom center of bounding box projected
        to ground plane (z=0).
        **Validates: Requirements 8.1, 8.2, 8.3, 8.4**
        """
        # Reset tracker state for this test
        self.tracker.clear_all_tracks()
        self.mock_transformer.reset_mock()
        
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        tracks = self.tracker.update_tracks([detection])
        
        # Update world positions
        self.tracker.update_world_positions(camera_pose)
        
        # Verify world position was calculated
        assert len(tracks) == 1
        assert tracks[0].world_position is not None
        assert len(tracks[0].world_position) == 3  # x, y, z coordinates
        
        # Verify coordinate transformer was called with bottom center
        expected_point = detection.bottom_center
        self.mock_transformer.image_to_world_coords.assert_called_with(
            expected_point, camera_pose, z_plane=0.0
        )
    
    @given(st.lists(detection_strategy(), min_size=1, max_size=5))
    @settings(max_examples=50)
    def test_world_position_estimation_multiple_people(self, detections):
        """
        Property 9: Person Position Estimation (Multiple People)
        
        For any number of detected people, world positions should be
        computed independently for each person.
        **Validates: Requirements 8.1, 8.4**
        """
        # Reset tracker state for this test
        self.tracker.clear_all_tracks()
        self.mock_transformer.reset_mock()
        
        tracks = self.tracker.update_tracks(detections)
        
        camera_pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.array([[0], [0], [1]])
        )
        
        # Update world positions
        self.tracker.update_world_positions(camera_pose)
        
        # Verify all tracks have world positions
        for track in tracks:
            assert track.world_position is not None
            assert len(track.world_position) == 3
        
        # Verify transformer was called for each detection
        assert self.mock_transformer.image_to_world_coords.call_count == len(detections)
    
    @given(st.floats(min_value=0.1, max_value=10.0))
    @settings(max_examples=30)
    def test_stale_track_removal_property(self, max_age):
        """
        Property 2: Person Tracking Consistency (Cleanup)
        
        For any maximum age threshold, tracks older than the threshold
        should be removed while newer tracks are preserved.
        **Validates: Requirements 1.3**
        """
        # Reset tracker state for this test
        self.tracker.clear_all_tracks()
        
        # Create some tracks
        detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        tracks = self.tracker.update_tracks([detection])
        
        # Manually set old timestamp for testing
        old_time = time.time() - (max_age + 1.0)
        tracks[0].last_seen = old_time
        
        # Remove stale tracks
        self.tracker.remove_stale_tracks(max_age)
        
        # Verify old track was removed
        remaining_tracks = self.tracker.get_active_tracks()
        assert len(remaining_tracks) == 0
    
    @given(st.floats(min_value=10.0, max_value=200.0))
    @settings(max_examples=30)
    def test_distance_threshold_property(self, distance_threshold):
        """
        Property 2: Person Tracking Consistency (Association)
        
        For any distance threshold, detections within the threshold should
        be associated with existing tracks, while those beyond should create new tracks.
        **Validates: Requirements 1.3**
        """
        # Reset tracker state for this test
        self.tracker.clear_all_tracks()
        self.tracker.set_distance_threshold(distance_threshold)
        
        # Create initial track
        initial_detection = Detection(bbox=(100, 100, 50, 80), confidence=0.8)
        self.tracker.update_tracks([initial_detection])
        
        # Test close detection (should associate)
        close_offset = distance_threshold * 0.5  # Within threshold
        close_detection = Detection(
            bbox=(int(100 + close_offset), int(100 + close_offset), 50, 80),
            confidence=0.9
        )
        
        tracks_after_close = self.tracker.update_tracks([close_detection])
        assert len(tracks_after_close) == 1  # Should associate, not create new
        
        # Test far detection (should create new track)
        far_offset = distance_threshold * 1.5  # Beyond threshold
        far_detection = Detection(
            bbox=(int(100 + far_offset), int(100 + far_offset), 50, 80),
            confidence=0.9
        )
        
        tracks_after_far = self.tracker.update_tracks([far_detection])
        assert len(tracks_after_far) == 2  # Should create new track


class TestPersonTrackingPropertiesWithRealTransformer:
    """Property tests with real coordinate transformer."""
    
    def setup_method(self):
        """Set up with real coordinate transformer."""
        intrinsics = CameraIntrinsics(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        self.transformer = CoordinateTransformer(intrinsics)
        # Create fresh tracker for each test
        self.tracker = PersonTracker(coordinate_transformer=self.transformer)
    
    @given(detection_strategy(), camera_pose_strategy())
    @settings(max_examples=30)
    def test_real_world_position_calculation(self, detection, camera_pose):
        """
        Property 9: Person Position Estimation (Real Transformer)
        
        For any detection and camera pose, world position calculation
        should complete without errors and produce valid coordinates.
        **Validates: Requirements 8.1, 8.2, 8.3, 8.4**
        """
        # Reset tracker state for this test
        self.tracker.clear_all_tracks()
        
        tracks = self.tracker.update_tracks([detection])
        
        # Should not raise exceptions
        self.tracker.update_world_positions(camera_pose)
        
        # Verify world position is calculated
        assert len(tracks) == 1
        world_pos = tracks[0].world_position
        
        if world_pos is not None:  # May be None if transformation fails
            assert len(world_pos) == 3
            assert all(isinstance(coord, (int, float)) for coord in world_pos)
            assert not any(np.isnan(coord) for coord in world_pos)
            assert not any(np.isinf(coord) for coord in world_pos)