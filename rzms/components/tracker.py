"""
Multi-object person tracking component.

This module implements the TrackerInterface for tracking people
across frames with ID assignment and track maintenance.
"""

import time
import math
from typing import List, Optional, Dict, Tuple
import numpy as np

from ..core.interfaces import TrackerInterface, CoordinateTransformerInterface
from ..core.data_models import Detection, TrackedPerson, CameraPose
from ..utils.performance import PerformanceMonitor


class PersonTracker(TrackerInterface):
    """
    Multi-object person tracking implementation.
    
    This class provides person tracking across frames using centroid-based
    tracking with configurable distance thresholds and track management.
    
    Requirements: 1.3, 8.1, 8.2, 8.3, 8.4, 8.5
    """
    
    def __init__(self, coordinate_transformer: Optional[CoordinateTransformerInterface] = None,
                 max_distance_threshold: float = 100.0, max_track_age: float = 2.0):
        """
        Initialize person tracker.
        
        Args:
            coordinate_transformer: Coordinate transformer for world position calculation
            max_distance_threshold: Maximum distance for track association (pixels)
            max_track_age: Maximum age before track removal (seconds)
        """
        self.coordinate_transformer = coordinate_transformer
        self.max_distance_threshold = max_distance_threshold
        self.max_track_age = max_track_age
        
        # Track management
        self._tracks: Dict[int, TrackedPerson] = {}
        self._next_track_id = 1
        self._performance_monitor = PerformanceMonitor()
        
        # Statistics
        self._total_tracks_created = 0
        self._total_tracks_removed = 0
        self._total_updates = 0
    
    def update_tracks(self, detections: List[Detection]) -> List[TrackedPerson]:
        """
        Update person tracks with new detections.
        
        Args:
            detections: List of person detections from current frame
            
        Returns:
            List of updated TrackedPerson objects
            
        Requirements: 1.3
        """
        self._performance_monitor.start_timing("track_update")
        
        try:
            # Remove stale tracks first
            self.remove_stale_tracks(self.max_track_age)
            
            # If no detections, return existing tracks
            if not detections:
                return list(self._tracks.values())
            
            # If no existing tracks, create new tracks for all detections
            if not self._tracks:
                for detection in detections:
                    self._create_new_track(detection)
                return list(self._tracks.values())
            
            # Associate detections with existing tracks
            associations = self._associate_detections_to_tracks(detections)
            
            # Update associated tracks
            for track_id, detection_idx in associations.items():
                if track_id in self._tracks:
                    self._update_existing_track(track_id, detections[detection_idx])
            
            # Create new tracks for unassociated detections
            associated_detection_indices = set(associations.values())
            for i, detection in enumerate(detections):
                if i not in associated_detection_indices:
                    self._create_new_track(detection)
            
            self._total_updates += 1
            
            return list(self._tracks.values())
            
        finally:
            self._performance_monitor.end_timing("track_update")
    
    def get_active_tracks(self) -> List[TrackedPerson]:
        """
        Get all currently active person tracks.
        
        Returns:
            List of active TrackedPerson objects
            
        Requirements: 1.3
        """
        return list(self._tracks.values())
    
    def remove_stale_tracks(self, max_age_seconds: float) -> None:
        """
        Remove tracks that haven't been updated recently.
        
        Args:
            max_age_seconds: Maximum age before track removal
        """
        current_time = time.time()
        stale_track_ids = []
        
        for track_id, track in self._tracks.items():
            age = current_time - track.last_seen
            if age > max_age_seconds:
                stale_track_ids.append(track_id)
        
        for track_id in stale_track_ids:
            del self._tracks[track_id]
            self._total_tracks_removed += 1
    
    def set_coordinate_transformer(self, transformer: CoordinateTransformerInterface) -> None:
        """
        Set coordinate transformer for world position calculation.
        
        Args:
            transformer: Coordinate transformer instance
        """
        self.coordinate_transformer = transformer
    
    def update_world_positions(self, camera_pose: Optional[CameraPose]) -> None:
        """
        Update world positions for all tracked people.
        
        Args:
            camera_pose: Current camera pose for coordinate transformation
            
        Requirements: 8.1, 8.2, 8.3, 8.4
        """
        if not self.coordinate_transformer or not camera_pose:
            return
        
        for track in self._tracks.values():
            try:
                # Use bottom center of bounding box for ground plane projection
                image_point = track.detection.bottom_center
                
                # Project to world coordinates on ground plane (z=0)
                world_pos = self.coordinate_transformer.image_to_world_coords(
                    image_point, camera_pose, z_plane=0.0
                )
                
                track.world_position = world_pos
                
            except Exception as e:
                # If transformation fails, keep previous world position
                print(f"World position update failed for track {track.track_id}: {e}")
    
    def get_performance_stats(self) -> Dict[str, any]:
        """
        Get performance statistics for monitoring.
        
        Returns:
            Dictionary with tracking performance metrics
        """
        metrics = self._performance_monitor.get_metrics("track_update")
        
        stats = {
            "component_name": "PersonTracker",
            "active_tracks": len(self._tracks),
            "total_tracks_created": self._total_tracks_created,
            "total_tracks_removed": self._total_tracks_removed,
            "total_updates": self._total_updates,
            "max_distance_threshold": self.max_distance_threshold,
            "max_track_age": self.max_track_age
        }
        
        if metrics:
            stats.update({
                "avg_processing_time_ms": metrics.avg_processing_time_ms,
                "max_processing_time_ms": metrics.max_processing_time_ms,
                "min_processing_time_ms": metrics.min_processing_time_ms,
                "performance_fps": metrics.fps
            })
        
        return stats
    
    def _create_new_track(self, detection: Detection) -> TrackedPerson:
        """
        Create a new track for a detection.
        
        Args:
            detection: Detection to create track for
            
        Returns:
            Newly created TrackedPerson object
        """
        track = TrackedPerson(
            track_id=self._next_track_id,
            detection=detection,
            track_history=[detection],
            last_seen=time.time()
        )
        
        self._tracks[self._next_track_id] = track
        self._next_track_id += 1
        self._total_tracks_created += 1
        
        return track
    
    def _update_existing_track(self, track_id: int, detection: Detection) -> None:
        """
        Update an existing track with new detection.
        
        Args:
            track_id: ID of track to update
            detection: New detection data
        """
        if track_id in self._tracks:
            self._tracks[track_id].update_detection(detection)
    
    def _associate_detections_to_tracks(self, detections: List[Detection]) -> Dict[int, int]:
        """
        Associate detections with existing tracks using distance-based matching.
        
        Args:
            detections: List of detections to associate
            
        Returns:
            Dictionary mapping track_id to detection_index
        """
        if not self._tracks or not detections:
            return {}
        
        # Calculate distance matrix between tracks and detections
        track_ids = list(self._tracks.keys())
        distance_matrix = np.full((len(track_ids), len(detections)), float('inf'))
        
        for i, track_id in enumerate(track_ids):
            track = self._tracks[track_id]
            track_center = track.detection.center_point
            
            for j, detection in enumerate(detections):
                detection_center = detection.center_point
                distance = self._calculate_distance(track_center, detection_center)
                
                if distance <= self.max_distance_threshold:
                    distance_matrix[i, j] = distance
        
        # Perform Hungarian algorithm-style assignment (simplified greedy approach)
        associations = {}
        used_detections = set()
        
        # Sort by distance and assign greedily
        assignments = []
        for i in range(len(track_ids)):
            for j in range(len(detections)):
                if distance_matrix[i, j] < float('inf'):
                    assignments.append((distance_matrix[i, j], track_ids[i], j))
        
        assignments.sort(key=lambda x: x[0])  # Sort by distance
        
        for distance, track_id, detection_idx in assignments:
            if track_id not in associations and detection_idx not in used_detections:
                associations[track_id] = detection_idx
                used_detections.add(detection_idx)
        
        return associations
    
    def _calculate_distance(self, point1: Tuple[float, float], 
                          point2: Tuple[float, float]) -> float:
        """
        Calculate Euclidean distance between two points.
        
        Args:
            point1: First point (x, y)
            point2: Second point (x, y)
            
        Returns:
            Euclidean distance between points
        """
        dx = point1[0] - point2[0]
        dy = point1[1] - point2[1]
        return math.sqrt(dx * dx + dy * dy)
    
    def get_track_by_id(self, track_id: int) -> Optional[TrackedPerson]:
        """
        Get track by ID.
        
        Args:
            track_id: Track ID to retrieve
            
        Returns:
            TrackedPerson object or None if not found
        """
        return self._tracks.get(track_id)
    
    def clear_all_tracks(self) -> None:
        """Clear all tracks (useful for reinitialization)."""
        self._total_tracks_removed += len(self._tracks)
        self._tracks.clear()
    
    def set_distance_threshold(self, threshold: float) -> None:
        """
        Set maximum distance threshold for track association.
        
        Args:
            threshold: Maximum distance in pixels
        """
        if threshold <= 0:
            raise ValueError("Distance threshold must be positive")
        self.max_distance_threshold = threshold
    
    def set_max_track_age(self, age_seconds: float) -> None:
        """
        Set maximum track age before removal.
        
        Args:
            age_seconds: Maximum age in seconds
        """
        if age_seconds <= 0:
            raise ValueError("Track age must be positive")
        self.max_track_age = age_seconds


class SimplePersonTracker(TrackerInterface):
    """
    Simplified person tracker for testing and basic scenarios.
    
    This implementation provides basic tracking functionality without
    complex association algorithms.
    """
    
    def __init__(self):
        """Initialize simple tracker."""
        self._tracks: List[TrackedPerson] = []
        self._next_track_id = 1
    
    def update_tracks(self, detections: List[Detection]) -> List[TrackedPerson]:
        """Simple track update - creates new track for each detection."""
        self._tracks.clear()
        
        for detection in detections:
            track = TrackedPerson(
                track_id=self._next_track_id,
                detection=detection,
                track_history=[detection],
                last_seen=time.time()
            )
            self._tracks.append(track)
            self._next_track_id += 1
        
        return self._tracks
    
    def get_active_tracks(self) -> List[TrackedPerson]:
        """Get active tracks."""
        return self._tracks
    
    def remove_stale_tracks(self, max_age_seconds: float) -> None:
        """Remove stale tracks (no-op for simple tracker)."""
        pass