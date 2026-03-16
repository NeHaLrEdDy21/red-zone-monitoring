"""
Unit tests for ZoneManager component.

Tests zone drawing state management, point addition and polygon completion logic,
coordinate transformation integration, and persistent storage functionality.
"""

import pytest
import tempfile
import os
import json
import time
from unittest.mock import Mock, patch
from typing import List, Tuple

from rzms.components.zone_manager import ZoneManager
from rzms.core.data_models import RedZone, DisplayZone, CameraPose, CameraIntrinsics
from rzms.core.coordinate_transformer import CoordinateTransformer
import numpy as np


class TestZoneManager:
    """Test cases for ZoneManager functionality."""
    
    @pytest.fixture
    def mock_coordinate_transformer(self):
        """Create mock coordinate transformer."""
        transformer = Mock()
        transformer.display_to_processing_coords.return_value = (100.0, 200.0)
        transformer.image_to_world_coords.return_value = (1.0, 2.0, 0.0)
        transformer.world_to_image_coords.return_value = (150.0, 250.0)
        return transformer
    
    @pytest.fixture
    def zone_manager(self, mock_coordinate_transformer):
        """Create ZoneManager instance with mock transformer."""
        return ZoneManager(mock_coordinate_transformer)
    
    @pytest.fixture
    def sample_camera_pose(self):
        """Create sample camera pose for testing."""
        return CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1)),
            timestamp=time.time()
        )
    
    def test_initialization(self, zone_manager, mock_coordinate_transformer):
        """Test ZoneManager initialization."""
        assert zone_manager.coordinate_transformer == mock_coordinate_transformer
        assert not zone_manager.is_drawing
        assert len(zone_manager.current_zone_points) == 0
        assert zone_manager.current_zone_id is None
        assert len(zone_manager.zones) == 0
    
    def test_start_zone_drawing(self, zone_manager):
        """Test starting zone drawing mode."""
        zone_manager.start_zone_drawing()
        
        assert zone_manager.is_drawing
        assert len(zone_manager.current_zone_points) == 0
        assert zone_manager.current_zone_id is not None
        assert zone_manager.current_zone_id.startswith("zone_")
    
    def test_add_zone_point_success(self, zone_manager, sample_camera_pose):
        """Test successful zone point addition."""
        zone_manager.start_zone_drawing()
        
        display_coords = (50.0, 100.0)
        zone_manager.add_zone_point(display_coords, sample_camera_pose)
        
        assert len(zone_manager.current_zone_points) == 1
        assert zone_manager.current_zone_points[0] == display_coords
        
        # Verify coordinate transformer was called
        zone_manager.coordinate_transformer.display_to_processing_coords.assert_called_once_with(50.0, 100.0)
        zone_manager.coordinate_transformer.image_to_world_coords.assert_called_once_with(
            (100.0, 200.0), sample_camera_pose, z_plane=0.0
        )
    
    def test_add_zone_point_not_drawing(self, zone_manager, sample_camera_pose):
        """Test adding point when not in drawing mode."""
        with pytest.raises(ValueError, match="Not in zone drawing mode"):
            zone_manager.add_zone_point((50.0, 100.0), sample_camera_pose)
    
    def test_add_zone_point_no_camera_pose(self, zone_manager):
        """Test adding point without camera pose."""
        zone_manager.start_zone_drawing()
        
        with pytest.raises(ValueError, match="Camera pose required"):
            zone_manager.add_zone_point((50.0, 100.0), None)
    
    def test_complete_zone_success(self, zone_manager, sample_camera_pose):
        """Test successful zone completion."""
        zone_manager.start_zone_drawing()
        
        # Add minimum 3 points for valid polygon
        for i in range(3):
            zone_manager.add_zone_point((50.0 + i * 10, 100.0 + i * 10), sample_camera_pose)
        
        zone = zone_manager.complete_zone()
        
        assert zone is not None
        assert zone.zone_id in zone_manager.zones
        assert not zone_manager.is_drawing
        assert len(zone_manager.current_zone_points) == 0
        assert zone_manager.current_zone_id is None
    
    def test_complete_zone_insufficient_points(self, zone_manager, sample_camera_pose):
        """Test zone completion with insufficient points."""
        zone_manager.start_zone_drawing()
        
        # Add only 2 points (insufficient for polygon)
        zone_manager.add_zone_point((50.0, 100.0), sample_camera_pose)
        zone_manager.add_zone_point((60.0, 110.0), sample_camera_pose)
        
        zone = zone_manager.complete_zone()
        
        assert zone is None
    
    def test_complete_zone_not_drawing(self, zone_manager):
        """Test completing zone when not in drawing mode."""
        with pytest.raises(ValueError, match="Not in zone drawing mode"):
            zone_manager.complete_zone()
    
    def test_get_zones_for_display_empty(self, zone_manager, sample_camera_pose):
        """Test getting zones for display when no zones exist."""
        display_zones = zone_manager.get_zones_for_display(sample_camera_pose)
        assert len(display_zones) == 0
    
    def test_get_zones_for_display_with_zones(self, zone_manager, sample_camera_pose):
        """Test getting zones for display with existing zones."""
        # Create a zone with world points
        zone = RedZone(
            zone_id="test_zone",
            world_points=[(1.0, 2.0, 0.0), (2.0, 3.0, 0.0), (3.0, 4.0, 0.0)],
            name="Test Zone"
        )
        zone_manager.zones["test_zone"] = zone
        
        display_zones = zone_manager.get_zones_for_display(sample_camera_pose)
        
        assert len(display_zones) == 1
        assert display_zones[0].zone_id == "test_zone"
        assert display_zones[0].is_complete
        assert len(display_zones[0].image_points) == 3
    
    def test_get_zones_for_display_with_preview(self, zone_manager, sample_camera_pose):
        """Test getting zones for display with current drawing preview."""
        zone_manager.start_zone_drawing()
        zone_manager.add_zone_point((50.0, 100.0), sample_camera_pose)
        zone_manager.add_zone_point((60.0, 110.0), sample_camera_pose)
        
        display_zones = zone_manager.get_zones_for_display(sample_camera_pose)
        
        # Should include preview zone
        preview_zones = [z for z in display_zones if not z.is_complete]
        assert len(preview_zones) == 1
        assert len(preview_zones[0].image_points) == 2
    
    def test_save_and_load_zones(self, zone_manager):
        """Test saving and loading zones to/from file."""
        # Create test zones
        zone1 = RedZone(
            zone_id="zone1",
            world_points=[(1.0, 2.0, 0.0), (2.0, 3.0, 0.0), (3.0, 4.0, 0.0)],
            name="Zone 1"
        )
        zone2 = RedZone(
            zone_id="zone2", 
            world_points=[(4.0, 5.0, 0.0), (5.0, 6.0, 0.0), (6.0, 7.0, 0.0)],
            name="Zone 2"
        )
        zone_manager.zones["zone1"] = zone1
        zone_manager.zones["zone2"] = zone2
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            temp_path = f.name
        
        try:
            # Test save
            success = zone_manager.save_zones(temp_path)
            assert success
            assert os.path.exists(temp_path)
            
            # Clear zones and test load
            zone_manager.zones.clear()
            assert len(zone_manager.zones) == 0
            
            success = zone_manager.load_zones(temp_path)
            assert success
            assert len(zone_manager.zones) == 2
            assert "zone1" in zone_manager.zones
            assert "zone2" in zone_manager.zones
            
            # Verify zone data
            loaded_zone1 = zone_manager.zones["zone1"]
            assert loaded_zone1.name == "Zone 1"
            assert len(loaded_zone1.world_points) == 3
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_load_zones_nonexistent_file(self, zone_manager):
        """Test loading zones from nonexistent file."""
        success = zone_manager.load_zones("nonexistent_file.json")
        assert success  # Should succeed (no zones to load)
        assert len(zone_manager.zones) == 0
    
    def test_utility_methods(self, zone_manager):
        """Test utility methods."""
        # Test empty state
        assert zone_manager.get_zone_count() == 0
        assert zone_manager.get_zone_by_id("nonexistent") is None
        assert not zone_manager.delete_zone("nonexistent")
        assert not zone_manager.is_drawing_active()
        assert len(zone_manager.get_current_zone_points()) == 0
        
        # Add a zone
        zone = RedZone(zone_id="test", world_points=[(1.0, 2.0, 0.0)], name="Test")
        zone_manager.zones["test"] = zone
        
        assert zone_manager.get_zone_count() == 1
        assert zone_manager.get_zone_by_id("test") == zone
        assert zone_manager.delete_zone("test")
        assert zone_manager.get_zone_count() == 0
    
    def test_cancel_zone_drawing(self, zone_manager, sample_camera_pose):
        """Test cancelling zone drawing."""
        zone_manager.start_zone_drawing()
        zone_manager.add_zone_point((50.0, 100.0), sample_camera_pose)
        
        assert zone_manager.is_drawing_active()
        assert len(zone_manager.get_current_zone_points()) == 1
        
        zone_manager.cancel_zone_drawing()
        
        assert not zone_manager.is_drawing_active()
        assert len(zone_manager.get_current_zone_points()) == 0
        assert zone_manager.current_zone_id is None
    
    def test_coordinate_transformation_error_handling(self, zone_manager, sample_camera_pose):
        """Test error handling in coordinate transformation."""
        # Mock transformer to raise exception
        zone_manager.coordinate_transformer.display_to_processing_coords.side_effect = Exception("Transform error")
        
        zone_manager.start_zone_drawing()
        
        with pytest.raises(ValueError, match="Invalid coordinates or transformation failed"):
            zone_manager.add_zone_point((50.0, 100.0), sample_camera_pose)
    
    def test_save_zones_error_handling(self, zone_manager):
        """Test error handling in save zones."""
        # Try to save to invalid path (use Windows-style invalid path)
        success = zone_manager.save_zones("Z:\\nonexistent\\invalid\\path\\zones.json")
        assert not success
    
    def test_load_zones_invalid_json(self, zone_manager):
        """Test loading zones from invalid JSON file."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            f.write("invalid json content")
            temp_path = f.name
        
        try:
            success = zone_manager.load_zones(temp_path)
            assert not success
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)