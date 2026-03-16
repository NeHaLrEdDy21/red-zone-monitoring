"""
Unit tests for the UIHandler class.

Tests mouse click coordinate conversion accuracy, drawing mode state transitions,
UI response time requirements, and keyboard input handling.
"""

import pytest
import time
from unittest.mock import Mock, MagicMock, patch
import cv2

from rzms.components.ui_handler import UIHandler
from rzms.core.data_models import CameraPose, CameraIntrinsics
from rzms.core.interfaces import ZoneManagerInterface, CoordinateTransformerInterface


class TestUIHandler:
    """Test suite for UIHandler class."""
    
    @pytest.fixture
    def mock_zone_manager(self):
        """Create mock zone manager."""
        mock = Mock(spec=ZoneManagerInterface)
        mock.start_zone_drawing.return_value = None
        mock.add_zone_point.return_value = None
        mock.complete_zone.return_value = Mock(zone_id="test_zone_001")
        return mock
    
    @pytest.fixture
    def mock_coordinate_transformer(self):
        """Create mock coordinate transformer."""
        mock = Mock(spec=CoordinateTransformerInterface)
        # Default behavior: return scaled coordinates
        mock.display_to_processing_coords.return_value = (100.0, 200.0)
        return mock
    
    @pytest.fixture
    def camera_pose(self):
        """Create test camera pose."""
        return CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.array([[0], [0], [2]]),
            timestamp=time.time()
        )
    
    @pytest.fixture
    def ui_handler(self, mock_zone_manager, mock_coordinate_transformer):
        """Create UIHandler instance with mocks."""
        return UIHandler(mock_zone_manager, mock_coordinate_transformer)
    
    def test_initialization(self, mock_zone_manager, mock_coordinate_transformer):
        """Test UIHandler initialization."""
        handler = UIHandler(mock_zone_manager, mock_coordinate_transformer)
        
        assert handler.zone_manager == mock_zone_manager
        assert handler.coordinate_transformer == mock_coordinate_transformer
        assert handler.drawing_mode is False
        assert len(handler.preview_points) == 0
        assert handler.current_camera_pose is None
        assert len(handler.response_times) == 0
    
    def test_mouse_click_coordinate_conversion_accuracy(self, ui_handler, mock_coordinate_transformer):
        """
        Test mouse click coordinate conversion accuracy.
        
        Requirements: 2.1, 3.1, 3.2 - Accurate coordinate capture with scaling correction
        """
        # Test coordinate conversion is called with correct parameters
        display_x, display_y = 150.0, 300.0
        
        ui_handler.handle_mouse_click(display_x, display_y)
        
        # Verify coordinate transformer was called with display coordinates
        mock_coordinate_transformer.display_to_processing_coords.assert_called_once_with(
            display_x, display_y
        )
    
    def test_mouse_click_not_in_drawing_mode(self, ui_handler, mock_zone_manager):
        """Test mouse click handling when not in drawing mode."""
        # Ensure not in drawing mode
        ui_handler.drawing_mode = False
        
        ui_handler.handle_mouse_click(100.0, 200.0)
        
        # Zone manager should not be called
        mock_zone_manager.add_zone_point.assert_not_called()
        
        # Preview points should remain empty
        assert len(ui_handler.preview_points) == 0
    
    def test_mouse_click_in_drawing_mode_with_camera_pose(self, ui_handler, mock_zone_manager, 
                                                         mock_coordinate_transformer, camera_pose):
        """Test mouse click handling in drawing mode with valid camera pose."""
        # Set up drawing mode and camera pose
        ui_handler.drawing_mode = True
        ui_handler.current_camera_pose = camera_pose
        
        # Configure mock to return specific processing coordinates
        processing_coords = (120.0, 240.0)
        mock_coordinate_transformer.display_to_processing_coords.return_value = processing_coords
        
        ui_handler.handle_mouse_click(100.0, 200.0)
        
        # Verify zone manager was called with processing coordinates
        mock_zone_manager.add_zone_point.assert_called_once_with(
            processing_coords, camera_pose
        )
        
        # Verify preview points were updated
        assert len(ui_handler.preview_points) == 1
        assert ui_handler.preview_points[0] == processing_coords
    
    def test_mouse_click_in_drawing_mode_without_camera_pose(self, ui_handler, mock_zone_manager):
        """Test mouse click handling in drawing mode without valid camera pose."""
        # Set up drawing mode without camera pose
        ui_handler.drawing_mode = True
        ui_handler.current_camera_pose = None
        
        ui_handler.handle_mouse_click(100.0, 200.0)
        
        # Zone manager should not be called without camera pose
        mock_zone_manager.add_zone_point.assert_not_called()
        
        # Preview points should still be updated for visual feedback
        assert len(ui_handler.preview_points) == 1
    
    def test_drawing_mode_state_transitions(self, ui_handler, mock_zone_manager):
        """
        Test drawing mode state transitions.
        
        Requirements: 2.2 - Drawing mode state management
        """
        # Test enabling drawing mode
        assert ui_handler.drawing_mode is False
        
        ui_handler.set_drawing_mode(True)
        
        assert ui_handler.drawing_mode is True
        mock_zone_manager.start_zone_drawing.assert_called_once()
        assert len(ui_handler.preview_points) == 0  # Should be cleared
        
        # Test disabling drawing mode
        ui_handler.preview_points = [(10.0, 20.0), (30.0, 40.0)]  # Add some points
        
        ui_handler.set_drawing_mode(False)
        
        assert ui_handler.drawing_mode is False
        assert len(ui_handler.preview_points) == 0  # Should be cleared
    
    def test_drawing_mode_no_change(self, ui_handler, mock_zone_manager):
        """Test setting drawing mode to same state doesn't trigger actions."""
        # Test setting to False when already False
        ui_handler.set_drawing_mode(False)
        mock_zone_manager.start_zone_drawing.assert_not_called()
        
        # Test setting to True when already True
        ui_handler.drawing_mode = True
        mock_zone_manager.reset_mock()
        
        ui_handler.set_drawing_mode(True)
        mock_zone_manager.start_zone_drawing.assert_not_called()
    
    def test_get_preview_zone_with_points(self, ui_handler):
        """Test getting preview zone when points exist."""
        ui_handler.drawing_mode = True
        ui_handler.preview_points = [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0)]
        
        preview = ui_handler.get_preview_zone()
        
        assert preview is not None
        assert len(preview) == 3
        assert preview == [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0)]
        
        # Verify it returns a copy, not the original list
        preview.append((70.0, 80.0))
        assert len(ui_handler.preview_points) == 3
    
    def test_get_preview_zone_without_points(self, ui_handler):
        """Test getting preview zone when no points exist."""
        ui_handler.drawing_mode = True
        ui_handler.preview_points = []
        
        preview = ui_handler.get_preview_zone()
        
        assert preview is None
    
    def test_get_preview_zone_not_drawing(self, ui_handler):
        """Test getting preview zone when not in drawing mode."""
        ui_handler.drawing_mode = False
        ui_handler.preview_points = [(10.0, 20.0)]
        
        preview = ui_handler.get_preview_zone()
        
        assert preview is None
    
    def test_keyboard_input_complete_zone(self, ui_handler, mock_zone_manager):
        """Test keyboard input for completing zone."""
        # Set up drawing mode with sufficient points
        ui_handler.drawing_mode = True
        ui_handler.preview_points = [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0)]
        
        action = ui_handler.handle_keyboard_input(ord('c'))
        
        assert action == "zone_completed"
        mock_zone_manager.complete_zone.assert_called_once()
        assert ui_handler.drawing_mode is False
        assert len(ui_handler.preview_points) == 0
    
    def test_keyboard_input_complete_zone_insufficient_points(self, ui_handler, mock_zone_manager):
        """Test keyboard input for completing zone with insufficient points."""
        ui_handler.drawing_mode = True
        ui_handler.preview_points = [(10.0, 20.0), (30.0, 40.0)]  # Only 2 points
        
        action = ui_handler.handle_keyboard_input(ord('c'))
        
        assert action == "insufficient_points"
        mock_zone_manager.complete_zone.assert_not_called()
    
    def test_keyboard_input_cancel_drawing(self, ui_handler, mock_zone_manager):
        """Test keyboard input for canceling drawing."""
        ui_handler.drawing_mode = True
        ui_handler.preview_points = [(10.0, 20.0), (30.0, 40.0)]
        
        action = ui_handler.handle_keyboard_input(27)  # ESC key
        
        assert action == "drawing_cancelled"
        # Note: cancel_zone_drawing is not in interface, so we just check local state
        assert ui_handler.drawing_mode is False
        assert len(ui_handler.preview_points) == 0
    
    def test_keyboard_input_start_drawing(self, ui_handler):
        """Test keyboard input for starting drawing."""
        ui_handler.drawing_mode = False
        
        action = ui_handler.handle_keyboard_input(ord('z'))
        
        assert action == "drawing_started"
        assert ui_handler.drawing_mode is True
    
    def test_keyboard_input_toggle_debug(self, ui_handler):
        """Test keyboard input for toggling debug mode."""
        action = ui_handler.handle_keyboard_input(ord('d'))
        assert action == "toggle_debug"
    
    def test_keyboard_input_quit(self, ui_handler):
        """Test keyboard input for quit command."""
        action = ui_handler.handle_keyboard_input(ord('q'))
        assert action == "quit"
    
    def test_keyboard_input_unknown_key(self, ui_handler):
        """Test keyboard input for unknown key."""
        action = ui_handler.handle_keyboard_input(ord('x'))
        assert action == "unknown_key"
    
    def test_ui_response_time_tracking(self, ui_handler):
        """
        Test UI response time tracking for performance requirement.
        
        Requirements: 13.5 - UI response time under 100ms
        """
        # Perform several mouse clicks
        for i in range(5):
            ui_handler.handle_mouse_click(float(i * 10), float(i * 20))
        
        # Check that response times were recorded
        assert len(ui_handler.response_times) == 5
        
        # All response times should be reasonable (under 100ms for unit tests)
        for response_time in ui_handler.response_times:
            assert response_time < 100.0  # Should be much faster in unit tests
    
    def test_response_time_limit_enforcement(self, ui_handler):
        """Test that response time list is limited to 100 entries."""
        # Add more than 100 response times
        ui_handler.response_times = [1.0] * 150
        
        # Trigger a mouse click to enforce limit
        ui_handler.handle_mouse_click(10.0, 20.0)
        
        # Should be limited to 100 entries
        assert len(ui_handler.response_times) == 100
    
    def test_update_camera_pose(self, ui_handler, camera_pose):
        """Test updating camera pose."""
        ui_handler.update_camera_pose(camera_pose)
        assert ui_handler.current_camera_pose == camera_pose
        
        # Test setting to None
        ui_handler.update_camera_pose(None)
        assert ui_handler.current_camera_pose is None
    
    def test_get_drawing_state(self, ui_handler, camera_pose):
        """Test getting drawing state information."""
        ui_handler.drawing_mode = True
        ui_handler.preview_points = [(10.0, 20.0), (30.0, 40.0)]
        ui_handler.current_camera_pose = camera_pose
        ui_handler.response_times = [10.0, 20.0, 30.0]
        
        state = ui_handler.get_drawing_state()
        
        assert state["drawing_mode"] is True
        assert state["preview_point_count"] == 2
        assert state["has_camera_pose"] is True
        assert state["avg_response_time_ms"] == 20.0
        assert state["max_response_time_ms"] == 30.0
    
    def test_clear_preview(self, ui_handler):
        """Test clearing preview points."""
        ui_handler.preview_points = [(10.0, 20.0), (30.0, 40.0)]
        
        ui_handler.clear_preview()
        
        assert len(ui_handler.preview_points) == 0
    
    def test_get_performance_stats_with_data(self, ui_handler):
        """Test getting performance statistics with data."""
        ui_handler.response_times = [10.0, 20.0, 30.0, 40.0, 50.0]
        
        stats = ui_handler.get_performance_stats()
        
        assert stats["avg_response_time_ms"] == 30.0
        assert stats["max_response_time_ms"] == 50.0
        assert stats["min_response_time_ms"] == 10.0
        assert stats["samples"] == 5
    
    def test_get_performance_stats_empty(self, ui_handler):
        """Test getting performance statistics with no data."""
        stats = ui_handler.get_performance_stats()
        
        assert stats["avg_response_time_ms"] == 0.0
        assert stats["max_response_time_ms"] == 0.0
        assert stats["min_response_time_ms"] == 0.0
        assert stats["samples"] == 0
    
    def test_coordinate_conversion_error_handling(self, ui_handler, mock_coordinate_transformer):
        """Test error handling in coordinate conversion."""
        # Make coordinate transformer raise an exception
        mock_coordinate_transformer.display_to_processing_coords.side_effect = Exception("Conversion error")
        
        # Should not raise exception, should handle gracefully
        ui_handler.handle_mouse_click(100.0, 200.0)
        
        # Response time should still be tracked
        assert len(ui_handler.response_times) == 1
    
    def test_keyboard_input_error_handling(self, ui_handler, mock_zone_manager):
        """Test error handling in keyboard input processing."""
        # Make zone manager raise an exception
        mock_zone_manager.complete_zone.side_effect = Exception("Zone completion error")
        
        ui_handler.drawing_mode = True
        ui_handler.preview_points = [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0)]
        
        action = ui_handler.handle_keyboard_input(ord('c'))
        
        # Should return error action instead of crashing
        assert action == "error"


# Import numpy for camera pose fixture
import numpy as np