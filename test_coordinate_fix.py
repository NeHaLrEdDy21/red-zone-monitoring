#!/usr/bin/env python3
"""
Test script to verify coordinate handling fixes work correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rzms.components.zone_manager import ZoneManager
from rzms.components.ui_handler import UIHandler
from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics

def test_coordinate_handling():
    """Test the coordinate handling functionality."""
    print("Testing coordinate handling fixes...")
    
    # Create test components
    intrinsics = CameraIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0, 
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0]
    )
    transformer = CoordinateTransformer(intrinsics)
    zone_manager = ZoneManager(transformer)
    ui_handler = UIHandler(zone_manager, transformer)
    
    # Test coordinate transformation
    print("\n1. Testing coordinate transformation...")
    display_point = (150.0, 120.0)
    
    # Test the transformer directly
    proc_x, proc_y = transformer.display_to_processing_coords(display_point[0], display_point[1])
    print(f"   Display coords: {display_point}")
    print(f"   Processing coords: ({proc_x:.2f}, {proc_y:.2f})")
    
    # Test the full workflow
    print("\n2. Testing full coordinate workflow...")
    zone_manager.start_zone_drawing()
    ui_handler.set_drawing_mode(True)
    
    # Add a point through UI handler
    ui_handler.handle_mouse_click(display_point[0], display_point[1])
    
    # Check what was stored in zone manager
    stored_points = zone_manager.current_zone_points
    print(f"   Points stored in zone manager: {stored_points}")
    print(f"   Expected display coords: {display_point}")
    print(f"   Coordinates match: {len(stored_points) > 0 and stored_points[0] == display_point}")
    
    return len(stored_points) > 0 and stored_points[0] == display_point

if __name__ == "__main__":
    success = test_coordinate_handling()
    print(f"\nTest {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)