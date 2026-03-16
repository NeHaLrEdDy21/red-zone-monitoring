#!/usr/bin/env python3
"""
Test script to verify zones are visible in the actual application.
"""

import sys
import os
import numpy as np
import cv2
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rzms.components.zone_manager import ZoneManager
from rzms.components.frame_renderer import FrameRenderer
from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics, SystemState

def test_app_zone_visibility():
    """Test that zones are visible in the frame renderer."""
    print("Testing zone visibility in frame renderer...")
    
    # Create test components
    intrinsics = CameraIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0, 
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0]
    )
    transformer = CoordinateTransformer(intrinsics)
    zone_manager = ZoneManager(transformer)
    renderer = FrameRenderer()
    
    # Create a test zone
    print("\n1. Creating test zone...")
    zone_manager.start_zone_drawing()
    
    # Add points for a visible zone
    test_points = [
        (200.0, 150.0),  
        (400.0, 150.0),  
        (400.0, 350.0),  
        (200.0, 350.0)   
    ]
    
    for point in test_points:
        zone_manager.add_zone_point(point)
    
    zone = zone_manager.complete_zone()
    print(f"   Created zone: {zone.zone_id}")
    
    # Create a test frame
    print("\n2. Creating test frame...")
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    test_frame[:] = (50, 50, 50)  # Dark gray background
    
    # Create system state with no camera pose (simulating SLAM failure)
    print("\n3. Testing with no camera pose (SLAM not working)...")
    system_state = SystemState()
    system_state.camera_pose = None  # No SLAM
    
    # Get display zones (should use fallback)
    display_zones = zone_manager.get_zones_for_display(None)
    system_state.display_zones = display_zones
    system_state.active_zones = [zone]
    system_state.current_intrusions = []
    system_state.tracked_people = []
    
    print(f"   Display zones: {len(display_zones)}")
    if display_zones:
        print(f"   Zone points: {display_zones[0].image_points}")
    
    # Render the frame
    print("\n4. Rendering frame with zones...")
    rendered_frame = renderer.render_frame(test_frame, system_state)
    
    # Save the test image
    output_path = "test_zone_visibility_output.jpg"
    cv2.imwrite(output_path, rendered_frame)
    print(f"   Saved test image to: {output_path}")
    
    # Check if zones were rendered (look for non-zero pixels in zone area)
    zone_area = rendered_frame[150:350, 200:400]  # Zone area
    non_zero_pixels = np.count_nonzero(zone_area)
    
    print(f"   Non-zero pixels in zone area: {non_zero_pixels}")
    
    return len(display_zones) > 0 and non_zero_pixels > 1000  # Should have zone pixels

if __name__ == "__main__":
    success = test_app_zone_visibility()
    print(f"\nTest {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)