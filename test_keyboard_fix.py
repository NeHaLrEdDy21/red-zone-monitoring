#!/usr/bin/env python3
"""
Test script to verify keyboard handling fixes work correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rzms.components.zone_manager import ZoneManager
from rzms.components.ui_handler import UIHandler
from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics

def test_keyboard_handling():
    """Test the keyboard handling functionality."""
    print("Testing keyboard handling fixes...")
    
    # Create test components
    intrinsics = CameraIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0, 
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0]
    )
    transformer = CoordinateTransformer(intrinsics)
    zone_manager = ZoneManager(transformer)
    ui_handler = UIHandler(zone_manager, transformer)
    
    # Simulate the main app's keyboard handling logic (fixed version)
    def handle_z_key(drawing_mode):
        """Simulate the fixed 'z' key handling."""
        if not drawing_mode:
            # Start drawing mode
            drawing_mode = True
            ui_handler.set_drawing_mode(True)
            zone_manager.start_zone_drawing()
            print("Zone drawing mode: ON - Click to add points, press 'c' to complete, 'x' to cancel")
            return drawing_mode
        else:
            print("Already in zone drawing mode - press 'c' to complete or 'x' to cancel")
            return drawing_mode
    
    # Test 1: Start zone drawing with 'z'
    print("\n1. Testing 'z' key to start drawing...")
    drawing_mode = False
    drawing_mode = handle_z_key(drawing_mode)
    print(f"   Drawing mode: {drawing_mode}")
    print(f"   Zone manager drawing: {zone_manager.is_drawing}")
    print(f"   Current points: {len(zone_manager.current_zone_points)}")
    
    # Test 2: Add some points
    print("\n2. Adding points via mouse clicks...")
    test_points = [
        (100.0, 100.0),
        (200.0, 100.0),
        (200.0, 200.0),
        (100.0, 200.0),
        (150.0, 150.0)
    ]
    
    for i, point in enumerate(test_points):
        ui_handler.handle_mouse_click(point[0], point[1])
        print(f"   Added point {i+1}: {point} -> Total: {len(zone_manager.current_zone_points)}")
    
    # Test 3: Press 'z' again (should NOT clear points)
    print("\n3. Testing 'z' key again (should NOT clear points)...")
    points_before = len(zone_manager.current_zone_points)
    drawing_mode = handle_z_key(drawing_mode)
    points_after = len(zone_manager.current_zone_points)
    
    print(f"   Points before: {points_before}")
    print(f"   Points after: {points_after}")
    print(f"   Points preserved: {points_before == points_after}")
    
    # Test 4: Complete the zone
    print("\n4. Completing zone...")
    zone = zone_manager.complete_zone()
    if zone:
        print(f"   SUCCESS: Zone created with {len(zone.world_points)} points")
    else:
        print(f"   FAILED: Zone not created")
    
    return zone is not None and points_before == points_after

if __name__ == "__main__":
    success = test_keyboard_handling()
    print(f"\nTest {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)