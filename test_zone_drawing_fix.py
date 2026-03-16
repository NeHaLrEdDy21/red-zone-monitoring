#!/usr/bin/env python3
"""
Test script to verify zone drawing fixes work correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rzms.components.zone_manager import ZoneManager
from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics

def test_zone_drawing():
    """Test the zone drawing functionality."""
    print("Testing zone drawing fixes...")
    
    # Create test components
    intrinsics = CameraIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0, 
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0]
    )
    transformer = CoordinateTransformer(intrinsics)
    zone_manager = ZoneManager(transformer)
    
    # Test 1: Start zone drawing
    print("\n1. Starting zone drawing...")
    zone_manager.start_zone_drawing()
    print(f"   Drawing state: {zone_manager.is_drawing}")
    print(f"   Current points: {len(zone_manager.current_zone_points)}")
    
    # Test 2: Add some points
    print("\n2. Adding points...")
    test_points = [
        (100.0, 100.0),
        (200.0, 100.0),
        (200.0, 200.0),
        (100.0, 200.0),
        (150.0, 150.0)  # 5th point
    ]
    
    for i, point in enumerate(test_points):
        zone_manager.add_zone_point(point)
        print(f"   Added point {i+1}: {point} -> Total: {len(zone_manager.current_zone_points)}")
    
    # Test 3: Try to complete zone
    print("\n3. Completing zone...")
    print(f"   Points before completion: {len(zone_manager.current_zone_points)}")
    
    zone = zone_manager.complete_zone()
    if zone:
        print(f"   SUCCESS: Zone created with {len(zone.world_points)} points")
        print(f"   Zone ID: {zone.zone_id}")
        print(f"   Zone name: {zone.name}")
    else:
        print(f"   FAILED: Zone not created")
    
    # Test 4: Check final state
    print(f"\n4. Final state:")
    print(f"   Drawing state: {zone_manager.is_drawing}")
    print(f"   Current points: {len(zone_manager.current_zone_points)}")
    print(f"   Total zones: {len(zone_manager.zones)}")
    
    return zone is not None

if __name__ == "__main__":
    success = test_zone_drawing()
    print(f"\nTest {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)