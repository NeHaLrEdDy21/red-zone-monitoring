#!/usr/bin/env python3
"""
Test script to debug zone visibility issues.
"""

import sys
import os
import numpy as np
import logging
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Set up debug logging
logging.basicConfig(level=logging.DEBUG)

from rzms.components.zone_manager import ZoneManager
from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics, CameraPose

def test_zone_visibility():
    """Test zone visibility with different camera poses."""
    print("Testing zone visibility...")
    
    # Create test components
    intrinsics = CameraIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0, 
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0]
    )
    transformer = CoordinateTransformer(intrinsics)
    zone_manager = ZoneManager(transformer)
    
    # Create a test zone
    print("\n1. Creating test zone...")
    zone_manager.start_zone_drawing()
    
    # Add points for a square zone
    test_points = [
        (300.0, 220.0),  # Near center
        (340.0, 220.0),  
        (340.0, 260.0),  
        (300.0, 260.0)   
    ]
    
    for point in test_points:
        zone_manager.add_zone_point(point)
    
    zone = zone_manager.complete_zone()
    print(f"   Created zone: {zone.zone_id}")
    print(f"   Zone world coordinates: {zone.world_points}")
    
    # Test 1: No camera pose (should use fallback)
    print("\n2. Testing zone display with no camera pose...")
    display_zones_none = zone_manager.get_zones_for_display(None)
    print(f"   Display zones (no pose): {len(display_zones_none)}")
    if display_zones_none:
        print(f"   Zone image points: {display_zones_none[0].image_points}")
    
    # Test 2: Identity camera pose
    print("\n3. Testing zone display with identity camera pose...")
    identity_pose = CameraPose(
        rotation_matrix=np.eye(3),
        translation_vector=np.zeros((3, 1)),
        timestamp=0.0
    )
    
    display_zones_identity = zone_manager.get_zones_for_display(identity_pose)
    print(f"   Display zones (identity): {len(display_zones_identity)}")
    if display_zones_identity:
        print(f"   Zone image points: {display_zones_identity[0].image_points}")
    
    # Test 3: Camera positioned to see the zone
    print("\n4. Testing zone display with camera positioned to see zone...")
    # Camera moved back so it can see the ground plane
    viewing_pose = CameraPose(
        rotation_matrix=np.eye(3),
        translation_vector=np.array([[0.0], [0.0], [1.0]]),  # 1m forward
        timestamp=0.0
    )
    
    display_zones_viewing = zone_manager.get_zones_for_display(viewing_pose)
    print(f"   Display zones (viewing): {len(display_zones_viewing)}")
    if display_zones_viewing:
        print(f"   Zone image points: {display_zones_viewing[0].image_points}")
    
    # Test 4: Check all zones
    print("\n5. Checking all stored zones...")
    all_zones = zone_manager.get_all_zones()
    print(f"   Total stored zones: {len(all_zones)}")
    for z in all_zones:
        print(f"   - Zone {z.zone_id}: {len(z.world_points)} points")
    
    return len(display_zones_none) > 0 or len(display_zones_viewing) > 0

if __name__ == "__main__":
    success = test_zone_visibility()
    print(f"\nTest {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)