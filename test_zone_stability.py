#!/usr/bin/env python3
"""
Test script to verify zones stay fixed in world coordinates when camera moves.
"""

import sys
import os
import numpy as np
import logging
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Set up debug logging
logging.basicConfig(level=logging.INFO)

from rzms.components.zone_manager import ZoneManager
from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics, CameraPose

def test_zone_stability():
    """Test that zones stay fixed in world coordinates when camera moves."""
    print("Testing zone stability with camera movement...")
    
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
        (250.0, 200.0),  # Top-left
        (350.0, 200.0),  # Top-right
        (350.0, 300.0),  # Bottom-right
        (250.0, 300.0)   # Bottom-left
    ]
    
    for point in test_points:
        zone_manager.add_zone_point(point)
    
    zone = zone_manager.complete_zone()
    print(f"   Created zone: {zone.zone_id}")
    print(f"   Zone world coordinates: {zone.world_points}")
    
    # Test 1: Get display zones with camera looking at the zone
    print("\n2. Testing zone display with camera looking at zone...")
    # Camera positioned to look at the zone (moved back and up)
    camera_pose_1 = CameraPose(
        rotation_matrix=np.eye(3),  # No rotation
        translation_vector=np.array([[0.0], [0.0], [2.0]]),  # 2m forward (camera looks back at origin)
        timestamp=0.0
    )
    
    display_zones_1 = zone_manager.get_zones_for_display(camera_pose_1)
    print(f"   Display zones with camera pose 1: {len(display_zones_1)}")
    if display_zones_1:
        print(f"   Zone image points: {display_zones_1[0].image_points}")
    
    # Test 2: Get display zones with camera moved to different position
    print("\n3. Testing zone display with camera moved...")
    # Camera moved to a different position but still looking at the zone
    camera_pose_2 = CameraPose(
        rotation_matrix=np.eye(3),  # No rotation
        translation_vector=np.array([[1.0], [0.0], [2.0]]),  # 1m right, 2m forward
        timestamp=1.0
    )
    
    display_zones_2 = zone_manager.get_zones_for_display(camera_pose_2)
    print(f"   Display zones with camera pose 2: {len(display_zones_2)}")
    if display_zones_2:
        print(f"   Zone image points: {display_zones_2[0].image_points}")
    
    # Test 3: Verify world coordinates haven't changed
    print("\n4. Verifying world coordinates remain constant...")
    zones_after = zone_manager.get_all_zones()
    if zones_after:
        zone_after = zones_after[0]
        print(f"   World coordinates after camera movement: {zone_after.world_points}")
        
        # Check if world coordinates are the same
        world_coords_same = zone.world_points == zone_after.world_points
        print(f"   World coordinates unchanged: {world_coords_same}")
        
        # Check if display coordinates changed (they should change when camera moves)
        if display_zones_1 and display_zones_2:
            display_coords_changed = display_zones_1[0].image_points != display_zones_2[0].image_points
            print(f"   Display coordinates changed with camera movement: {display_coords_changed}")
            
            return world_coords_same and display_coords_changed
    
    return False

if __name__ == "__main__":
    success = test_zone_stability()
    print(f"\nTest {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)