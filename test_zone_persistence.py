#!/usr/bin/env python3
"""
Test script to verify zone persistence and visibility.
"""

import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rzms.components.zone_manager import ZoneManager
from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics

def test_zone_persistence():
    """Test that zones are saved and loaded correctly."""
    print("Testing zone persistence...")
    
    # Clean up any existing zones file
    if os.path.exists("zones.json"):
        os.remove("zones.json")
        print("   Removed existing zones.json")
    
    # Create test components
    intrinsics = CameraIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0, 
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0]
    )
    transformer = CoordinateTransformer(intrinsics)
    
    # Test 1: Create and save a zone
    print("\n1. Creating and saving zone...")
    zone_manager1 = ZoneManager(transformer)
    
    zone_manager1.start_zone_drawing()
    test_points = [
        (250.0, 200.0),
        (350.0, 200.0),
        (350.0, 300.0),
        (250.0, 300.0)
    ]
    
    for point in test_points:
        zone_manager1.add_zone_point(point)
    
    zone = zone_manager1.complete_zone()
    print(f"   Created zone: {zone.zone_id}")
    print(f"   Zones in manager 1: {len(zone_manager1.get_all_zones())}")
    
    # Check if zones.json was created
    zones_file_exists = os.path.exists("zones.json")
    print(f"   zones.json created: {zones_file_exists}")
    
    # Test 2: Create new zone manager and check if zones are loaded
    print("\n2. Creating new zone manager (should auto-load zones)...")
    zone_manager2 = ZoneManager(transformer)
    
    loaded_zones = zone_manager2.get_all_zones()
    print(f"   Zones loaded in manager 2: {len(loaded_zones)}")
    
    if loaded_zones:
        loaded_zone = loaded_zones[0]
        print(f"   Loaded zone ID: {loaded_zone.zone_id}")
        print(f"   Loaded zone points: {loaded_zone.world_points}")
    
    # Test 3: Check zone visibility
    print("\n3. Testing zone visibility...")
    display_zones = zone_manager2.get_zones_for_display(None)  # No camera pose
    print(f"   Display zones: {len(display_zones)}")
    
    if display_zones:
        print(f"   Zone image points: {display_zones[0].image_points}")
        print(f"   Zone is complete: {display_zones[0].is_complete}")
    
    # Clean up
    if os.path.exists("zones.json"):
        os.remove("zones.json")
        print("\n   Cleaned up zones.json")
    
    return (zones_file_exists and 
            len(loaded_zones) > 0 and 
            len(display_zones) > 0)

if __name__ == "__main__":
    success = test_zone_persistence()
    print(f"\nTest {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)