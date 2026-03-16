#!/usr/bin/env python3
"""
Test script to verify intrusion detection works correctly.
"""

import sys
import os
import numpy as np
import logging
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Set up debug logging
logging.basicConfig(level=logging.DEBUG)

from rzms.components.zone_manager import ZoneManager
from rzms.components.zone_monitor import ZoneMonitor
from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics, TrackedPerson, Detection, CameraPose

def test_intrusion_detection():
    """Test the intrusion detection functionality."""
    print("Testing intrusion detection...")
    
    # Create test components
    intrinsics = CameraIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0, 
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0]
    )
    transformer = CoordinateTransformer(intrinsics)
    zone_manager = ZoneManager(transformer)
    zone_monitor = ZoneMonitor(confirmation_frames=1)  # Immediate detection for testing
    
    # Create a test zone
    print("\n1. Creating test zone...")
    zone_manager.start_zone_drawing()
    
    # Add points for a square zone around the center
    test_points = [
        (250.0, 200.0),  # Top-left
        (350.0, 200.0),  # Top-right
        (350.0, 300.0),  # Bottom-right
        (250.0, 300.0)   # Bottom-left
    ]
    
    for point in test_points:
        zone_manager.add_zone_point(point)
    
    zone = zone_manager.complete_zone()
    print(f"   Created zone: {zone.zone_id} with {len(zone.world_points)} world points")
    print(f"   Zone world coordinates: {zone.world_points}")
    
    # Create a test person inside the zone
    print("\n2. Creating test person inside zone...")
    
    # Create a detection at the center of the zone (should be inside)
    detection = Detection(
        bbox=(295, 235, 15, 30),  # Small bbox at center of zone (x, y, width, height)
        confidence=0.9
    )
    
    # Create tracked person
    tracked_person = TrackedPerson(
        track_id=1,
        detection=detection,
        world_position=None  # Will be calculated
    )
    
    # Calculate world position for the person (simulate what tracker does)
    # Use bottom center of bbox for ground plane projection
    image_point = detection.bottom_center  # (302.5, 265)
    print(f"   Person image position (bottom center): {image_point}")
    
    # Convert to world coordinates using same method as zone creation
    proc_x, proc_y = transformer.display_to_processing_coords(image_point[0], image_point[1])
    world_x = (proc_x - 320) * 0.01  # Same conversion as zone creation
    world_y = (proc_y - 240) * 0.01
    world_z = 0.0
    
    tracked_person.world_position = (world_x, world_y, world_z)
    print(f"   Person world position: {tracked_person.world_position}")
    
    # Test intrusion detection
    print("\n3. Testing intrusion detection...")
    zones = [zone]
    tracked_people = [tracked_person]
    
    intrusions = zone_monitor.check_intrusions(tracked_people, zones)
    
    print(f"   Detected intrusions: {len(intrusions)}")
    if intrusions:
        for intrusion in intrusions:
            print(f"   - Person {intrusion.person_id} in zone {intrusion.zone_id}")
            print(f"   - Intrusion position: {intrusion.world_position}")
            print(f"   - Confidence frames: {intrusion.confidence_frames}")
            print(f"   - Timestamp: {intrusion.timestamp}")
    
    # Test person outside zone
    print("\n4. Testing person outside zone...")
    
    # Create detection far from the zone
    outside_detection = Detection(
        bbox=(100, 100, 20, 40),  # Far from zone (x, y, width, height)
        confidence=0.9
    )
    
    outside_person = TrackedPerson(
        track_id=2,
        detection=outside_detection,
        world_position=None
    )
    
    # Calculate world position for outside person
    outside_image_point = outside_detection.bottom_center
    proc_x, proc_y = transformer.display_to_processing_coords(outside_image_point[0], outside_image_point[1])
    world_x = (proc_x - 320) * 0.01
    world_y = (proc_y - 240) * 0.01
    world_z = 0.0
    
    outside_person.world_position = (world_x, world_y, world_z)
    print(f"   Outside person world position: {outside_person.world_position}")
    
    outside_intrusions = zone_monitor.check_intrusions([outside_person], zones)
    print(f"   Detected intrusions for outside person: {len(outside_intrusions)}")
    
    return len(intrusions) > 0 and len(outside_intrusions) == 0

if __name__ == "__main__":
    success = test_intrusion_detection()
    print(f"\nTest {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)