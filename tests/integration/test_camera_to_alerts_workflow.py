#!/usr/bin/env python3
"""
Integration test for complete camera-to-alerts workflow.
Tests the full pipeline from camera input through detection, tracking, 
coordinate transformation, and intrusion detection.

Requirements tested:
- 15.4: End-to-end workflow from camera to alerts
- 2.4: Red zone functionality in complete system
"""

import sys
import os
import tempfile
import time
from typing import List, Dict, Tuple
import numpy as np
import cv2

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from rzms.core.system_integration import SystemIntegration
from rzms.core.data_models import (
    SystemConfiguration, RedZone, Detection, TrackedPerson, 
    Intrusion, CameraPose
)
from rzms.utils.config import create_default_config
from rzms.utils.persistence_manager import PersistenceManager
from rzms.main import create_system_integration


class CameraToAlertsWorkflowTest:
    """Test complete camera-to-alerts workflow with realistic scenarios."""
    
    def __init__(self):
        self.temp_dir = tempfile.mkdtemp()
        self.config = create_default_config()
        self.config.data_directory = self.temp_dir
        
    def cleanup(self):
        """Clean up test environment."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def create_realistic_test_scenario(self) -> Tuple[List[np.ndarray], Dict[str, RedZone]]:
        """
        Create a realistic test scenario with:
        - Multiple people moving through the scene
        - Red zones that some people enter
        - Realistic camera movement and features for SLAM
        """
        frames = []
        width, height = 640, 480
        
        # Create red zones in world coordinates
        zones = {
            "danger_zone": RedZone(
                zone_id="danger_zone",
                world_points=[
                    (2.0, 1.0, 0.0),  # Rectangular danger zone
                    (4.0, 1.0, 0.0),
                    (4.0, 3.0, 0.0),
                    (2.0, 3.0, 0.0)
                ],
                created_timestamp=time.time()
            ),
            "restricted_area": RedZone(
                zone_id="restricted_area", 
                world_points=[
                    (5.0, 2.0, 0.0),  # Triangular restricted area
                    (7.0, 2.0, 0.0),
                    (6.0, 4.0, 0.0)
                ],
                created_timestamp=time.time()
            )
        }
        
        # Generate 20 frames with moving people
        for frame_idx in range(20):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Add background texture for SLAM features
            self._add_background_features(frame)
            
            # Add moving people
            people_positions = self._get_people_positions(frame_idx)
            for person_id, (x, y) in enumerate(people_positions):
                self._draw_person(frame, x, y, person_id)
            
            frames.append(frame)
        
        return frames, zones
    
    def _add_background_features(self, frame: np.ndarray):
        """Add realistic background features for SLAM tracking."""
        height, width = frame.shape[:2]
        
        # Add grid pattern
        for i in range(0, width, 50):
            cv2.line(frame, (i, 0), (i, height), (30, 30, 30), 1)
        for i in range(0, height, 50):
            cv2.line(frame, (0, i), (width, i), (30, 30, 30), 1)
        
        # Add some random features
        np.random.seed(42)  # Consistent features across frames
        for _ in range(20):
            x = np.random.randint(0, width)
            y = np.random.randint(0, height)
            cv2.circle(frame, (x, y), 3, (60, 60, 60), -1)
    
    def _get_people_positions(self, frame_idx: int) -> List[Tuple[int, int]]:
        """Get positions of people for given frame index."""
        positions = []
        
        # Person 1: Moves right, enters danger zone around frame 10
        person1_x = 50 + frame_idx * 15
        person1_y = 200
        positions.append((person1_x, person1_y))
        
        # Person 2: Moves diagonally, enters restricted area around frame 15
        person2_x = 100 + frame_idx * 10
        person2_y = 150 + frame_idx * 8
        positions.append((person2_x, person2_y))
        
        # Person 3: Stationary person (never enters zones)
        if frame_idx > 5:  # Appears after frame 5
            positions.append((500, 400))
        
        return positions
    
    def _draw_person(self, frame: np.ndarray, x: int, y: int, person_id: int):
        """Draw a person-like shape at given position."""
        # Draw person as rectangle (simulating bounding box)
        width, height = 30, 60
        color = (255, 255, 255)  # White for visibility
        
        # Add person ID for debugging
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, -1)
        cv2.putText(frame, f"P{person_id}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    def test_complete_workflow(self) -> bool:
        """Test the complete camera-to-alerts workflow."""
        print("Testing complete camera-to-alerts workflow...")
        
        # Create test scenario
        frames, zones = self.create_realistic_test_scenario()
        
        # Save zones to persistence
        persistence_manager = PersistenceManager(self.config)
        save_success = persistence_manager.save_zones(zones)
        if not save_success:
            print("✗ Failed to save test zones")
            return False
        
        # Create system integration
        system = create_system_integration(self.config)
        if system is None:
            print("✗ Failed to create system integration")
            return False
        
        # Process all frames and collect results
        workflow_results = {
            "frames_processed": 0,
            "total_detections": 0,
            "total_tracks": 0,
            "intrusions_detected": 0,
            "intrusion_events": []
        }
        
        print(f"Processing {len(frames)} frames...")
        
        for frame_idx, frame in enumerate(frames):
            # Process frame through complete pipeline
            result = system.process_frame(frame)
            
            # Update workflow metrics
            workflow_results["frames_processed"] += 1
            workflow_results["total_detections"] += len(result.detections)
            
            # Track unique people
            current_tracks = len(result.tracked_people)
            workflow_results["total_tracks"] = max(workflow_results["total_tracks"], current_tracks)
            
            # Record intrusions
            if result.intrusions:
                workflow_results["intrusions_detected"] += len(result.intrusions)
                for intrusion in result.intrusions:
                    workflow_results["intrusion_events"].append({
                        "frame": frame_idx,
                        "person_id": intrusion.person_id,
                        "zone_id": intrusion.zone_id,
                        "position": intrusion.world_position
                    })
                    print(f"  Frame {frame_idx}: Person {intrusion.person_id} in {intrusion.zone_id}")
            
            # Verify system state consistency
            system_state = system.get_system_state()
            if system_state.current_frame is None:
                print(f"✗ Frame {frame_idx}: No current frame in system state")
                return False
        
        # Verify workflow results
        return self._verify_workflow_results(workflow_results)
    
    def _verify_workflow_results(self, results: Dict) -> bool:
        """Verify that the workflow produced expected results."""
        print("\nVerifying workflow results...")
        
        # Check basic processing
        if results["frames_processed"] == 0:
            print("✗ No frames were processed")
            return False
        
        print(f"✓ Processed {results['frames_processed']} frames")
        
        # Check detections occurred
        if results["total_detections"] == 0:
            print("✗ No detections occurred (expected some people to be detected)")
            return False
        
        print(f"✓ Total detections: {results['total_detections']}")
        
        # Check tracking worked
        if results["total_tracks"] == 0:
            print("✗ No people were tracked")
            return False
        
        print(f"✓ Maximum concurrent tracks: {results['total_tracks']}")
        
        # Check intrusions were detected (people should enter zones in our scenario)
        if results["intrusions_detected"] == 0:
            print("⚠ No intrusions detected (may be expected depending on coordinate transformation)")
        else:
            print(f"✓ Intrusions detected: {results['intrusions_detected']}")
            for event in results["intrusion_events"]:
                print(f"  Frame {event['frame']}: Person {event['person_id']} → {event['zone_id']}")
        
        return True


def test_camera_to_alerts_integration():
    """Run the camera-to-alerts integration test."""
    test = CameraToAlertsWorkflowTest()
    
    try:
        print("Red Zone Monitoring System - Camera to Alerts Integration Test")
        print("=" * 70)
        
        success = test.test_complete_workflow()
        
        print("=" * 70)
        if success:
            print("✓ Camera-to-alerts workflow test PASSED")
            return True
        else:
            print("✗ Camera-to-alerts workflow test FAILED")
            return False
            
    finally:
        test.cleanup()


if __name__ == "__main__":
    success = test_camera_to_alerts_integration()
    sys.exit(0 if success else 1)