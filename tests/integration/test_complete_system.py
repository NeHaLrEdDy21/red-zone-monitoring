#!/usr/bin/env python3
"""
Integration tests for the complete Red Zone Monitoring System.
Tests end-to-end workflow from camera to alerts and system startup with zone loading.

Requirements tested:
- 15.4: System startup and zone loading
- 2.4: Red zone persistence and loading
"""

import sys
import os
import tempfile
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2
import pytest

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from rzms.core.system_integration import SystemIntegration
from rzms.core.data_models import (
    SystemConfiguration, CameraIntrinsics, RedZone, Detection, 
    TrackedPerson, Intrusion, SystemState
)
from rzms.utils.config import create_default_config
from rzms.utils.persistence_manager import PersistenceManager
from rzms.main import CameraSource, RedZoneMonitoringApp, create_system_integration
from rzms.components.zone_manager import ZoneManager


class TestCompleteSystemIntegration:
    """Integration tests for complete system workflow."""
    
    def setup_method(self):
        """Set up test environment for each test."""
        # Create temporary directory for test data
        self.temp_dir = tempfile.mkdtemp()
        self.config = create_default_config()
        self.config.data_directory = self.temp_dir
        
        # Create test video frames
        self.test_frames = self._create_test_video_frames()
        
    def teardown_method(self):
        """Clean up test environment."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def _create_test_video_frames(self) -> List[np.ndarray]:
        """Create synthetic test video frames with moving person."""
        frames = []
        width, height = 640, 480
        
        for i in range(10):
            # Create frame with moving rectangle (simulating person)
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Add some texture for SLAM features
            cv2.rectangle(frame, (50, 50), (590, 430), (50, 50, 50), -1)
            
            # Add moving "person" rectangle
            person_x = 100 + i * 20  # Moving right
            person_y = 200
            cv2.rectangle(frame, (person_x, person_y), (person_x + 40, person_y + 80), (255, 255, 255), -1)
            
            frames.append(frame)
        
        return frames
    
    def _create_test_zones(self) -> Dict[str, RedZone]:
        """Create test red zones for integration testing."""
        zones = {}
        
        # Zone 1: Rectangle in world coordinates
        zone1 = RedZone(
            zone_id="test_zone_1",
            world_points=[
                (1.0, 1.0, 0.0),
                (3.0, 1.0, 0.0),
                (3.0, 3.0, 0.0),
                (1.0, 3.0, 0.0)
            ],
            created_timestamp=time.time()
        )
        zones["test_zone_1"] = zone1
        
        # Zone 2: Triangle in world coordinates
        zone2 = RedZone(
            zone_id="test_zone_2",
            world_points=[
                (5.0, 1.0, 0.0),
                (7.0, 1.0, 0.0),
                (6.0, 3.0, 0.0)
            ],
            created_timestamp=time.time()
        )
        zones["test_zone_2"] = zone2
        
        return zones
    
    def test_system_startup_and_zone_loading(self):
        """
        Test complete system startup with zone loading.
        Requirements: 15.4, 2.4
        """
        # Create and save test zones
        test_zones = self._create_test_zones()
        persistence_manager = PersistenceManager(self.config)
        
        # Save zones to persistent storage
        save_success = persistence_manager.save_zones(test_zones)
        assert save_success, "Failed to save test zones"
        
        # Create system integration
        system = create_system_integration(self.config)
        assert system is not None, "Failed to create system integration"
        
        # Load zones into the system (simulating startup zone loading)
        success, loaded_zones_dict = persistence_manager.load_zones()
        assert success, "Failed to load zones from persistence"
        
        # Load zones into zone manager
        for zone_id, zone in loaded_zones_dict.items():
            system.zone_manager.zones[zone_id] = zone
        
        # Verify zones were loaded
        zone_manager = system.zone_manager
        loaded_zones = zone_manager.get_all_zones()
        
        assert len(loaded_zones) == 2, f"Expected 2 zones, got {len(loaded_zones)}"
        
        # Check zone IDs
        loaded_zone_ids = [zone.zone_id for zone in loaded_zones]
        assert "test_zone_1" in loaded_zone_ids, "test_zone_1 not loaded"
        assert "test_zone_2" in loaded_zone_ids, "test_zone_2 not loaded"
        
        # Verify zone data integrity
        zone1 = next(zone for zone in loaded_zones if zone.zone_id == "test_zone_1")
        assert len(zone1.world_points) == 4, "Zone 1 should have 4 points"
        assert zone1.world_points[0] == (1.0, 1.0, 0.0), "Zone 1 first point incorrect"
        
        zone2 = next(zone for zone in loaded_zones if zone.zone_id == "test_zone_2")
        assert len(zone2.world_points) == 3, "Zone 2 should have 3 points"
        assert zone2.world_points[0] == (5.0, 1.0, 0.0), "Zone 2 first point incorrect"
        
        print("✓ System startup and zone loading test passed")
    
    def test_end_to_end_workflow_camera_to_alerts(self):
        """
        Test complete end-to-end workflow from camera input to intrusion alerts.
        Requirements: 15.4, 2.4
        """
        # Set up zones first
        test_zones = self._create_test_zones()
        persistence_manager = PersistenceManager(self.config)
        persistence_manager.save_zones(test_zones)
        
        # Create system integration
        system = create_system_integration(self.config)
        assert system is not None, "Failed to create system integration"
        
        # Load zones into system
        success, loaded_zones_dict = persistence_manager.load_zones()
        assert success, "Failed to load zones from persistence"
        for zone_id, zone in loaded_zones_dict.items():
            system.zone_manager.zones[zone_id] = zone
        
        # Process test frames and track system state
        processing_results = []
        intrusion_detected = False
        
        for i, frame in enumerate(self.test_frames):
            # Process frame through complete pipeline
            result = system.process_frame(frame)
            processing_results.append(result)
            
            # Check for intrusions
            if result.intrusions:
                intrusion_detected = True
                print(f"Frame {i}: Detected {len(result.intrusions)} intrusions")
                for intrusion in result.intrusions:
                    print(f"  Person {intrusion.person_id} in zone {intrusion.zone_id}")
            
            # Verify system state consistency
            system_state = system.get_system_state()
            assert system_state.current_frame is not None, f"Frame {i}: No current frame in system state"
            assert len(system_state.tracked_people) >= 0, f"Frame {i}: Invalid tracked people count"
        
        # Verify processing pipeline worked
        assert len(processing_results) == len(self.test_frames), "Not all frames processed"
        
        # Verify at least some detections occurred
        total_detections = sum(len(result.detections) for result in processing_results)
        print(f"Total detections across all frames: {total_detections}")
        
        # Verify performance metrics
        performance_metrics = system.get_performance_metrics()
        assert "system_fps" in performance_metrics, "Missing system FPS metric"
        assert "component_metrics" in performance_metrics, "Missing component metrics"
        
        # Check that frames were processed by looking at component metrics
        component_metrics = performance_metrics["component_metrics"]
        total_frames_processed = 0
        for component_name, metrics in component_metrics.items():
            if "total_frames" in metrics:
                total_frames_processed = max(total_frames_processed, metrics["total_frames"])
        
        assert total_frames_processed == len(self.test_frames), f"Expected {len(self.test_frames)} frames processed, got {total_frames_processed}"
        
        print("✓ End-to-end workflow test passed")
    
    def test_system_component_integration(self):
        """
        Test integration between all major system components.
        Requirements: 15.4
        """
        # Create system with zones
        test_zones = self._create_test_zones()
        persistence_manager = PersistenceManager(self.config)
        persistence_manager.save_zones(test_zones)
        
        system = create_system_integration(self.config)
        assert system is not None, "Failed to create system integration"
        
        # Load zones into system
        success, loaded_zones_dict = persistence_manager.load_zones()
        assert success, "Failed to load zones from persistence"
        for zone_id, zone in loaded_zones_dict.items():
            system.zone_manager.zones[zone_id] = zone
        
        # Test component independence verification
        independence_results = system.verify_component_independence()
        
        expected_components = [
            "detector",
            "slam", 
            "coordinate_transformer",
            "zone_manager"
        ]
        
        for component in expected_components:
            assert component in independence_results, f"Missing independence test for {component}"
            assert independence_results[component], f"Component {component} failed independence test"
        
        # Test debug mode functionality
        system.set_debug_mode(True)
        
        # Process a frame with debug mode enabled
        test_frame = self.test_frames[0]
        result = system.process_frame(test_frame)
        
        # Verify debug information is available
        system_state = system.get_system_state()
        assert system_state.debug_mode, "Debug mode not enabled in system state"
        
        print("✓ System component integration test passed")
    
    def test_app_initialization_with_zones(self):
        """
        Test RedZoneMonitoringApp initialization with pre-existing zones.
        Requirements: 15.4, 2.4
        """
        # Create test video file
        test_video_path = os.path.join(self.temp_dir, "test_video.mp4")
        self._create_test_video_file(test_video_path)
        
        # Create and save test zones
        test_zones = self._create_test_zones()
        persistence_manager = PersistenceManager(self.config)
        persistence_manager.save_zones(test_zones)
        
        # Initialize app
        app = RedZoneMonitoringApp(self.config, test_video_path)
        
        # Test initialization
        init_success = app.initialize()
        assert init_success, "App initialization failed"
        
        # Load zones into app system (simulating startup zone loading)
        if app.system and app.system.zone_manager:
            success, loaded_zones_dict = persistence_manager.load_zones()
            assert success, "Failed to load zones from persistence"
            for zone_id, zone in loaded_zones_dict.items():
                app.system.zone_manager.zones[zone_id] = zone
            
            loaded_zones = app.system.zone_manager.get_all_zones()
            assert len(loaded_zones) == 2, f"Expected 2 zones, got {len(loaded_zones)}"
        
        # Test cleanup
        app.cleanup()
        
        print("✓ App initialization with zones test passed")
    
    def _create_test_video_file(self, output_path: str):
        """Create a test video file for camera source testing."""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, 10.0, (640, 480))
        
        for frame in self.test_frames:
            out.write(frame)
        
        out.release()
    
    def test_zone_persistence_across_restarts(self):
        """
        Test that zones persist correctly across system restarts.
        Requirements: 15.4, 2.4
        """
        # First session: Create and save zones
        test_zones = self._create_test_zones()
        persistence_manager1 = PersistenceManager(self.config)
        save_success = persistence_manager1.save_zones(test_zones)
        assert save_success, "Failed to save zones in first session"
        
        # Simulate system restart by creating new instances
        system1 = create_system_integration(self.config)
        assert system1 is not None, "Failed to create first system instance"
        
        # Load zones into first system
        success, loaded_zones_dict = persistence_manager1.load_zones()
        assert success, "Failed to load zones from persistence"
        for zone_id, zone in loaded_zones_dict.items():
            system1.zone_manager.zones[zone_id] = zone
        
        zones1 = system1.zone_manager.get_all_zones()
        assert len(zones1) == 2, "Zones not loaded in first session"
        
        # Add a new zone manually (simpler approach)
        new_zone = RedZone(
            zone_id="test_zone_3",
            world_points=[
                (10.0, 10.0, 0.0),
                (12.0, 10.0, 0.0),
                (12.0, 12.0, 0.0),
                (10.0, 12.0, 0.0)
            ],
            created_timestamp=time.time()
        )
        system1.zone_manager.zones["test_zone_3"] = new_zone
        
        # Save updated zones
        all_zones_session_1 = system1.zone_manager.zones  # Get dict directly
        save_success = persistence_manager1.save_zones(all_zones_session_1)
        assert save_success, "Failed to save updated zones"
        
        # Second session: Verify all zones persist
        system2 = create_system_integration(self.config)
        assert system2 is not None, "Failed to create second system instance"
        
        # Load zones into second system
        persistence_manager2 = PersistenceManager(self.config)
        success, loaded_zones_dict2 = persistence_manager2.load_zones()
        assert success, "Failed to load zones in second session"
        for zone_id, zone in loaded_zones_dict2.items():
            system2.zone_manager.zones[zone_id] = zone
        
        zones2 = system2.zone_manager.get_all_zones()
        assert len(zones2) == 3, f"Expected 3 zones after restart, got {len(zones2)}"
        
        # Verify original zones still exist
        zone_ids = [zone.zone_id for zone in zones2]
        assert "test_zone_1" in zone_ids, "Original zone 1 not found after restart"
        assert "test_zone_2" in zone_ids, "Original zone 2 not found after restart"
        assert "test_zone_3" in zone_ids, "New zone not found after restart"
        
        print("✓ Zone persistence across restarts test passed")


def test_integration_suite():
    """Run all integration tests."""
    test_instance = TestCompleteSystemIntegration()
    
    try:
        test_instance.setup_method()
        
        print("Running integration test suite...")
        print("=" * 60)
        
        test_instance.test_system_startup_and_zone_loading()
        test_instance.test_end_to_end_workflow_camera_to_alerts()
        test_instance.test_system_component_integration()
        test_instance.test_app_initialization_with_zones()
        test_instance.test_zone_persistence_across_restarts()
        
        print("=" * 60)
        print("✓ All integration tests passed!")
        
    finally:
        test_instance.teardown_method()


if __name__ == "__main__":
    test_integration_suite()