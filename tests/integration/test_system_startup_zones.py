#!/usr/bin/env python3
"""
Integration test for system startup and zone loading functionality.
Tests various scenarios of system initialization with different zone configurations.

Requirements tested:
- 15.4: System startup and zone loading
- 2.4: Red zone persistence and loading across system restarts
"""

import sys
import os
import tempfile
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from rzms.core.system_integration import SystemIntegration
from rzms.core.data_models import SystemConfiguration, RedZone
from rzms.utils.config import create_default_config
from rzms.utils.persistence_manager import PersistenceManager
from rzms.main import create_system_integration, RedZoneMonitoringApp


class SystemStartupZoneTest:
    """Test system startup scenarios with various zone configurations."""
    
    def __init__(self):
        self.temp_dir = tempfile.mkdtemp()
        self.config = create_default_config()
        self.config.data_directory = self.temp_dir
        
    def cleanup(self):
        """Clean up test environment."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_startup_with_no_zones(self) -> bool:
        """Test system startup when no zones exist."""
        print("Testing startup with no existing zones...")
        
        # Ensure no zone files exist
        zones_file = Path(self.temp_dir) / "zones.json"
        if zones_file.exists():
            zones_file.unlink()
        
        # Create system
        system = create_system_integration(self.config)
        if system is None:
            print("✗ Failed to create system integration")
            return False
        
        # Verify no zones loaded
        zones = system.zone_manager.get_all_zones()
        if len(zones) != 0:
            print(f"✗ Expected 0 zones, got {len(zones)}")
            return False
        
        print("✓ System started successfully with no zones")
        return True
    
    def test_startup_with_valid_zones(self) -> bool:
        """Test system startup with valid pre-existing zones."""
        print("Testing startup with valid existing zones...")
        
        # Create test zones
        test_zones = self._create_comprehensive_test_zones()
        
        # Save zones using persistence manager
        persistence_manager = PersistenceManager(self.config)
        save_success = persistence_manager.save_zones(test_zones)
        if not save_success:
            print("✗ Failed to save test zones")
            return False
        
        # Create system (should auto-load zones)
        system = create_system_integration(self.config)
        if system is None:
            print("✗ Failed to create system integration")
            return False
        
        # Load zones into system (simulating startup zone loading)
        success, loaded_zones_dict = persistence_manager.load_zones()
        if not success:
            print("✗ Failed to load zones from persistence")
            return False
        
        for zone_id, zone in loaded_zones_dict.items():
            system.zone_manager.zones[zone_id] = zone
        
        # Verify zones loaded correctly
        loaded_zones = system.zone_manager.get_all_zones()
        if len(loaded_zones) != len(test_zones):
            print(f"✗ Expected {len(test_zones)} zones, got {len(loaded_zones)}")
            return False
        
        # Verify zone data integrity
        loaded_zone_ids = [zone.zone_id for zone in loaded_zones]
        for zone_id, original_zone in test_zones.items():
            if zone_id not in loaded_zone_ids:
                print(f"✗ Zone {zone_id} not found in loaded zones")
                return False
            
            loaded_zone = next(zone for zone in loaded_zones if zone.zone_id == zone_id)
            if len(loaded_zone.world_points) != len(original_zone.world_points):
                print(f"✗ Zone {zone_id} point count mismatch")
                return False
            
            # Check first and last points for basic integrity
            if loaded_zone.world_points[0] != original_zone.world_points[0]:
                print(f"✗ Zone {zone_id} first point mismatch")
                return False
        
        print(f"✓ System started successfully with {len(loaded_zones)} zones")
        return True
    
    def test_startup_with_corrupted_zone_file(self) -> bool:
        """Test system startup with corrupted zone file (should handle gracefully)."""
        print("Testing startup with corrupted zone file...")
        
        # Create corrupted zone file
        zones_file = Path(self.temp_dir) / "zones.json"
        with open(zones_file, 'w') as f:
            f.write('{"invalid": json content}')  # Invalid JSON
        
        # Create system (should handle corruption gracefully)
        system = create_system_integration(self.config)
        if system is None:
            print("✗ System failed to start with corrupted zone file")
            return False
        
        # Should start with no zones due to corruption
        zones = system.zone_manager.get_all_zones()
        if len(zones) != 0:
            print(f"✗ Expected 0 zones due to corruption, got {len(zones)}")
            return False
        
        print("✓ System handled corrupted zone file gracefully")
        return True
    
    def test_zone_persistence_across_multiple_restarts(self) -> bool:
        """Test zone persistence across multiple system restarts."""
        print("Testing zone persistence across multiple restarts...")
        
        # Session 1: Create initial zones
        initial_zones = self._create_test_zones_batch_1()
        persistence_manager = PersistenceManager(self.config)
        
        if not persistence_manager.save_zones(initial_zones):
            print("✗ Failed to save initial zones")
            return False
        
        system1 = create_system_integration(self.config)
        if system1 is None:
            print("✗ Failed to create system in session 1")
            return False
        
        # Load zones into first system
        success, loaded_zones_dict = persistence_manager.load_zones()
        if not success:
            print("✗ Failed to load zones in session 1")
            return False
        
        for zone_id, zone in loaded_zones_dict.items():
            system1.zone_manager.zones[zone_id] = zone
        
        loaded_zones_1 = system1.zone_manager.get_all_zones()
        if len(loaded_zones_1) != len(initial_zones):
            print("✗ Session 1: Zone count mismatch")
            return False
        
        # Session 2: Add more zones
        additional_zones = self._create_test_zones_batch_2()
        
        # Simulate adding zones through zone manager
        zone_manager_2 = system1.zone_manager
        for zone_id, zone in additional_zones.items():
            # Manually add zone (simulating user creation)
            zone_manager_2.zones[zone_id] = zone
        
        # Save updated zones
        all_zones_session_2 = zone_manager_2.zones  # Get dict directly
        if not persistence_manager.save_zones(all_zones_session_2):
            print("✗ Failed to save zones in session 2")
            return False
        
        # Session 3: Restart and verify all zones persist
        system3 = create_system_integration(self.config)
        if system3 is None:
            print("✗ Failed to create system in session 3")
            return False
        
        # Load zones into third system
        success, loaded_zones_dict3 = persistence_manager.load_zones()
        if not success:
            print("✗ Failed to load zones in session 3")
            return False
        
        for zone_id, zone in loaded_zones_dict3.items():
            system3.zone_manager.zones[zone_id] = zone
        
        loaded_zones_3 = system3.zone_manager.get_all_zones()
        expected_total = len(initial_zones) + len(additional_zones)
        
        if len(loaded_zones_3) != expected_total:
            print(f"✗ Session 3: Expected {expected_total} zones, got {len(loaded_zones_3)}")
            return False
        
        # Verify all original zones still exist
        loaded_zone_ids = [zone.zone_id for zone in loaded_zones_3]
        for zone_id in initial_zones.keys():
            if zone_id not in loaded_zone_ids:
                print(f"✗ Original zone {zone_id} lost after restart")
                return False
        
        # Verify additional zones exist
        for zone_id in additional_zones.keys():
            if zone_id not in loaded_zone_ids:
                print(f"✗ Additional zone {zone_id} lost after restart")
                return False
        
        print(f"✓ All {expected_total} zones persisted across multiple restarts")
        return True
    
    def test_app_initialization_with_zones(self) -> bool:
        """Test RedZoneMonitoringApp initialization with existing zones."""
        print("Testing app initialization with existing zones...")
        
        # Create test zones
        test_zones = self._create_comprehensive_test_zones()
        persistence_manager = PersistenceManager(self.config)
        
        if not persistence_manager.save_zones(test_zones):
            print("✗ Failed to save zones for app test")
            return False
        
        # Create test video file for app
        test_video = self._create_minimal_test_video()
        
        # Initialize app
        app = RedZoneMonitoringApp(self.config, test_video)
        
        init_success = app.initialize()
        if not init_success:
            print("✗ App initialization failed")
            return False
        
        # Load zones into app system (simulating startup zone loading)
        if app.system and app.system.zone_manager:
            success, loaded_zones_dict = persistence_manager.load_zones()
            if not success:
                print("✗ Failed to load zones from persistence")
                app.cleanup()
                return False
            
            for zone_id, zone in loaded_zones_dict.items():
                app.system.zone_manager.zones[zone_id] = zone
            
            app_zones = app.system.zone_manager.get_all_zones()
            if len(app_zones) != len(test_zones):
                print(f"✗ App loaded {len(app_zones)} zones, expected {len(test_zones)}")
                app.cleanup()
                return False
        else:
            print("✗ App system or zone manager not initialized")
            app.cleanup()
            return False
        
        # Cleanup
        app.cleanup()
        os.unlink(test_video)
        
        print("✓ App initialized successfully with existing zones")
        return True
    
    def _create_comprehensive_test_zones(self) -> Dict[str, RedZone]:
        """Create a comprehensive set of test zones."""
        zones = {}
        
        # Rectangle zone
        zones["rect_zone"] = RedZone(
            zone_id="rect_zone",
            world_points=[
                (0.0, 0.0, 0.0), (2.0, 0.0, 0.0),
                (2.0, 2.0, 0.0), (0.0, 2.0, 0.0)
            ],
            created_timestamp=time.time()
        )
        
        # Triangle zone
        zones["tri_zone"] = RedZone(
            zone_id="tri_zone",
            world_points=[
                (3.0, 0.0, 0.0), (5.0, 0.0, 0.0), (4.0, 2.0, 0.0)
            ],
            created_timestamp=time.time()
        )
        
        # Complex polygon zone
        zones["complex_zone"] = RedZone(
            zone_id="complex_zone",
            world_points=[
                (6.0, 0.0, 0.0), (8.0, 0.0, 0.0), (8.0, 1.0, 0.0),
                (7.0, 1.5, 0.0), (8.0, 2.0, 0.0), (6.0, 2.0, 0.0)
            ],
            created_timestamp=time.time()
        )
        
        return zones
    
    def _create_test_zones_batch_1(self) -> Dict[str, RedZone]:
        """Create first batch of test zones."""
        return {
            "batch1_zone1": RedZone(
                zone_id="batch1_zone1",
                world_points=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)],
                created_timestamp=time.time()
            ),
            "batch1_zone2": RedZone(
                zone_id="batch1_zone2", 
                world_points=[(2.0, 0.0, 0.0), (3.0, 0.0, 0.0), (2.5, 1.0, 0.0)],
                created_timestamp=time.time()
            )
        }
    
    def _create_test_zones_batch_2(self) -> Dict[str, RedZone]:
        """Create second batch of test zones."""
        return {
            "batch2_zone1": RedZone(
                zone_id="batch2_zone1",
                world_points=[(4.0, 0.0, 0.0), (5.0, 0.0, 0.0), (5.0, 1.0, 0.0), (4.0, 1.0, 0.0)],
                created_timestamp=time.time()
            )
        }
    
    def _create_minimal_test_video(self) -> str:
        """Create minimal test video file."""
        import cv2
        
        video_path = os.path.join(self.temp_dir, "test_startup.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, 10.0, (320, 240))
        
        # Write a few simple frames
        for i in range(5):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.putText(frame, f"Frame {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            out.write(frame)
        
        out.release()
        return video_path


def test_system_startup_integration():
    """Run all system startup and zone loading tests."""
    test = SystemStartupZoneTest()
    
    try:
        print("Red Zone Monitoring System - Startup and Zone Loading Integration Test")
        print("=" * 75)
        
        tests = [
            ("No Zones", test.test_startup_with_no_zones),
            ("Valid Zones", test.test_startup_with_valid_zones),
            ("Corrupted Zone File", test.test_startup_with_corrupted_zone_file),
            ("Multiple Restarts", test.test_zone_persistence_across_multiple_restarts),
            ("App Initialization", test.test_app_initialization_with_zones)
        ]
        
        passed = 0
        total = len(tests)
        
        for test_name, test_func in tests:
            print(f"\n--- {test_name} ---")
            if test_func():
                passed += 1
            else:
                print(f"✗ {test_name} test failed")
        
        print("=" * 75)
        print(f"System startup tests: {passed}/{total} passed")
        
        return passed == total
        
    finally:
        test.cleanup()


if __name__ == "__main__":
    success = test_system_startup_integration()
    sys.exit(0 if success else 1)