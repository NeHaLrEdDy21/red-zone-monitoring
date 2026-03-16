"""
Property-based tests for configuration management and data persistence.

Tests Properties 16 and 17 from the design document:
- Property 16: Configuration Management
- Property 17: Data Persistence and Logging

These tests validate that configuration parameters are handled correctly,
persistence operations work reliably, and logging functions as expected.
"""

import pytest
import tempfile
import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from hypothesis import given, strategies as st, assume, settings
from hypothesis.strategies import composite

from rzms.core.data_models import SystemConfiguration, CameraIntrinsics, RedZone
from rzms.utils.config import ConfigurationManager, load_config, save_config, create_default_config
from rzms.utils.persistence_manager import PersistenceManager
from rzms.utils.logging_manager import LoggingManager, EventType, SystemEvent


# Strategy generators for property tests
@composite
def camera_intrinsics_strategy(draw):
    """Generate valid camera intrinsics."""
    fx = draw(st.floats(min_value=100.0, max_value=2000.0))
    fy = draw(st.floats(min_value=100.0, max_value=2000.0))
    cx = draw(st.floats(min_value=50.0, max_value=1000.0))
    cy = draw(st.floats(min_value=50.0, max_value=1000.0))
    distortion_coeffs = draw(st.lists(
        st.floats(min_value=-1.0, max_value=1.0),
        min_size=5, max_size=5
    ))
    
    return CameraIntrinsics(
        fx=fx, fy=fy, cx=cx, cy=cy,
        distortion_coeffs=np.array(distortion_coeffs)
    )


@composite
def system_configuration_strategy(draw):
    """Generate valid system configuration."""
    camera_intrinsics = draw(camera_intrinsics_strategy())
    
    return SystemConfiguration(
        camera_intrinsics=camera_intrinsics,
        yolo_confidence_threshold=draw(st.floats(min_value=0.1, max_value=0.9)),
        slam_min_matches=draw(st.integers(min_value=10, max_value=200)),
        slam_recovery_attempts=draw(st.integers(min_value=1, max_value=10)),
        zone_confirmation_frames=draw(st.integers(min_value=1, max_value=10)),
        performance_target_fps=draw(st.floats(min_value=5.0, max_value=60.0)),
        debug_enabled=draw(st.booleans()),
        log_level=draw(st.sampled_from(["DEBUG", "INFO", "WARNING", "ERROR"])),
        slam_max_features=draw(st.integers(min_value=500, max_value=5000)),
        slam_lowe_ratio=draw(st.floats(min_value=0.1, max_value=0.9)),
        slam_ransac_threshold=draw(st.floats(min_value=0.1, max_value=5.0)),
        display_scale_factor=draw(st.floats(min_value=0.1, max_value=3.0)),
        ui_response_timeout_ms=draw(st.floats(min_value=50.0, max_value=500.0)),
        auto_save_enabled=draw(st.booleans()),
        log_rotation_size_mb=draw(st.integers(min_value=1, max_value=100)),
        log_retention_days=draw(st.integers(min_value=1, max_value=365)),
        performance_monitoring_enabled=draw(st.booleans()),
        performance_log_interval_seconds=draw(st.integers(min_value=10, max_value=300)),
        memory_usage_warning_threshold_mb=draw(st.integers(min_value=100, max_value=2000))
    )


@composite
def red_zone_strategy(draw):
    """Generate valid red zone."""
    zone_id = draw(st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'))))
    name = draw(st.text(min_size=1, max_size=50, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs'))))
    
    # Generate polygon points (at least 3 points)
    num_points = draw(st.integers(min_value=3, max_value=8))
    world_points = []
    for _ in range(num_points):
        x = draw(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False))
        y = draw(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False))
        z = 0.0  # Ground plane
        world_points.append((x, y, z))
    
    return RedZone(
        zone_id=zone_id,
        world_points=world_points,
        name=name,
        created_timestamp=draw(st.floats(min_value=1600000000, max_value=2000000000))
    )


@composite
def zones_dict_strategy(draw):
    """Generate dictionary of zones with consistent keys."""
    num_zones = draw(st.integers(min_value=1, max_value=5))
    zones = {}
    
    for i in range(num_zones):
        zone_id = f"zone_{i}"  # Ensure unique zone IDs
        zone = draw(red_zone_strategy())
        zone.zone_id = zone_id  # Override zone_id to match dictionary key
        zones[zone_id] = zone
    
    return zones


class TestConfigurationManagementProperties:
    """Test Property 16: Configuration Management."""
    
    @given(config=system_configuration_strategy())
    @settings(max_examples=50)
    def test_configuration_serialization_roundtrip(self, config):
        """
        Property 16: Configuration Management
        
        For any valid system configuration, serialization to dictionary and back
        should preserve all parameter values exactly.
        
        **Validates: Requirements 14.1, 14.2, 14.3, 14.4, 14.5**
        """
        # Convert to dictionary
        config_dict = config.to_dict()
        
        # Property: Dictionary should contain all expected keys
        expected_keys = {
            'camera_intrinsics', 'yolo_confidence_threshold', 'slam_min_matches',
            'slam_recovery_attempts', 'zone_confirmation_frames', 'performance_target_fps',
            'debug_enabled', 'log_level', 'slam_max_features', 'slam_lowe_ratio',
            'slam_ransac_threshold', 'display_scale_factor', 'ui_response_timeout_ms',
            'config_file_path', 'zone_file_path', 'log_file_path', 'auto_save_enabled',
            'log_rotation_size_mb', 'log_retention_days', 'performance_monitoring_enabled',
            'performance_log_interval_seconds', 'memory_usage_warning_threshold_mb'
        }
        assert set(config_dict.keys()) >= expected_keys
        
        # Convert back from dictionary
        restored_config = SystemConfiguration.from_dict(config_dict)
        
        # Property: All scalar parameters should be preserved exactly
        assert restored_config.yolo_confidence_threshold == config.yolo_confidence_threshold
        assert restored_config.slam_min_matches == config.slam_min_matches
        assert restored_config.slam_recovery_attempts == config.slam_recovery_attempts
        assert restored_config.zone_confirmation_frames == config.zone_confirmation_frames
        assert restored_config.performance_target_fps == config.performance_target_fps
        assert restored_config.debug_enabled == config.debug_enabled
        assert restored_config.log_level == config.log_level
        assert restored_config.slam_max_features == config.slam_max_features
        assert restored_config.slam_lowe_ratio == config.slam_lowe_ratio
        assert restored_config.slam_ransac_threshold == config.slam_ransac_threshold
        
        # Property: Camera intrinsics should be preserved
        assert restored_config.camera_intrinsics.fx == config.camera_intrinsics.fx
        assert restored_config.camera_intrinsics.fy == config.camera_intrinsics.fy
        assert restored_config.camera_intrinsics.cx == config.camera_intrinsics.cx
        assert restored_config.camera_intrinsics.cy == config.camera_intrinsics.cy
        np.testing.assert_array_equal(
            restored_config.camera_intrinsics.distortion_coeffs,
            config.camera_intrinsics.distortion_coeffs
        )
        
        # Property: Restored configuration should validate successfully
        assert restored_config.validate()
    
    @given(config=system_configuration_strategy())
    @settings(max_examples=30)
    def test_configuration_file_persistence(self, config):
        """
        Property 16: Configuration Management
        
        For any valid configuration, saving to file and loading back
        should preserve all configuration parameters correctly.
        
        **Validates: Requirements 14.1, 14.2, 14.3, 14.4, 14.5**
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = os.path.join(temp_dir, "test_config.json")
            
            # Create configuration manager
            manager = ConfigurationManager(config_path)
            
            # Property: Save operation should succeed for valid configuration
            save_success = manager.save_config(config)
            assert save_success
            
            # Property: Configuration file should exist after save
            assert os.path.exists(config_path)
            
            # Property: Configuration file should be valid JSON
            with open(config_path, 'r') as f:
                file_data = json.load(f)
            assert 'configuration' in file_data
            assert 'version' in file_data
            
            # Property: Loading should succeed and return equivalent configuration
            loaded_config = manager.load_config()
            assert loaded_config is not None
            assert loaded_config.validate()
            
            # Property: All parameters should match after load
            assert loaded_config.yolo_confidence_threshold == config.yolo_confidence_threshold
            assert loaded_config.slam_min_matches == config.slam_min_matches
            assert loaded_config.performance_target_fps == config.performance_target_fps
            assert loaded_config.debug_enabled == config.debug_enabled
            assert loaded_config.log_level == config.log_level
    
    @given(
        config=system_configuration_strategy(),
        parameter_updates=st.lists(
            st.tuples(
                st.sampled_from([
                    'yolo_confidence_threshold', 'slam_min_matches', 'debug_enabled',
                    'performance_target_fps', 'log_level'
                ]),
                st.one_of(
                    st.floats(min_value=0.1, max_value=0.9),  # For confidence threshold
                    st.integers(min_value=10, max_value=200),  # For slam_min_matches
                    st.booleans(),  # For debug_enabled
                    st.floats(min_value=5.0, max_value=60.0),  # For performance_target_fps
                    st.sampled_from(["DEBUG", "INFO", "WARNING", "ERROR"])  # For log_level
                )
            ),
            min_size=1, max_size=3
        )
    )
    @settings(max_examples=20)
    def test_configuration_parameter_updates(self, config, parameter_updates):
        """
        Property 16: Configuration Management
        
        For any configuration parameter update, the system should accept valid values,
        maintain configuration validity, and persist changes when auto-save is enabled.
        
        **Validates: Requirements 14.2, 14.3**
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = os.path.join(temp_dir, "test_config.json")
            config.config_file_path = config_path
            config.auto_save_enabled = True
            
            manager = ConfigurationManager(config_path)
            manager.save_config(config)
            manager.load_config()
            
            # Test each parameter update
            for parameter_name, new_value in parameter_updates:
                # Skip invalid type combinations
                if parameter_name == 'yolo_confidence_threshold' and not isinstance(new_value, float):
                    continue
                if parameter_name == 'slam_min_matches' and not isinstance(new_value, int):
                    continue
                if parameter_name == 'debug_enabled' and not isinstance(new_value, bool):
                    continue
                if parameter_name == 'performance_target_fps' and not isinstance(new_value, float):
                    continue
                if parameter_name == 'log_level' and not isinstance(new_value, str):
                    continue
                
                # Additional validation for specific parameters
                if parameter_name == 'yolo_confidence_threshold' and not (0.0 <= new_value <= 1.0):
                    continue
                
                # Property: Parameter update should succeed for valid values
                update_success = manager.update_config_parameter(parameter_name, new_value)
                assert update_success, f"Failed to update {parameter_name} with value {new_value}"
                
                # Property: Updated configuration should remain valid
                updated_config = manager.get_config()
                assert updated_config is not None
                assert updated_config.validate(), f"Configuration invalid after updating {parameter_name}"
                
                # Property: Parameter should have new value
                assert getattr(updated_config, parameter_name) == new_value
    
    def test_default_configuration_validity(self):
        """
        Property 16: Configuration Management
        
        The default configuration should always be valid and contain
        all required parameters with sensible default values.
        
        **Validates: Requirements 14.1, 14.5**
        """
        # Property: Default configuration creation should succeed
        default_config = create_default_config()
        assert default_config is not None
        
        # Property: Default configuration should validate successfully
        assert default_config.validate()
        
        # Property: Default configuration should have expected parameter ranges
        assert 0.0 <= default_config.yolo_confidence_threshold <= 1.0
        assert default_config.slam_min_matches >= 10
        assert default_config.zone_confirmation_frames >= 1
        assert default_config.performance_target_fps > 0
        assert default_config.log_level in ["DEBUG", "INFO", "WARNING", "ERROR"]
        assert 0.0 < default_config.slam_lowe_ratio < 1.0
        assert default_config.slam_ransac_threshold > 0
        
        # Property: Camera intrinsics should be reasonable
        intrinsics = default_config.camera_intrinsics
        assert intrinsics.fx > 0 and intrinsics.fy > 0
        assert intrinsics.cx >= 0 and intrinsics.cy >= 0
        assert len(intrinsics.distortion_coeffs) == 5


class TestDataPersistenceProperties:
    """Test Property 17: Data Persistence and Logging."""
    
    @given(zones=zones_dict_strategy())
    @settings(max_examples=30)
    def test_zone_persistence_roundtrip(self, zones):
        """
        Property 17: Data Persistence and Logging
        
        For any collection of red zones, saving to persistent storage and loading back
        should preserve all zone data exactly, including coordinates and metadata.
        
        **Validates: Requirements 15.1, 15.4**
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            config = create_default_config()
            config.zone_file_path = os.path.join(temp_dir, "test_zones.json")
            
            persistence_manager = PersistenceManager(config)
            
            # Property: Save operation should succeed for valid zones
            save_success = persistence_manager.save_zones(zones)
            assert save_success
            
            # Property: Zone file should exist after save
            assert os.path.exists(config.zone_file_path)
            
            # Property: Loading should succeed and return equivalent zones
            load_success, loaded_zones = persistence_manager.load_zones()
            assert load_success
            assert len(loaded_zones) == len(zones)
            
            # Property: All zone data should be preserved exactly
            for zone_id, original_zone in zones.items():
                assert zone_id in loaded_zones
                loaded_zone = loaded_zones[zone_id]
                
                assert loaded_zone.zone_id == original_zone.zone_id
                assert loaded_zone.name == original_zone.name
                assert len(loaded_zone.world_points) == len(original_zone.world_points)
                
                # Check world points match (allowing for tuple/list conversion)
                for orig_pt, loaded_pt in zip(original_zone.world_points, loaded_zone.world_points):
                    assert abs(orig_pt[0] - loaded_pt[0]) < 1e-6
                    assert abs(orig_pt[1] - loaded_pt[1]) < 1e-6
                    assert abs(orig_pt[2] - loaded_pt[2]) < 1e-6
    
    @given(zones=zones_dict_strategy())
    @settings(max_examples=20)
    def test_zone_backup_and_recovery(self, zones):
        """
        Property 17: Data Persistence and Logging
        
        For any zone data, the system should create backups during save operations
        and be able to recover from backups when the main file is corrupted.
        
        **Validates: Requirements 15.1, 15.3**
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            config = create_default_config()
            config.zone_file_path = os.path.join(temp_dir, "test_zones.json")
            
            persistence_manager = PersistenceManager(config)
            
            # Save initial zones
            save_success = persistence_manager.save_zones(zones)
            assert save_success
            
            # Modify zones and save again (should create backup)
            modified_zones = zones.copy()
            if modified_zones:
                first_zone_id = next(iter(modified_zones))
                modified_zones[first_zone_id].name = "Modified Zone"
            
            save_success = persistence_manager.save_zones(modified_zones, create_backup=True)
            assert save_success
            
            # Property: Backup should be created
            backup_info = persistence_manager.get_backup_info()
            assert len(backup_info) > 0
            
            # Property: Backup files should be valid
            valid_backups = [b for b in backup_info if b['is_valid'] is True]
            assert len(valid_backups) > 0
            
            # Corrupt the main file
            with open(config.zone_file_path, 'w') as f:
                f.write("invalid json content")
            
            # Property: Recovery should succeed using backup
            recovery_success = persistence_manager._recover_from_backup()
            assert recovery_success
            
            # Property: Recovered data should be valid
            load_success, recovered_zones = persistence_manager.load_zones()
            assert load_success
            assert len(recovered_zones) > 0
    
    @given(
        event_type=st.sampled_from(list(EventType)),
        message=st.text(min_size=1, max_size=100),
        severity=st.sampled_from(["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    )
    @settings(max_examples=30)
    def test_event_logging_persistence(self, event_type, message, severity):
        """
        Property 17: Data Persistence and Logging
        
        For any system event, logging should immediately persist the event
        with complete information and maintain log integrity.
        
        **Validates: Requirements 15.2, 15.3, 15.5**
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            config = create_default_config()
            config.log_file_path = os.path.join(temp_dir, "test.log")
            config.auto_save_enabled = True
            
            logging_manager = LoggingManager(config)
            
            # Property: Event logging should succeed
            initial_event_count = len(logging_manager.events)
            logging_manager.log_event(event_type, message, severity=severity)
            
            # Property: Event should be added to internal list
            assert len(logging_manager.events) == initial_event_count + 1
            
            # Property: Most recent event should match logged data
            latest_event = logging_manager.events[-1]
            assert latest_event.event_type == event_type
            assert latest_event.message == message
            assert latest_event.severity == severity
            assert isinstance(latest_event.timestamp, datetime)
            
            # Property: Event should be persisted to file (if auto-save enabled)
            if config.auto_save_enabled:
                assert logging_manager.event_log_path.exists()
                
                # Verify file contains the event
                with open(logging_manager.event_log_path, 'r') as f:
                    event_data = json.load(f)
                
                assert 'events' in event_data
                assert len(event_data['events']) >= 1
                
                # Find our event in the file
                found_event = False
                for saved_event in event_data['events']:
                    if (saved_event['event_type'] == event_type.value and 
                        saved_event['message'] == message and
                        saved_event['severity'] == severity):
                        found_event = True
                        break
                
                assert found_event
    
    @given(
        retention_days=st.integers(min_value=1, max_value=30),
        num_old_events=st.integers(min_value=1, max_value=10)
    )
    @settings(max_examples=20)
    def test_log_retention_and_cleanup(self, retention_days, num_old_events):
        """
        Property 17: Data Persistence and Logging
        
        For any log retention policy, the system should automatically clean up
        old log files and events based on the configured retention period.
        
        **Validates: Requirements 15.5**
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            config = create_default_config()
            config.log_file_path = os.path.join(temp_dir, "test.log")
            config.log_retention_days = retention_days
            
            logging_manager = LoggingManager(config)
            
            # Create old events (beyond retention period)
            cutoff_date = datetime.now() - timedelta(days=retention_days + 1)
            for i in range(num_old_events):
                old_event = SystemEvent(
                    event_type=EventType.SYSTEM_START,
                    timestamp=cutoff_date - timedelta(hours=i),
                    message=f"Old event {i}",
                    details={}
                )
                logging_manager.events.append(old_event)
            
            # Create recent events (within retention period)
            recent_event = SystemEvent(
                event_type=EventType.SYSTEM_START,
                timestamp=datetime.now(),
                message="Recent event",
                details={}
            )
            logging_manager.events.append(recent_event)
            
            initial_event_count = len(logging_manager.events)
            
            # Property: Cleanup should succeed
            cleanup_success = logging_manager.cleanup_old_logs()
            assert cleanup_success
            
            # Property: Old events should be removed
            assert len(logging_manager.events) < initial_event_count
            
            # Property: Recent events should be preserved
            recent_events = [e for e in logging_manager.events 
                           if e.timestamp >= datetime.now() - timedelta(days=retention_days)]
            assert len(recent_events) >= 1
            
            # Property: All remaining events should be within retention period
            for event in logging_manager.events:
                assert event.timestamp >= datetime.now() - timedelta(days=retention_days)
    
    @given(zones=zones_dict_strategy())
    @settings(max_examples=20)
    def test_zone_export_import_consistency(self, zones):
        """
        Property 17: Data Persistence and Logging
        
        For any zone data, exporting to a file and importing back should
        preserve all zone information exactly, supporting data portability.
        
        **Validates: Requirements 15.1, 15.4**
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            config = create_default_config()
            config.zone_file_path = os.path.join(temp_dir, "original_zones.json")
            export_path = os.path.join(temp_dir, "exported_zones.json")
            
            persistence_manager = PersistenceManager(config)
            
            # Property: Export should succeed for valid zones
            export_success = persistence_manager.export_zones(zones, export_path)
            assert export_success
            
            # Property: Export file should exist and be valid JSON
            assert os.path.exists(export_path)
            with open(export_path, 'r') as f:
                export_data = json.load(f)
            assert 'zones' in export_data
            
            # Property: Import should succeed and return equivalent zones
            import_success, imported_zones = persistence_manager.import_zones(export_path)
            assert import_success
            assert len(imported_zones) == len(zones)
            
            # Property: All zone data should be preserved through export/import
            for zone_id, original_zone in zones.items():
                assert zone_id in imported_zones
                imported_zone = imported_zones[zone_id]
                
                assert imported_zone.zone_id == original_zone.zone_id
                assert imported_zone.name == original_zone.name
                assert len(imported_zone.world_points) == len(original_zone.world_points)
                
                # Check world points match exactly
                for orig_pt, imported_pt in zip(original_zone.world_points, imported_zone.world_points):
                    assert abs(orig_pt[0] - imported_pt[0]) < 1e-6
                    assert abs(orig_pt[1] - imported_pt[1]) < 1e-6
                    assert abs(orig_pt[2] - imported_pt[2]) < 1e-6