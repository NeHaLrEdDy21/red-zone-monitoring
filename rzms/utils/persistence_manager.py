"""
Persistence management system for the Red Zone Monitoring System.

Handles persistent storage of zones, system state, and configuration data
with automatic backup, recovery, and data integrity validation.
"""

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import logging

from ..core.data_models import RedZone, SystemConfiguration


class PersistenceManager:
    """
    Comprehensive persistence management system.
    
    Handles saving and loading of zones, configuration, and system state
    with backup management, data validation, and recovery capabilities.
    """
    
    def __init__(self, config: SystemConfiguration):
        """
        Initialize persistence manager.
        
        Args:
            config: System configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Setup paths
        self.zone_file_path = Path(config.zone_file_path)
        self.config_file_path = Path(config.config_file_path)
        self.backup_dir = self.zone_file_path.parent / "backups"
        
        # Ensure directories exist
        self._ensure_directories()
    
    def _ensure_directories(self) -> None:
        """Ensure all required directories exist."""
        for path in [self.zone_file_path.parent, self.config_file_path.parent, self.backup_dir]:
            path.mkdir(parents=True, exist_ok=True)
    
    def save_zones(self, zones: Dict[str, RedZone], create_backup: bool = True) -> bool:
        """
        Save zones to persistent storage with optional backup.
        
        Args:
            zones: Dictionary of zones to save
            create_backup: Whether to create backup before saving
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create backup if requested and file exists
            if create_backup and self.zone_file_path.exists():
                self._create_backup(self.zone_file_path)
            
            # Prepare zone data for serialization
            zones_data = []
            for zone in zones.values():
                zone_data = {
                    'zone_id': zone.zone_id,
                    'world_points': [list(point) for point in zone.world_points],
                    'created_timestamp': zone.created_timestamp,
                    'name': zone.name
                }
                zones_data.append(zone_data)
            
            # Create complete data structure
            data = {
                'version': '1.0',
                'saved': datetime.now().isoformat(),
                'zones': zones_data,
                'metadata': {
                    'total_zones': len(zones_data),
                    'zone_ids': list(zones.keys()),
                    'saved_by': 'PersistenceManager'
                }
            }
            
            # Write to temporary file first
            temp_path = self.zone_file_path.with_suffix('.tmp')
            with open(temp_path, 'w') as f:
                json.dump(data, f, indent=2)
            
            # Validate the written file
            if self._validate_zone_file(temp_path):
                # Move temporary file to final location
                shutil.move(str(temp_path), str(self.zone_file_path))
                self.logger.info(f"Saved {len(zones)} zones to {self.zone_file_path}")
                return True
            else:
                # Remove invalid temporary file
                temp_path.unlink()
                self.logger.error("Zone file validation failed after save")
                return False
                
        except Exception as e:
            self.logger.error(f"Error saving zones: {e}")
            return False
    
    def load_zones(self) -> Tuple[bool, Dict[str, RedZone]]:
        """
        Load zones from persistent storage with validation and recovery.
        
        Returns:
            Tuple of (success, zones_dict)
        """
        zones = {}
        
        try:
            # Check if zone file exists
            if not self.zone_file_path.exists():
                self.logger.info(f"Zone file {self.zone_file_path} does not exist")
                return True, zones  # Success with empty zones
            
            # Validate file before loading
            if not self._validate_zone_file(self.zone_file_path):
                self.logger.warning("Zone file validation failed, attempting recovery")
                if not self._recover_from_backup():
                    self.logger.error("Could not recover zone file from backup")
                    return False, zones
            
            # Load zone data
            with open(self.zone_file_path, 'r') as f:
                data = json.load(f)
            
            # Check version compatibility
            version = data.get('version', '1.0')
            if version != '1.0':
                self.logger.warning(f"Zone file version {version} may not be compatible")
            
            # Load zones
            zones_data = data.get('zones', [])
            for zone_data in zones_data:
                try:
                    zone = RedZone(
                        zone_id=zone_data['zone_id'],
                        world_points=[tuple(point) for point in zone_data['world_points']],
                        created_timestamp=zone_data.get('created_timestamp', datetime.now().timestamp()),
                        name=zone_data.get('name', 'Red Zone')
                    )
                    zones[zone.zone_id] = zone
                except Exception as e:
                    self.logger.warning(f"Could not load zone {zone_data.get('zone_id', 'unknown')}: {e}")
            
            self.logger.info(f"Loaded {len(zones)} zones from {self.zone_file_path}")
            return True, zones
            
        except Exception as e:
            self.logger.error(f"Error loading zones: {e}")
            return False, zones
    
    def _validate_zone_file(self, file_path: Path) -> bool:
        """
        Validate zone file structure and content.
        
        Args:
            file_path: Path to zone file to validate
            
        Returns:
            True if valid, False otherwise
        """
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Check required fields
            if 'zones' not in data:
                return False
            
            # Validate each zone
            for zone_data in data['zones']:
                required_fields = ['zone_id', 'world_points']
                if not all(field in zone_data for field in required_fields):
                    return False
                
                # Validate world points structure
                world_points = zone_data['world_points']
                if not isinstance(world_points, list) or len(world_points) < 3:
                    return False
                
                for point in world_points:
                    if not isinstance(point, list) or len(point) != 3:
                        return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Zone file validation error: {e}")
            return False
    
    def _create_backup(self, file_path: Path) -> bool:
        """
        Create backup of a file.
        
        Args:
            file_path: Path to file to backup
            
        Returns:
            True if successful, False otherwise
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_name = f"{file_path.stem}_{timestamp}{file_path.suffix}"
            backup_path = self.backup_dir / backup_name
            
            shutil.copy2(str(file_path), str(backup_path))
            self.logger.info(f"Created backup: {backup_path}")
            
            # Clean up old backups (keep last 10)
            self._cleanup_old_backups(file_path.stem)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error creating backup: {e}")
            return False
    
    def _recover_from_backup(self) -> bool:
        """
        Recover zone file from most recent valid backup.
        
        Returns:
            True if recovery successful, False otherwise
        """
        try:
            # Find all backup files for zones
            backup_pattern = f"{self.zone_file_path.stem}_*.json"
            backup_files = list(self.backup_dir.glob(backup_pattern))
            
            if not backup_files:
                self.logger.error("No backup files found for recovery")
                return False
            
            # Sort by modification time (newest first)
            backup_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            # Try to recover from each backup until we find a valid one
            for backup_file in backup_files:
                if self._validate_zone_file(backup_file):
                    shutil.copy2(str(backup_file), str(self.zone_file_path))
                    self.logger.info(f"Recovered zone file from backup: {backup_file}")
                    return True
                else:
                    self.logger.warning(f"Backup file {backup_file} is also invalid")
            
            self.logger.error("No valid backup files found for recovery")
            return False
            
        except Exception as e:
            self.logger.error(f"Error during backup recovery: {e}")
            return False
    
    def _cleanup_old_backups(self, file_stem: str, keep_count: int = 10) -> None:
        """
        Clean up old backup files, keeping only the most recent ones.
        
        Args:
            file_stem: File stem to match for cleanup
            keep_count: Number of backups to keep
        """
        try:
            backup_pattern = f"{file_stem}_*.json"
            backup_files = list(self.backup_dir.glob(backup_pattern))
            
            if len(backup_files) <= keep_count:
                return
            
            # Sort by modification time (oldest first)
            backup_files.sort(key=lambda x: x.stat().st_mtime)
            
            # Remove oldest files
            files_to_remove = backup_files[:-keep_count]
            for backup_file in files_to_remove:
                try:
                    backup_file.unlink()
                    self.logger.debug(f"Removed old backup: {backup_file}")
                except Exception as e:
                    self.logger.warning(f"Could not remove old backup {backup_file}: {e}")
                    
        except Exception as e:
            self.logger.error(f"Error cleaning up old backups: {e}")
    
    def export_zones(self, zones: Dict[str, RedZone], export_path: str, 
                     include_metadata: bool = True) -> bool:
        """
        Export zones to a different file location.
        
        Args:
            zones: Dictionary of zones to export
            export_path: Path to export zones
            include_metadata: Whether to include metadata in export
            
        Returns:
            True if successful, False otherwise
        """
        try:
            export_file = Path(export_path)
            export_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Prepare zone data
            zones_data = []
            for zone in zones.values():
                zone_data = {
                    'zone_id': zone.zone_id,
                    'world_points': [list(point) for point in zone.world_points],
                    'created_timestamp': zone.created_timestamp,
                    'name': zone.name
                }
                zones_data.append(zone_data)
            
            # Create export data
            export_data = {
                'version': '1.0',
                'exported': datetime.now().isoformat(),
                'zones': zones_data
            }
            
            if include_metadata:
                export_data['metadata'] = {
                    'total_zones': len(zones_data),
                    'zone_ids': list(zones.keys()),
                    'exported_from': str(self.zone_file_path),
                    'exported_by': 'PersistenceManager'
                }
            
            # Write export file
            with open(export_file, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            self.logger.info(f"Exported {len(zones)} zones to {export_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error exporting zones: {e}")
            return False
    
    def import_zones(self, import_path: str, merge: bool = False) -> Tuple[bool, Dict[str, RedZone]]:
        """
        Import zones from a file.
        
        Args:
            import_path: Path to import zones from
            merge: Whether to merge with existing zones or replace
            
        Returns:
            Tuple of (success, imported_zones_dict)
        """
        imported_zones = {}
        
        try:
            import_file = Path(import_path)
            if not import_file.exists():
                self.logger.error(f"Import file {import_path} does not exist")
                return False, imported_zones
            
            # Load import data
            with open(import_file, 'r') as f:
                data = json.load(f)
            
            # Validate import data
            if 'zones' not in data:
                self.logger.error("Import file does not contain zones data")
                return False, imported_zones
            
            # Load zones from import data
            zones_data = data['zones']
            for zone_data in zones_data:
                try:
                    zone = RedZone(
                        zone_id=zone_data['zone_id'],
                        world_points=[tuple(point) for point in zone_data['world_points']],
                        created_timestamp=zone_data.get('created_timestamp', datetime.now().timestamp()),
                        name=zone_data.get('name', 'Red Zone')
                    )
                    imported_zones[zone.zone_id] = zone
                except Exception as e:
                    self.logger.warning(f"Could not import zone {zone_data.get('zone_id', 'unknown')}: {e}")
            
            # If merging, load existing zones and combine
            if merge:
                success, existing_zones = self.load_zones()
                if success:
                    # Merge zones (imported zones take precedence for conflicts)
                    existing_zones.update(imported_zones)
                    imported_zones = existing_zones
            
            self.logger.info(f"Imported {len(imported_zones)} zones from {import_path}")
            return True, imported_zones
            
        except Exception as e:
            self.logger.error(f"Error importing zones: {e}")
            return False, imported_zones
    
    def get_backup_info(self) -> List[Dict[str, Any]]:
        """
        Get information about available backup files.
        
        Returns:
            List of backup file information
        """
        backup_info = []
        
        try:
            # Find all backup files
            backup_files = list(self.backup_dir.glob("*.json"))
            
            for backup_file in backup_files:
                try:
                    stat = backup_file.stat()
                    info = {
                        'filename': backup_file.name,
                        'path': str(backup_file),
                        'size_bytes': stat.st_size,
                        'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        'is_valid': self._validate_zone_file(backup_file) if 'zone' in backup_file.name else None
                    }
                    backup_info.append(info)
                except Exception as e:
                    self.logger.warning(f"Could not get info for backup {backup_file}: {e}")
            
            # Sort by modification time (newest first)
            backup_info.sort(key=lambda x: x['modified'], reverse=True)
            
        except Exception as e:
            self.logger.error(f"Error getting backup info: {e}")
        
        return backup_info
    
    def restore_from_backup(self, backup_filename: str) -> bool:
        """
        Restore zones from a specific backup file.
        
        Args:
            backup_filename: Name of backup file to restore from
            
        Returns:
            True if successful, False otherwise
        """
        try:
            backup_path = self.backup_dir / backup_filename
            
            if not backup_path.exists():
                self.logger.error(f"Backup file {backup_filename} does not exist")
                return False
            
            # Validate backup file
            if not self._validate_zone_file(backup_path):
                self.logger.error(f"Backup file {backup_filename} is invalid")
                return False
            
            # Create backup of current file before restore
            if self.zone_file_path.exists():
                self._create_backup(self.zone_file_path)
            
            # Restore from backup
            shutil.copy2(str(backup_path), str(self.zone_file_path))
            self.logger.info(f"Restored zones from backup: {backup_filename}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error restoring from backup: {e}")
            return False