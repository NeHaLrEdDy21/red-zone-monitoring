"""
Configuration management utilities.
"""

import json
import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
from datetime import datetime, timedelta

from ..core.data_models import SystemConfiguration, CameraIntrinsics


class ConfigurationManager:
    """
    Comprehensive configuration management system.
    
    Handles loading, saving, validation, and automatic persistence of system configuration.
    Supports configuration file management, zone data persistence, and logging configuration.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Optional path to configuration file. If None, uses default.
        """
        self.config_path = config_path or "config/system_config.json"
        self.logger = logging.getLogger(__name__)
        self._config: Optional[SystemConfiguration] = None
        
    def load_config(self, config_path: Optional[str] = None) -> SystemConfiguration:
        """
        Load system configuration from JSON file.
        
        Args:
            config_path: Optional path to configuration file
            
        Returns:
            SystemConfiguration object (creates default if loading fails)
        """
        if config_path:
            self.config_path = config_path
            
        try:
            config_file = Path(self.config_path)
            if not config_file.exists():
                self.logger.info(f"Configuration file {self.config_path} not found, creating default")
                return self.create_default_config()
                
            with open(config_file, 'r') as f:
                config_data = json.load(f)
            
            # Validate configuration version
            version = config_data.get('version', '1.0')
            if version != '1.0':
                self.logger.warning(f"Configuration version {version} may not be compatible")
            
            # Create configuration from data
            self._config = SystemConfiguration.from_dict(config_data.get('configuration', {}))
            
            # Validate configuration
            if not self._config.validate():
                self.logger.error("Configuration validation failed, using default")
                return self.create_default_config()
            
            self.logger.info(f"Loaded configuration from {self.config_path}")
            return self._config
            
        except Exception as e:
            self.logger.error(f"Error loading configuration: {e}")
            return self.create_default_config()

    def save_config(self, config: SystemConfiguration, config_path: Optional[str] = None) -> bool:
        """
        Save system configuration to JSON file.
        
        Args:
            config: SystemConfiguration object to save
            config_path: Optional path to save configuration file
            
        Returns:
            True if successful, False otherwise
        """
        if config_path:
            self.config_path = config_path
            
        try:
            # Validate configuration before saving
            if not config.validate():
                self.logger.error("Configuration validation failed, cannot save")
                return False
                
            config_file = Path(self.config_path)
            config_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Create configuration data with metadata
            config_data = {
                'version': '1.0',
                'created': datetime.now().isoformat(),
                'configuration': config.to_dict(),
                'metadata': {
                    'saved_by': 'ConfigurationManager',
                    'system_info': {
                        'platform': os.name,
                        'python_version': f"{os.sys.version_info.major}.{os.sys.version_info.minor}"
                    }
                }
            }
            
            with open(config_file, 'w') as f:
                json.dump(config_data, f, indent=2)
            
            self._config = config
            self.logger.info(f"Saved configuration to {self.config_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving configuration: {e}")
            return False

    def create_default_config(self) -> SystemConfiguration:
        """
        Create default system configuration.
        
        Returns:
            Default SystemConfiguration object
        """
        default_intrinsics = CameraIntrinsics(
            fx=800.0,
            fy=800.0,
            cx=320.0,
            cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        
        config = SystemConfiguration(
            camera_intrinsics=default_intrinsics,
            yolo_confidence_threshold=0.5,
            slam_min_matches=50,
            slam_recovery_attempts=5,
            zone_confirmation_frames=3,
            performance_target_fps=15.0,
            debug_enabled=False,
            log_level="INFO",
            slam_max_features=1000,
            slam_lowe_ratio=0.7,
            slam_ransac_threshold=1.0,
            display_scale_factor=1.0,
            ui_response_timeout_ms=100.0,
            config_file_path=self.config_path,
            zone_file_path="config/zones.json",
            log_file_path="logs/rzms.log",
            auto_save_enabled=True,
            log_rotation_size_mb=10,
            log_retention_days=30,
            performance_monitoring_enabled=True,
            performance_log_interval_seconds=60,
            memory_usage_warning_threshold_mb=500
        )
        
        # Auto-save default configuration
        if config.auto_save_enabled:
            self.save_config(config)
            
        return config

    def update_config_parameter(self, parameter_name: str, value: Any) -> bool:
        """
        Update a single configuration parameter.
        
        Args:
            parameter_name: Name of parameter to update
            value: New value for parameter
            
        Returns:
            True if successful, False otherwise
        """
        if not self._config:
            self.logger.error("No configuration loaded")
            return False
            
        try:
            if hasattr(self._config, parameter_name):
                setattr(self._config, parameter_name, value)
                
                # Validate after update
                if not self._config.validate():
                    self.logger.error(f"Configuration invalid after updating {parameter_name}")
                    return False
                
                # Auto-save if enabled
                if self._config.auto_save_enabled:
                    return self.save_config(self._config)
                    
                return True
            else:
                self.logger.error(f"Unknown configuration parameter: {parameter_name}")
                return False
                
        except Exception as e:
            self.logger.error(f"Error updating configuration parameter {parameter_name}: {e}")
            return False

    def get_config(self) -> Optional[SystemConfiguration]:
        """Get current configuration."""
        return self._config

    def setup_logging(self, config: Optional[SystemConfiguration] = None) -> bool:
        """
        Setup logging based on configuration.
        
        Args:
            config: Optional configuration object. Uses current if None.
            
        Returns:
            True if successful, False otherwise
        """
        if not config:
            config = self._config
            
        if not config:
            return False
            
        try:
            # Create log directory
            log_path = Path(config.log_file_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Configure logging
            log_level = getattr(logging, config.log_level.upper(), logging.INFO)
            
            # Create formatter
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            
            # Setup file handler with rotation
            from logging.handlers import RotatingFileHandler
            file_handler = RotatingFileHandler(
                config.log_file_path,
                maxBytes=config.log_rotation_size_mb * 1024 * 1024,
                backupCount=5
            )
            file_handler.setFormatter(formatter)
            file_handler.setLevel(log_level)
            
            # Setup console handler
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            console_handler.setLevel(log_level)
            
            # Configure root logger
            root_logger = logging.getLogger()
            root_logger.setLevel(log_level)
            root_logger.handlers.clear()
            root_logger.addHandler(file_handler)
            root_logger.addHandler(console_handler)
            
            self.logger.info(f"Logging configured: level={config.log_level}, file={config.log_file_path}")
            return True
            
        except Exception as e:
            print(f"Error setting up logging: {e}")
            return False

    def cleanup_old_logs(self, config: Optional[SystemConfiguration] = None) -> bool:
        """
        Clean up old log files based on retention policy.
        
        Args:
            config: Optional configuration object. Uses current if None.
            
        Returns:
            True if successful, False otherwise
        """
        if not config:
            config = self._config
            
        if not config:
            return False
            
        try:
            log_path = Path(config.log_file_path)
            log_dir = log_path.parent
            
            if not log_dir.exists():
                return True
                
            # Calculate cutoff date
            cutoff_date = datetime.now() - timedelta(days=config.log_retention_days)
            
            # Find and remove old log files
            removed_count = 0
            for log_file in log_dir.glob("*.log*"):
                if log_file.stat().st_mtime < cutoff_date.timestamp():
                    try:
                        log_file.unlink()
                        removed_count += 1
                    except Exception as e:
                        self.logger.warning(f"Could not remove old log file {log_file}: {e}")
            
            if removed_count > 0:
                self.logger.info(f"Cleaned up {removed_count} old log files")
                
            return True
            
        except Exception as e:
            self.logger.error(f"Error cleaning up old logs: {e}")
            return False

    def export_config(self, export_path: str, include_metadata: bool = True) -> bool:
        """
        Export configuration to a different file.
        
        Args:
            export_path: Path to export configuration
            include_metadata: Whether to include metadata in export
            
        Returns:
            True if successful, False otherwise
        """
        if not self._config:
            self.logger.error("No configuration to export")
            return False
            
        try:
            export_file = Path(export_path)
            export_file.parent.mkdir(parents=True, exist_ok=True)
            
            export_data = {
                'version': '1.0',
                'exported': datetime.now().isoformat(),
                'configuration': self._config.to_dict()
            }
            
            if include_metadata:
                export_data['metadata'] = {
                    'exported_from': self.config_path,
                    'system_info': {
                        'platform': os.name,
                        'python_version': f"{os.sys.version_info.major}.{os.sys.version_info.minor}"
                    }
                }
            
            with open(export_file, 'w') as f:
                json.dump(export_data, f, indent=2)
                
            self.logger.info(f"Configuration exported to {export_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error exporting configuration: {e}")
            return False


# Legacy functions for backward compatibility
def load_config(config_path: str) -> Optional[SystemConfiguration]:
    """
    Load system configuration from JSON file (legacy function).
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        SystemConfiguration object or None if loading fails
    """
    manager = ConfigurationManager(config_path)
    try:
        return manager.load_config()
    except Exception:
        return None


def save_config(config: SystemConfiguration, config_path: str) -> bool:
    """
    Save system configuration to JSON file (legacy function).
    
    Args:
        config: SystemConfiguration object to save
        config_path: Path to save configuration file
        
    Returns:
        True if successful, False otherwise
    """
    manager = ConfigurationManager(config_path)
    return manager.save_config(config)


def create_default_config() -> SystemConfiguration:
    """
    Create default system configuration (legacy function).
    
    Returns:
        Default SystemConfiguration object
    """
    manager = ConfigurationManager()
    return manager.create_default_config()