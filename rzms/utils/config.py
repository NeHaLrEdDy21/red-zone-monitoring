"""
Configuration management utilities.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

from ..core.data_models import SystemConfiguration, CameraIntrinsics


def load_config(config_path: str) -> Optional[SystemConfiguration]:
    """
    Load system configuration from JSON file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        SystemConfiguration object or None if loading fails
    """
    try:
        config_file = Path(config_path)
        if not config_file.exists():
            return None
            
        with open(config_file, 'r') as f:
            config_data = json.load(f)
        
        # Convert camera intrinsics
        intrinsics_data = config_data.get('camera_intrinsics', {})
        camera_intrinsics = CameraIntrinsics(
            fx=intrinsics_data.get('fx', 800.0),
            fy=intrinsics_data.get('fy', 800.0),
            cx=intrinsics_data.get('cx', 320.0),
            cy=intrinsics_data.get('cy', 240.0),
            distortion_coeffs=np.array(intrinsics_data.get('distortion_coeffs', [0, 0, 0, 0, 0]))
        )
        
        # Create configuration object
        config = SystemConfiguration(
            camera_intrinsics=camera_intrinsics,
            yolo_confidence_threshold=config_data.get('yolo_confidence_threshold', 0.5),
            slam_min_matches=config_data.get('slam_min_matches', 50),
            slam_recovery_attempts=config_data.get('slam_recovery_attempts', 5),
            zone_confirmation_frames=config_data.get('zone_confirmation_frames', 3),
            performance_target_fps=config_data.get('performance_target_fps', 15.0),
            debug_enabled=config_data.get('debug_enabled', False),
            log_level=config_data.get('log_level', 'INFO')
        )
        
        return config
        
    except Exception as e:
        print(f"Error loading configuration: {e}")
        return None


def save_config(config: SystemConfiguration, config_path: str) -> bool:
    """
    Save system configuration to JSON file.
    
    Args:
        config: SystemConfiguration object to save
        config_path: Path to save configuration file
        
    Returns:
        True if successful, False otherwise
    """
    try:
        config_file = Path(config_path)
        config_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to dictionary
        config_data = {
            'camera_intrinsics': {
                'fx': config.camera_intrinsics.fx,
                'fy': config.camera_intrinsics.fy,
                'cx': config.camera_intrinsics.cx,
                'cy': config.camera_intrinsics.cy,
                'distortion_coeffs': config.camera_intrinsics.distortion_coeffs.tolist()
            },
            'yolo_confidence_threshold': config.yolo_confidence_threshold,
            'slam_min_matches': config.slam_min_matches,
            'slam_recovery_attempts': config.slam_recovery_attempts,
            'zone_confirmation_frames': config.zone_confirmation_frames,
            'performance_target_fps': config.performance_target_fps,
            'debug_enabled': config.debug_enabled,
            'log_level': config.log_level
        }
        
        with open(config_file, 'w') as f:
            json.dump(config_data, f, indent=2)
            
        return True
        
    except Exception as e:
        print(f"Error saving configuration: {e}")
        return False


def create_default_config() -> SystemConfiguration:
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
    
    return SystemConfiguration(
        camera_intrinsics=default_intrinsics,
        yolo_confidence_threshold=0.5,
        slam_min_matches=50,
        slam_recovery_attempts=5,
        zone_confirmation_frames=3,
        performance_target_fps=15.0,
        debug_enabled=False,
        log_level="INFO"
    )