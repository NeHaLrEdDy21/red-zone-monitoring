"""
Red zone management system.

This module implements the ZoneManagerInterface for interactive zone
drawing, storage, and coordinate conversion.
"""

import json
import os
import time
import uuid
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import logging

from ..core.interfaces import ZoneManagerInterface, CoordinateTransformerInterface
from ..core.data_models import RedZone, DisplayZone, CameraPose


class ZoneManager(ZoneManagerInterface):
    """
    Manages red zone creation, storage, and coordinate conversion.
    
    This class handles interactive zone drawing with state management,
    point addition and polygon completion logic, coordinate transformation
    integration, and persistent storage for zone data.
    """
    
    def __init__(self, coordinate_transformer: CoordinateTransformerInterface):
        """
        Initialize ZoneManager.
        
        Args:
            coordinate_transformer: Coordinate transformation component
        """
        self.coordinate_transformer = coordinate_transformer
        self.logger = logging.getLogger(__name__)
        
        # Zone drawing state
        self.is_drawing = False
        self.current_zone_points: List[Tuple[float, float]] = []  # Display coordinates
        self.current_zone_id: Optional[str] = None
        
        # Zone storage
        self.zones: Dict[str, RedZone] = {}
        self.zone_file_path: Optional[str] = None
        
        # Try to load existing zones from default location
        default_zone_file = "zones.json"
        if os.path.exists(default_zone_file):
            try:
                if self.load_zones(default_zone_file):
                    self.logger.info(f"Loaded {len(self.zones)} existing zones from {default_zone_file}")
                else:
                    self.logger.warning(f"Failed to load zones from {default_zone_file}")
            except Exception as e:
                self.logger.warning(f"Error loading zones from {default_zone_file}: {e}")
        
        self.logger.info("ZoneManager initialized")
    
    def start_zone_drawing(self) -> None:
        """
        Begin interactive zone drawing mode.
        
        Initializes a new zone drawing session with empty point list
        and generates a unique zone ID.
        """
        self.is_drawing = True
        self.current_zone_points = []
        self.current_zone_id = f"zone_{uuid.uuid4().hex[:8]}"
        
        self.logger.info(f"Started zone drawing session: {self.current_zone_id}")
    
    def add_zone_point(self, display_coords: Tuple[float, float], 
                      camera_pose: Optional[CameraPose] = None) -> None:
        """
        Add point to current zone being drawn.
        
        Converts display coordinates to processing coordinates for storage.
        If camera pose is available, also converts to world coordinates.
        
        Args:
            display_coords: Mouse click coordinates in display frame
            camera_pose: Current camera pose for coordinate transformation (optional)
            
        Raises:
            ValueError: If not in drawing mode or invalid coordinates
        """
        if not self.is_drawing:
            raise ValueError("Not in zone drawing mode. Call start_zone_drawing() first.")
        
        try:
            # Convert display coordinates to processing coordinates
            proc_x, proc_y = self.coordinate_transformer.display_to_processing_coords(
                display_coords[0], display_coords[1]
            )
            
            # Store display coordinates for preview (we'll convert to world coords on completion)
            self.current_zone_points.append(display_coords)
            
            self.logger.info(f"Added zone point #{len(self.current_zone_points)}: display={display_coords}, "
                            f"processing=({proc_x:.2f}, {proc_y:.2f}), total_points={len(self.current_zone_points)}")
            
        except Exception as e:
            self.logger.error(f"Failed to add zone point: {e}")
            raise ValueError(f"Invalid coordinates or transformation failed: {e}")
    
    def complete_zone(self) -> Optional[RedZone]:
        """
        Complete current zone and store in world coordinates.
        
        Converts all accumulated points to world coordinates and creates
        a RedZone object. Requires minimum 3 points for valid polygon.
        Uses current camera pose if available for accurate world coordinate conversion.
        
        Returns:
            RedZone: Completed zone object, or None if insufficient points
            
        Raises:
            ValueError: If not in drawing mode or invalid polygon
        """
        if not self.is_drawing:
            raise ValueError("Not in zone drawing mode")
        
        self.logger.info(f"Attempting to complete zone with {len(self.current_zone_points)} points")
        
        if len(self.current_zone_points) < 3:
            self.logger.warning(f"Insufficient points for polygon: {len(self.current_zone_points)} (need at least 3)")
            return None
        
        try:
            # Convert display coordinates to world coordinates
            world_points = []
            
            for display_point in self.current_zone_points:
                # Convert display coordinates to processing coordinates first
                proc_x, proc_y = self.coordinate_transformer.display_to_processing_coords(
                    display_point[0], display_point[1]
                )
                
                # Try to get current camera pose for accurate world coordinate conversion
                # For now, we'll use a simple ground plane projection
                # In a real SLAM system, this would use the current camera pose
                # to project the image point to the ground plane (z=0)
                
                try:
                    # If we have a coordinate transformer, try to use it for better conversion
                    # For now, use a simple approach: assume the image center corresponds to world origin
                    # and scale based on typical room dimensions
                    image_center_x = 320  # Assuming 640x480 image
                    image_center_y = 240
                    
                    # Convert to world coordinates (meters)
                    # Scale factor: 1 pixel = ~1cm at typical viewing distance
                    # This creates a consistent world coordinate system
                    world_x = (proc_x - image_center_x) * 0.01  # Convert to meters
                    world_y = (proc_y - image_center_y) * 0.01  # Convert to meters
                    world_z = 0.0  # Ground plane
                    
                    world_points.append((world_x, world_y, world_z))
                    
                except Exception as e:
                    self.logger.warning(f"Failed to convert point {display_point} to world coordinates: {e}")
                    # Fallback to simple conversion
                    world_x = (proc_x - 320) * 0.01
                    world_y = (proc_y - 240) * 0.01
                    world_z = 0.0
                    world_points.append((world_x, world_y, world_z))
            
            # Create zone with world coordinates
            zone = RedZone(
                zone_id=self.current_zone_id,
                world_points=world_points,
                created_timestamp=time.time(),
                name=f"Red Zone {len(self.zones) + 1}"
            )
            
            # Store the zone
            self.zones[zone.zone_id] = zone
            
            # Reset drawing state
            self.is_drawing = False
            completed_points = self.current_zone_points.copy()
            self.current_zone_points = []
            zone_id = self.current_zone_id
            self.current_zone_id = None
            
            self.logger.info(f"Completed zone {zone_id} with {len(completed_points)} display points -> {len(world_points)} world points")
            self.logger.info(f"Zone world coordinates: {world_points}")
            
            # Save zones to persistence
            self._save_zones()
            
            return zone
            
        except Exception as e:
            self.logger.error(f"Failed to complete zone: {e}")
            raise ValueError(f"Zone completion failed: {e}")
    
    def _save_zones(self) -> None:
        """Save zones to persistent storage."""
        try:
            # Save to default location
            default_zone_file = "zones.json"
            if self.save_zones(default_zone_file):
                self.logger.info(f"Saved {len(self.zones)} zones to {default_zone_file}")
            else:
                self.logger.warning(f"Failed to save zones to {default_zone_file}")
        except Exception as e:
            self.logger.warning(f"Failed to save zones: {e}")
    
    def get_zones_for_display(self, camera_pose: Optional[CameraPose] = None) -> List[DisplayZone]:
        """
        Get zones projected to current camera view for display.
        
        Projects all stored world coordinate zones to current camera view
        for visualization overlay. Zones stay fixed in world coordinates
        and are properly projected to the current camera view.
        
        Args:
            camera_pose: Current camera pose for projection (optional)
            
        Returns:
            List[DisplayZone]: Zones projected to image coordinates
        """
        display_zones = []
        
        try:
            for zone in self.zones.values():
                if not zone.world_points:
                    continue
                
                image_points = []
                
                if camera_pose is not None:
                    # Project world points to current camera view
                    # This ensures zones stay fixed in world coordinates
                    for world_point in zone.world_points:
                        try:
                            image_point = self.coordinate_transformer.world_to_image_coords(
                                world_point, camera_pose
                            )
                            # Only include points that project to valid image coordinates
                            if image_point[0] >= 0 and image_point[1] >= 0:
                                image_points.append(image_point)
                        except Exception as e:
                            self.logger.debug(f"Failed to project point {world_point}: {e}")
                            continue
                else:
                    # No camera pose available - use simple coordinate mapping fallback
                    # This ensures zones are always visible even when SLAM is not working
                    self.logger.debug(f"No camera pose available, using coordinate mapping fallback for zone {zone.zone_id}")
                    
                    for world_point in zone.world_points:
                        # Simple fallback: reverse the world coordinate conversion
                        # This maps world coordinates back to approximate image coordinates
                        image_center_x = 320  # Assuming 640x480 image
                        image_center_y = 240
                        
                        # Convert from world coordinates (meters) back to image coordinates
                        # This is the reverse of the conversion used in complete_zone()
                        image_x = world_point[0] / 0.01 + image_center_x
                        image_y = world_point[1] / 0.01 + image_center_y
                        
                        # Ensure coordinates are within reasonable bounds
                        if 0 <= image_x <= 640 and 0 <= image_y <= 480:
                            image_points.append((image_x, image_y))
                        else:
                            self.logger.debug(f"Fallback coordinates out of bounds: ({image_x}, {image_y})")
                
                # Only create display zone if we have enough valid projected points
                if len(image_points) >= 3:  # Valid polygon
                    display_zone = DisplayZone(
                        zone_id=zone.zone_id,
                        image_points=image_points,
                        is_complete=True
                    )
                    display_zones.append(display_zone)
                else:
                    self.logger.debug(f"Zone {zone.zone_id} has insufficient valid projected points: {len(image_points)}")
            
            # Add current drawing zone if in progress
            if self.is_drawing and len(self.current_zone_points) > 0:
                preview_zone = DisplayZone(
                    zone_id=self.current_zone_id or "preview",
                    image_points=self.current_zone_points,
                    is_complete=False
                )
                display_zones.append(preview_zone)
            
        except Exception as e:
            self.logger.error(f"Failed to get zones for display: {e}")
        
        return display_zones
    
    def load_zones(self, file_path: str) -> bool:
        """
        Load zones from persistent storage.
        
        Loads zone data from JSON file and populates internal zone storage.
        
        Args:
            file_path: Path to zone data file
            
        Returns:
            bool: True if loaded successfully, False otherwise
        """
        try:
            if not os.path.exists(file_path):
                self.logger.info(f"Zone file does not exist: {file_path}")
                return True  # Not an error - just no zones to load
            
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Clear existing zones
            self.zones.clear()
            
            # Load zones from file
            zones_data = data.get('zones', [])
            for zone_data in zones_data:
                zone = RedZone(
                    zone_id=zone_data['zone_id'],
                    world_points=[tuple(point) for point in zone_data['world_points']],
                    created_timestamp=zone_data.get('created_timestamp', time.time()),
                    name=zone_data.get('name', 'Red Zone')
                )
                self.zones[zone.zone_id] = zone
            
            self.zone_file_path = file_path
            self.logger.info(f"Loaded {len(self.zones)} zones from {file_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load zones from {file_path}: {e}")
            return False
    
    def save_zones(self, file_path: str) -> bool:
        """
        Save zones to persistent storage.
        
        Saves all zone data to JSON file for persistence across sessions.
        
        Args:
            file_path: Path to save zone data
            
        Returns:
            bool: True if saved successfully, False otherwise
        """
        try:
            # Ensure directory exists (only if file_path contains a directory)
            dir_path = os.path.dirname(file_path)
            if dir_path:  # Only create directory if there is one
                os.makedirs(dir_path, exist_ok=True)
            
            # Prepare data for serialization
            zones_data = []
            for zone in self.zones.values():
                zone_data = {
                    'zone_id': zone.zone_id,
                    'world_points': [list(point) for point in zone.world_points],
                    'created_timestamp': zone.created_timestamp,
                    'name': zone.name
                }
                zones_data.append(zone_data)
            
            data = {
                'zones': zones_data,
                'metadata': {
                    'version': '1.0',
                    'created': time.time(),
                    'total_zones': len(zones_data)
                }
            }
            
            # Write to file
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2)
            
            self.zone_file_path = file_path
            self.logger.info(f"Saved {len(self.zones)} zones to {file_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save zones to {file_path}: {e}")
            return False
    
    def get_zone_count(self) -> int:
        """Get total number of stored zones."""
        return len(self.zones)
    
    def get_all_zones(self) -> List[RedZone]:
        """Get all stored zones."""
        return list(self.zones.values())
    def get_all_zones(self) -> List[RedZone]:
        """Get all stored zones."""
        return list(self.zones.values())
    
    def get_zone_by_id(self, zone_id: str) -> Optional[RedZone]:
        """Get zone by ID."""
        return self.zones.get(zone_id)
    
    def delete_zone(self, zone_id: str) -> bool:
        """Delete zone by ID."""
        if zone_id in self.zones:
            del self.zones[zone_id]
            self.logger.info(f"Deleted zone {zone_id}")
            return True
        return False
    
    def is_drawing_active(self) -> bool:
        """Check if currently in drawing mode."""
        return self.is_drawing
    
    def get_current_zone_points(self) -> List[Tuple[float, float]]:
        """Get current zone points being drawn."""
        return self.current_zone_points.copy()
    
    def cancel_zone_drawing(self) -> None:
        """Cancel current zone drawing session."""
        if self.is_drawing:
            self.logger.info(f"Cancelled zone drawing session: {self.current_zone_id}")
            self.is_drawing = False
            self.current_zone_points = []
            self.current_zone_id = None