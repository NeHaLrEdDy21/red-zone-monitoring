"""
Zone monitoring and intrusion detection.

This module implements the ZoneMonitorInterface for real-time
intrusion detection with world coordinate comparison and alert management.
"""

import time
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

from ..core.interfaces import ZoneMonitorInterface
from ..core.data_models import TrackedPerson, RedZone, Intrusion
from ..utils.error_handling import get_error_handler, ComponentStatus


@dataclass
class PersonZoneState:
    """Track per-person zone intrusion state."""
    person_id: int
    current_zone_id: Optional[str] = None
    entry_time: Optional[float] = None
    confirmation_frames: int = 0
    last_position: Optional[Tuple[float, float, float]] = None


class ZoneMonitor(ZoneMonitorInterface):
    """
    Real-time intrusion detection with world coordinate comparison.
    
    This class implements point-in-polygon testing for world coordinates,
    alert management with per-person state tracking, confirmation mechanism
    to reduce false positives, and alert timing with visual feedback.
    
    Requirements: 9.1, 9.2, 9.3, 9.4, 9.5
    """
    
    def __init__(self, confirmation_frames: int = 3, alert_timeout_ms: float = 100.0):
        """
        Initialize zone monitor.
        
        Args:
            confirmation_frames: Number of consecutive frames required to confirm intrusion
            alert_timeout_ms: Maximum time for alert triggering (requirement 9.2)
        """
        self.confirmation_frames = confirmation_frames
        self.alert_timeout_ms = alert_timeout_ms
        
        # Initialize error handling
        self.error_handler = get_error_handler()
        self.error_handler.register_component("ZoneMonitor", is_critical=True, max_recovery_attempts=2)
        self.error_handler.register_recovery_strategy("ZoneMonitor", self._recover_zone_monitor)
        
        # Track per-person zone states
        self.person_states: Dict[int, PersonZoneState] = {}
        
        # Track active intrusions
        self.active_intrusions: List[Intrusion] = []
        
        # Performance tracking
        self.last_check_time = 0.0
        
        # Error tracking
        self._consecutive_failures = 0
        
        self.logger = logging.getLogger("ZoneMonitor")
        
    def check_intrusions(self, tracked_people: List[TrackedPerson],
                        zones: List[RedZone]) -> List[Intrusion]:
        """
        Check if any people are in red zones.
        
        Implements real-time intrusion detection with confirmation mechanism
        to reduce false positives (requirement 9.5).
        
        Args:
            tracked_people: List of currently tracked people
            zones: List of active red zones
            
        Returns:
            List of new intrusion events
            
        Requirements: 9.1, 9.3, 9.4
        """
        # Check if component is operational
        if not self.error_handler.is_component_operational("ZoneMonitor"):
            self.logger.warning("ZoneMonitor not operational, returning empty intrusions")
            return []
        
        start_time = time.time()
        new_intrusions = []
        
        try:
            with self.error_handler.handle_component_operation("ZoneMonitor", "intrusion_detection"):
                # Log zone monitoring status
                self.logger.debug(f"Checking {len(tracked_people)} people against {len(zones)} zones")
                
                # Clean up states for people no longer being tracked
                active_person_ids = {person.track_id for person in tracked_people}
                self.person_states = {
                    pid: state for pid, state in self.person_states.items()
                    if pid in active_person_ids
                }
                
                # Check each person against all zones
                for person in tracked_people:
                    if person.world_position is None:
                        self.logger.debug(f"Person {person.track_id} has no world position, skipping zone check")
                        continue
                        
                    # Get or create person state
                    if person.track_id not in self.person_states:
                        self.person_states[person.track_id] = PersonZoneState(person.track_id)
                    
                    person_state = self.person_states[person.track_id]
                    person_state.last_position = person.world_position
                    
                    # Check if person is in any zone
                    current_zone = None
                    for zone in zones:
                        if self.is_point_in_zone(person.world_position, zone):
                            current_zone = zone.zone_id
                            self.logger.info(f"Person {person.track_id} detected in zone {zone.zone_id} at world position {person.world_position}")
                            break
                    
                    if current_zone is None:
                        self.logger.debug(f"Person {person.track_id} at world position {person.world_position} is not in any zone")
                    
                    # Update person zone state and handle intrusions
                    intrusion = self._update_person_zone_state(person, person_state, current_zone)
                    if intrusion:
                        self.logger.warning(f"INTRUSION ALERT: Person {person.track_id} in zone {intrusion.zone_id}")
                        new_intrusions.append(intrusion)
                
                # Reset failure tracking on success
                self._consecutive_failures = 0
                
        except Exception as e:
            self._consecutive_failures += 1
            
            # Report error to error handler
            operational = self.error_handler.report_error("ZoneMonitor", e, "intrusion_detection")
            
            if not operational:
                self.logger.error(f"ZoneMonitor failed, returning empty intrusions")
            
            new_intrusions = []
        
        # Update performance tracking
        self.last_check_time = (time.time() - start_time) * 1000  # Convert to ms
        
        return new_intrusions
    
    def is_point_in_zone(self, point: Tuple[float, float, float],
                        zone: RedZone) -> bool:
        """
        Test if world coordinate point is inside zone polygon.
        
        Uses ray casting algorithm for point-in-polygon testing.
        Only considers x,y coordinates (ignores z for ground plane projection).
        
        Args:
            point: World coordinates (x, y, z)
            zone: Red zone to test against
            
        Returns:
            True if point is inside zone, False otherwise
            
        Requirements: 9.1
        """
        if len(zone.world_points) < 3:
            self.logger.debug(f"Zone {zone.zone_id} has insufficient points: {len(zone.world_points)}")
            return False  # Need at least 3 points for a polygon
        
        x, y, _ = point  # Ignore z coordinate for 2D polygon test
        
        self.logger.debug(f"Testing point ({x:.3f}, {y:.3f}) against zone {zone.zone_id}")
        self.logger.debug(f"Zone points: {zone.world_points}")
        
        # Ray casting algorithm
        inside = False
        j = len(zone.world_points) - 1
        
        for i in range(len(zone.world_points)):
            xi, yi, _ = zone.world_points[i]
            xj, yj, _ = zone.world_points[j]
            
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        
        self.logger.debug(f"Point ({x:.3f}, {y:.3f}) in zone {zone.zone_id}: {inside}")
        return inside
    
    def update_intrusion_states(self, intrusions: List[Intrusion]) -> None:
        """
        Update intrusion state tracking and confirmation.
        
        Manages active intrusions list and handles intrusion lifecycle.
        
        Args:
            intrusions: Current intrusion events
            
        Requirements: 9.2, 9.5
        """
        # Add new intrusions to active list
        for intrusion in intrusions:
            # Check if this is a new intrusion or update to existing
            existing = None
            for active in self.active_intrusions:
                if (active.person_id == intrusion.person_id and 
                    active.zone_id == intrusion.zone_id):
                    existing = active
                    break
            
            if existing:
                # Update existing intrusion
                existing.confidence_frames = intrusion.confidence_frames
                existing.world_position = intrusion.world_position
                existing.timestamp = intrusion.timestamp
            else:
                # Add new intrusion
                self.active_intrusions.append(intrusion)
        
        # Remove intrusions that are no longer active
        current_time = time.time()
        self.active_intrusions = [
            intrusion for intrusion in self.active_intrusions
            if self._is_intrusion_still_active(intrusion, current_time)
        ]
    
    def get_active_intrusions(self) -> List[Intrusion]:
        """
        Get currently active intrusion events.
        
        Returns:
            List of active intrusions
            
        Requirements: 9.3
        """
        return self.active_intrusions.copy()
    
    def _recover_zone_monitor(self) -> bool:
        """
        Attempt to recover zone monitor from failure.
        
        Returns:
            True if recovery successful, False otherwise
        """
        try:
            self.logger.info("Attempting ZoneMonitor recovery...")
            
            # Clear corrupted state data
            self.person_states.clear()
            self.active_intrusions.clear()
            
            # Reset performance tracking
            self.last_check_time = 0.0
            self._consecutive_failures = 0
            
            self.logger.info("ZoneMonitor recovery successful")
            return True
            
        except Exception as e:
            self.logger.error(f"ZoneMonitor recovery failed: {e}")
            return False
    
    def _update_person_zone_state(self, person: TrackedPerson, 
                                 person_state: PersonZoneState,
                                 current_zone: Optional[str]) -> Optional[Intrusion]:
        """
        Update person's zone state and return intrusion if confirmed.
        
        Implements confirmation mechanism requiring multiple consecutive frames
        to reduce false positives (requirement 9.5).
        
        Args:
            person: Tracked person
            person_state: Person's zone state
            current_zone: Zone ID if person is currently in a zone, None otherwise
            
        Returns:
            Intrusion event if confirmed, None otherwise
        """
        current_time = time.time()
        
        if current_zone is None:
            # Person not in any zone
            if person_state.current_zone_id is not None:
                # Person exited zone - clear alert for that person (requirement 9.3)
                self._clear_person_intrusion(person.track_id, person_state.current_zone_id)
                self.logger.info(f"Person {person.track_id} exited zone {person_state.current_zone_id}")
            
            # Reset state
            person_state.current_zone_id = None
            person_state.entry_time = None
            person_state.confirmation_frames = 0
            return None
        
        if person_state.current_zone_id == current_zone:
            # Person still in same zone - increment confirmation
            person_state.confirmation_frames += 1
            self.logger.debug(f"Person {person.track_id} confirmation frames: {person_state.confirmation_frames}/{self.confirmation_frames}")
            
        else:
            # Person entered new zone or switched zones
            if person_state.current_zone_id is not None:
                # Clear previous zone intrusion
                self._clear_person_intrusion(person.track_id, person_state.current_zone_id)
            
            # Start tracking new zone entry
            person_state.current_zone_id = current_zone
            person_state.entry_time = current_time
            person_state.confirmation_frames = 1
            
            self.logger.info(f"Person {person.track_id} entered zone {current_zone}")
        
        # Check if we need to trigger alert (requirement 9.2: within 100ms)
        if (person_state.confirmation_frames >= self.confirmation_frames and
            person_state.entry_time is not None):
            
            # Create confirmed intrusion
            intrusion = Intrusion(
                person_id=person.track_id,
                zone_id=current_zone,
                world_position=person.world_position,
                timestamp=current_time,
                confidence_frames=person_state.confirmation_frames
            )
            
            self.logger.warning(f"Confirmed intrusion: Person {person.track_id} in zone {current_zone} (frames: {person_state.confirmation_frames})")
            return intrusion
        
        return None
    
    def _clear_person_intrusion(self, person_id: int, zone_id: str) -> None:
        """Clear intrusion for specific person and zone."""
        self.active_intrusions = [
            intrusion for intrusion in self.active_intrusions
            if not (intrusion.person_id == person_id and intrusion.zone_id == zone_id)
        ]
    
    def _is_intrusion_still_active(self, intrusion: Intrusion, current_time: float) -> bool:
        """
        Check if intrusion is still active based on person state.
        
        An intrusion is considered inactive if:
        1. The person is no longer being tracked
        2. The person has exited the zone
        3. The intrusion is too old (stale)
        """
        # Check if person state exists and is still in the zone
        person_state = self.person_states.get(intrusion.person_id)
        if person_state is None:
            return False  # Person no longer tracked
        
        if person_state.current_zone_id != intrusion.zone_id:
            return False  # Person no longer in this zone
        
        # Check for stale intrusions (older than 30 seconds)
        if current_time - intrusion.timestamp > 30.0:
            return False
        
        return True
    
    def get_performance_stats(self) -> dict:
        """Get performance statistics for monitoring."""
        return {
            'last_check_time_ms': self.last_check_time,
            'active_intrusions_count': len(self.active_intrusions),
            'tracked_people_count': len(self.person_states),
            'alert_timeout_ms': self.alert_timeout_ms,
            'confirmation_frames': self.confirmation_frames
        }
    
    def reset(self) -> None:
        """Reset all tracking state."""
        self.person_states.clear()
        self.active_intrusions.clear()
        self.last_check_time = 0.0