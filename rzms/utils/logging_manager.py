"""
Logging and event management system for the Red Zone Monitoring System.

Provides comprehensive logging capabilities including event logging, performance monitoring,
intrusion event tracking, and log rotation management.
"""

import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from enum import Enum

from ..core.data_models import SystemConfiguration, Intrusion


class EventType(Enum):
    """Event types for system logging."""
    SYSTEM_START = "system_start"
    SYSTEM_STOP = "system_stop"
    INTRUSION_DETECTED = "intrusion_detected"
    INTRUSION_CLEARED = "intrusion_cleared"
    ZONE_CREATED = "zone_created"
    ZONE_DELETED = "zone_deleted"
    SLAM_TRACKING_LOST = "slam_tracking_lost"
    SLAM_TRACKING_RECOVERED = "slam_tracking_recovered"
    CONFIGURATION_CHANGED = "configuration_changed"
    PERFORMANCE_WARNING = "performance_warning"
    ERROR_OCCURRED = "error_occurred"


@dataclass
class SystemEvent:
    """System event data structure."""
    event_type: EventType
    timestamp: datetime
    message: str
    details: Dict[str, Any]
    severity: str = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert event to dictionary for serialization."""
        return {
            'event_type': self.event_type.value,
            'timestamp': self.timestamp.isoformat(),
            'message': self.message,
            'details': self.details,
            'severity': self.severity
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SystemEvent':
        """Create event from dictionary."""
        return cls(
            event_type=EventType(data['event_type']),
            timestamp=datetime.fromisoformat(data['timestamp']),
            message=data['message'],
            details=data['details'],
            severity=data.get('severity', 'INFO')
        )


class LoggingManager:
    """
    Comprehensive logging and event management system.
    
    Handles system events, intrusion logging, performance monitoring,
    and log file management with rotation and cleanup.
    """
    
    def __init__(self, config: SystemConfiguration):
        """
        Initialize logging manager.
        
        Args:
            config: System configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.events: List[SystemEvent] = []
        self.event_log_path = Path(config.log_file_path).parent / "events.json"
        self.intrusion_log_path = Path(config.log_file_path).parent / "intrusions.json"
        self.performance_log_path = Path(config.log_file_path).parent / "performance.json"
        
        # Ensure log directories exist
        self._ensure_log_directories()
        
        # Load existing events
        self._load_events()
    
    def _ensure_log_directories(self) -> None:
        """Ensure all log directories exist."""
        for log_path in [self.event_log_path, self.intrusion_log_path, self.performance_log_path]:
            log_path.parent.mkdir(parents=True, exist_ok=True)
    
    def _load_events(self) -> None:
        """Load existing events from file."""
        try:
            if self.event_log_path.exists():
                with open(self.event_log_path, 'r') as f:
                    events_data = json.load(f)
                    
                for event_data in events_data.get('events', []):
                    try:
                        event = SystemEvent.from_dict(event_data)
                        self.events.append(event)
                    except Exception as e:
                        self.logger.warning(f"Could not load event: {e}")
                        
        except Exception as e:
            self.logger.error(f"Error loading events: {e}")
    
    def log_event(self, event_type: EventType, message: str, 
                  details: Optional[Dict[str, Any]] = None, 
                  severity: str = "INFO") -> None:
        """
        Log a system event.
        
        Args:
            event_type: Type of event
            message: Human-readable message
            details: Additional event details
            severity: Event severity level
        """
        event = SystemEvent(
            event_type=event_type,
            timestamp=datetime.now(),
            message=message,
            details=details or {},
            severity=severity
        )
        
        self.events.append(event)
        
        # Log to standard logger
        log_level = getattr(logging, severity.upper(), logging.INFO)
        self.logger.log(log_level, f"{event_type.value}: {message}")
        
        # Save events if auto-save enabled
        if self.config.auto_save_enabled:
            self._save_events()
    
    def log_intrusion(self, intrusion: Intrusion) -> None:
        """
        Log an intrusion event with detailed information.
        
        Args:
            intrusion: Intrusion object to log
        """
        # Log as system event
        self.log_event(
            EventType.INTRUSION_DETECTED,
            f"Person {intrusion.person_id} entered zone {intrusion.zone_id}",
            {
                'person_id': intrusion.person_id,
                'zone_id': intrusion.zone_id,
                'world_position': intrusion.world_position,
                'confidence_frames': intrusion.confidence_frames
            },
            severity="WARNING"
        )
        
        # Log to intrusion-specific file
        self._log_intrusion_to_file(intrusion)
    
    def log_intrusion_cleared(self, person_id: int, zone_id: str) -> None:
        """
        Log when an intrusion is cleared.
        
        Args:
            person_id: ID of person who left zone
            zone_id: ID of zone that was cleared
        """
        self.log_event(
            EventType.INTRUSION_CLEARED,
            f"Person {person_id} left zone {zone_id}",
            {
                'person_id': person_id,
                'zone_id': zone_id
            },
            severity="INFO"
        )
    
    def log_performance_metrics(self, metrics: Dict[str, Any]) -> None:
        """
        Log performance metrics.
        
        Args:
            metrics: Performance metrics dictionary
        """
        # Check for performance warnings
        fps = metrics.get('fps', 0)
        memory_mb = metrics.get('memory_usage_mb', 0)
        
        if fps < self.config.performance_target_fps * 0.8:  # 80% of target
            self.log_event(
                EventType.PERFORMANCE_WARNING,
                f"Low FPS detected: {fps:.1f} (target: {self.config.performance_target_fps})",
                metrics,
                severity="WARNING"
            )
        
        if memory_mb > self.config.memory_usage_warning_threshold_mb:
            self.log_event(
                EventType.PERFORMANCE_WARNING,
                f"High memory usage: {memory_mb:.1f}MB (threshold: {self.config.memory_usage_warning_threshold_mb}MB)",
                metrics,
                severity="WARNING"
            )
        
        # Log to performance file
        self._log_performance_to_file(metrics)
    
    def log_configuration_change(self, parameter: str, old_value: Any, new_value: Any) -> None:
        """
        Log configuration parameter changes.
        
        Args:
            parameter: Parameter name that changed
            old_value: Previous value
            new_value: New value
        """
        self.log_event(
            EventType.CONFIGURATION_CHANGED,
            f"Configuration parameter '{parameter}' changed",
            {
                'parameter': parameter,
                'old_value': str(old_value),
                'new_value': str(new_value)
            },
            severity="INFO"
        )
    
    def log_slam_status_change(self, old_status: str, new_status: str, details: Optional[Dict[str, Any]] = None) -> None:
        """
        Log SLAM tracking status changes.
        
        Args:
            old_status: Previous tracking status
            new_status: New tracking status
            details: Additional status details
        """
        if new_status == "lost":
            event_type = EventType.SLAM_TRACKING_LOST
            severity = "WARNING"
        elif new_status == "tracking" and old_status in ["lost", "recovering"]:
            event_type = EventType.SLAM_TRACKING_RECOVERED
            severity = "INFO"
        else:
            return  # Don't log other status changes
        
        self.log_event(
            event_type,
            f"SLAM tracking status changed from {old_status} to {new_status}",
            details or {},
            severity=severity
        )
    
    def _log_intrusion_to_file(self, intrusion: Intrusion) -> None:
        """Log intrusion to dedicated intrusion file."""
        try:
            intrusion_data = {
                'timestamp': intrusion.timestamp,
                'person_id': intrusion.person_id,
                'zone_id': intrusion.zone_id,
                'world_position': intrusion.world_position,
                'confidence_frames': intrusion.confidence_frames
            }
            
            # Load existing intrusions
            intrusions = []
            if self.intrusion_log_path.exists():
                with open(self.intrusion_log_path, 'r') as f:
                    data = json.load(f)
                    intrusions = data.get('intrusions', [])
            
            # Add new intrusion
            intrusions.append(intrusion_data)
            
            # Save updated intrusions
            with open(self.intrusion_log_path, 'w') as f:
                json.dump({
                    'intrusions': intrusions,
                    'metadata': {
                        'total_intrusions': len(intrusions),
                        'last_updated': datetime.now().isoformat()
                    }
                }, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error logging intrusion to file: {e}")
    
    def _log_performance_to_file(self, metrics: Dict[str, Any]) -> None:
        """Log performance metrics to dedicated performance file."""
        try:
            performance_data = {
                'timestamp': datetime.now().isoformat(),
                'metrics': metrics
            }
            
            # Load existing performance data
            performance_logs = []
            if self.performance_log_path.exists():
                with open(self.performance_log_path, 'r') as f:
                    data = json.load(f)
                    performance_logs = data.get('performance_logs', [])
            
            # Add new performance data
            performance_logs.append(performance_data)
            
            # Keep only recent performance logs (last 1000 entries)
            if len(performance_logs) > 1000:
                performance_logs = performance_logs[-1000:]
            
            # Save updated performance data
            with open(self.performance_log_path, 'w') as f:
                json.dump({
                    'performance_logs': performance_logs,
                    'metadata': {
                        'total_entries': len(performance_logs),
                        'last_updated': datetime.now().isoformat()
                    }
                }, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error logging performance to file: {e}")
    
    def _save_events(self) -> None:
        """Save events to file."""
        try:
            events_data = {
                'events': [event.to_dict() for event in self.events],
                'metadata': {
                    'total_events': len(self.events),
                    'last_updated': datetime.now().isoformat()
                }
            }
            
            with open(self.event_log_path, 'w') as f:
                json.dump(events_data, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error saving events: {e}")
    
    def get_events(self, event_type: Optional[EventType] = None, 
                   since: Optional[datetime] = None,
                   severity: Optional[str] = None) -> List[SystemEvent]:
        """
        Get filtered events.
        
        Args:
            event_type: Filter by event type
            since: Filter events since this datetime
            severity: Filter by severity level
            
        Returns:
            List of filtered events
        """
        filtered_events = self.events
        
        if event_type:
            filtered_events = [e for e in filtered_events if e.event_type == event_type]
        
        if since:
            filtered_events = [e for e in filtered_events if e.timestamp >= since]
        
        if severity:
            filtered_events = [e for e in filtered_events if e.severity == severity]
        
        return filtered_events
    
    def get_intrusion_summary(self, since: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Get intrusion summary statistics.
        
        Args:
            since: Get intrusions since this datetime
            
        Returns:
            Dictionary with intrusion statistics
        """
        intrusion_events = self.get_events(EventType.INTRUSION_DETECTED, since)
        
        zone_counts = {}
        person_counts = {}
        
        for event in intrusion_events:
            zone_id = event.details.get('zone_id')
            person_id = event.details.get('person_id')
            
            if zone_id:
                zone_counts[zone_id] = zone_counts.get(zone_id, 0) + 1
            
            if person_id:
                person_counts[person_id] = person_counts.get(person_id, 0) + 1
        
        return {
            'total_intrusions': len(intrusion_events),
            'intrusions_by_zone': zone_counts,
            'intrusions_by_person': person_counts,
            'time_period': since.isoformat() if since else "all_time"
        }
    
    def cleanup_old_logs(self) -> bool:
        """
        Clean up old log files based on retention policy.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            cutoff_date = datetime.now() - timedelta(days=self.config.log_retention_days)
            
            # Clean up old events
            self.events = [e for e in self.events if e.timestamp >= cutoff_date]
            
            # Save cleaned events
            self._save_events()
            
            # Clean up old log files in directory
            log_dir = Path(self.config.log_file_path).parent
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
    
    def export_logs(self, export_path: str, 
                    event_types: Optional[List[EventType]] = None,
                    since: Optional[datetime] = None) -> bool:
        """
        Export logs to a file.
        
        Args:
            export_path: Path to export logs
            event_types: Filter by event types
            since: Export events since this datetime
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Filter events
            filtered_events = self.events
            
            if event_types:
                filtered_events = [e for e in filtered_events if e.event_type in event_types]
            
            if since:
                filtered_events = [e for e in filtered_events if e.timestamp >= since]
            
            # Prepare export data
            export_data = {
                'exported': datetime.now().isoformat(),
                'filter_criteria': {
                    'event_types': [et.value for et in event_types] if event_types else None,
                    'since': since.isoformat() if since else None
                },
                'events': [event.to_dict() for event in filtered_events],
                'summary': {
                    'total_events': len(filtered_events),
                    'event_type_counts': {}
                }
            }
            
            # Calculate event type counts
            for event in filtered_events:
                event_type = event.event_type.value
                export_data['summary']['event_type_counts'][event_type] = \
                    export_data['summary']['event_type_counts'].get(event_type, 0) + 1
            
            # Write export file
            export_file = Path(export_path)
            export_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(export_file, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            self.logger.info(f"Logs exported to {export_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error exporting logs: {e}")
            return False