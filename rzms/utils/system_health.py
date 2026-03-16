"""
System-wide health monitoring and error coordination.

This module provides centralized health monitoring for the entire
Red Zone Monitoring System, coordinating error handling across
all components and providing system-level recovery strategies.

Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 15.2, 15.3
"""

import time
import logging
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass
from enum import Enum

from .error_handling import get_error_handler, ComponentStatus, ErrorSeverity
from .logging import setup_logger


class SystemMode(Enum):
    """System operational modes."""
    NORMAL = "normal"
    DEGRADED = "degraded"
    EMERGENCY = "emergency"
    MAINTENANCE = "maintenance"


@dataclass
class SystemHealthReport:
    """Comprehensive system health report."""
    system_mode: SystemMode
    overall_status: str
    component_count: int
    healthy_components: int
    degraded_components: int
    failed_components: int
    recent_errors: int
    uptime_seconds: float
    performance_summary: Dict[str, Any]
    recommendations: List[str]


class SystemHealthMonitor:
    """
    System-wide health monitoring and coordination.
    
    Provides:
    - Centralized health monitoring across all components
    - System-level recovery coordination
    - Performance degradation detection
    - Automatic mode switching based on component health
    - Health reporting and recommendations
    """
    
    def __init__(self, log_file: Optional[str] = None):
        """
        Initialize system health monitor.
        
        Args:
            log_file: Optional log file for health monitoring
        """
        self.logger = setup_logger("SystemHealth", "INFO", log_file)
        self.error_handler = get_error_handler()
        
        # System state
        self.system_mode = SystemMode.NORMAL
        self.start_time = time.time()
        self.last_health_check = time.time()
        
        # Component dependencies and criticality
        self.component_dependencies = {
            "YOLO": ["PersonTracker"],
            "SLAM": ["CoordinateTransformer"],
            "CoordinateTransformer": ["ZoneManager", "ZoneMonitor"],
            "PersonTracker": ["ZoneMonitor"],
            "ZoneManager": [],
            "ZoneMonitor": [],
            "FrameRenderer": [],
            "UIHandler": []
        }
        
        # Critical components that affect system operation
        self.critical_components = {
            "YOLO", "SLAM", "CoordinateTransformer", "ZoneMonitor"
        }
        
        # Performance thresholds
        self.performance_thresholds = {
            "max_processing_time_ms": 100.0,  # Max time per frame
            "min_fps": 10.0,  # Minimum acceptable FPS
            "max_error_rate": 0.05,  # Max 5% error rate
            "max_recovery_attempts": 3
        }
        
        # Health check callbacks
        self.health_callbacks: List[Callable[[], Dict[str, Any]]] = []
        
        self.logger.info("System health monitor initialized")
    
    def register_component_dependencies(self) -> None:
        """Register component dependencies with the error handler."""
        for component, dependencies in self.component_dependencies.items():
            self.error_handler.register_dependencies(component, dependencies)
            
            # Register critical components
            is_critical = component in self.critical_components
            self.error_handler.register_component(component, is_critical=is_critical)
    
    def register_health_callback(self, callback: Callable[[], Dict[str, Any]]) -> None:
        """
        Register a callback for health data collection.
        
        Args:
            callback: Function that returns health metrics
        """
        self.health_callbacks.append(callback)
    
    def check_system_health(self) -> SystemHealthReport:
        """
        Perform comprehensive system health check.
        
        Returns:
            Detailed system health report
        """
        current_time = time.time()
        
        # Get component health from error handler
        error_report = self.error_handler.get_system_health_report()
        
        # Analyze component status
        component_stats = self._analyze_component_health(error_report["components"])
        
        # Collect performance data
        performance_data = self._collect_performance_data()
        
        # Determine system mode
        new_mode = self._determine_system_mode(component_stats, performance_data)
        if new_mode != self.system_mode:
            self._handle_mode_change(self.system_mode, new_mode)
            self.system_mode = new_mode
        
        # Generate recommendations
        recommendations = self._generate_recommendations(component_stats, performance_data)
        
        # Create health report
        report = SystemHealthReport(
            system_mode=self.system_mode,
            overall_status=error_report["system_status"],
            component_count=len(error_report["components"]),
            healthy_components=component_stats["healthy"],
            degraded_components=component_stats["degraded"],
            failed_components=component_stats["failed"],
            recent_errors=error_report["recent_errors"],
            uptime_seconds=current_time - self.start_time,
            performance_summary=performance_data,
            recommendations=recommendations
        )
        
        self.last_health_check = current_time
        
        # Log health status periodically
        if current_time - self.last_health_check > 60:  # Every minute
            self._log_health_summary(report)
        
        return report
    
    def handle_system_emergency(self, reason: str) -> None:
        """
        Handle system emergency situation.
        
        Args:
            reason: Reason for emergency mode
        """
        self.logger.critical(f"System emergency triggered: {reason}")
        self.system_mode = SystemMode.EMERGENCY
        
        # Disable non-critical components
        for component in self.error_handler.component_health:
            if component not in self.critical_components:
                self.error_handler.disable_component(component)
                self.logger.warning(f"Disabled non-critical component: {component}")
    
    def attempt_system_recovery(self) -> bool:
        """
        Attempt system-wide recovery.
        
        Returns:
            True if recovery successful, False otherwise
        """
        self.logger.info("Attempting system-wide recovery...")
        
        recovery_success = True
        
        # Try to recover failed critical components
        for component_name, health in self.error_handler.component_health.items():
            if (component_name in self.critical_components and 
                health.status == ComponentStatus.FAILED):
                
                self.logger.info(f"Attempting recovery for critical component: {component_name}")
                
                # Reset component health
                self.error_handler.reset_component(component_name)
                
                # Component-specific recovery will be handled by registered strategies
                
        # Check if recovery was successful
        health_report = self.check_system_health()
        if health_report.failed_components == 0:
            self.system_mode = SystemMode.NORMAL
            self.logger.info("System recovery successful")
            return True
        else:
            self.logger.error("System recovery failed")
            return False
    
    def get_component_status_summary(self) -> Dict[str, str]:
        """Get a summary of all component statuses."""
        summary = {}
        for name, health in self.error_handler.component_health.items():
            summary[name] = health.status.value
        return summary
    
    def _analyze_component_health(self, components: Dict[str, Any]) -> Dict[str, int]:
        """Analyze component health statistics."""
        stats = {"healthy": 0, "degraded": 0, "failed": 0, "disabled": 0}
        
        for component_data in components.values():
            status = component_data["status"]
            if status == "healthy":
                stats["healthy"] += 1
            elif status in ["degraded", "recovering"]:
                stats["degraded"] += 1
            elif status == "failed":
                stats["failed"] += 1
            elif status == "disabled":
                stats["disabled"] += 1
        
        return stats
    
    def _collect_performance_data(self) -> Dict[str, Any]:
        """Collect performance data from registered callbacks."""
        performance_data = {
            "total_callbacks": len(self.health_callbacks),
            "collection_time": time.time()
        }
        
        for i, callback in enumerate(self.health_callbacks):
            try:
                data = callback()
                performance_data[f"callback_{i}"] = data
            except Exception as e:
                self.logger.warning(f"Health callback {i} failed: {e}")
                performance_data[f"callback_{i}"] = {"error": str(e)}
        
        return performance_data
    
    def _determine_system_mode(self, component_stats: Dict[str, int], 
                              performance_data: Dict[str, Any]) -> SystemMode:
        """Determine appropriate system mode based on health data."""
        
        # Check for emergency conditions
        if component_stats["failed"] > 0:
            # Check if any failed components are critical
            for name, health in self.error_handler.component_health.items():
                if (name in self.critical_components and 
                    health.status == ComponentStatus.FAILED):
                    return SystemMode.EMERGENCY
        
        # Check for degraded conditions
        if (component_stats["degraded"] > 0 or 
            component_stats["failed"] > 0):
            return SystemMode.DEGRADED
        
        return SystemMode.NORMAL
    
    def _handle_mode_change(self, old_mode: SystemMode, new_mode: SystemMode) -> None:
        """Handle system mode changes."""
        self.logger.warning(f"System mode changed: {old_mode.value} -> {new_mode.value}")
        
        if new_mode == SystemMode.EMERGENCY:
            self.handle_system_emergency("Critical component failure")
        elif new_mode == SystemMode.DEGRADED:
            self.logger.warning("System operating in degraded mode")
        elif new_mode == SystemMode.NORMAL and old_mode != SystemMode.NORMAL:
            self.logger.info("System restored to normal operation")
    
    def _generate_recommendations(self, component_stats: Dict[str, int], 
                                 performance_data: Dict[str, Any]) -> List[str]:
        """Generate system health recommendations."""
        recommendations = []
        
        if component_stats["failed"] > 0:
            recommendations.append("Critical components have failed - immediate attention required")
        
        if component_stats["degraded"] > 0:
            recommendations.append("Some components are degraded - monitor closely")
        
        # Check error rate
        error_report = self.error_handler.get_system_health_report()
        if error_report["recent_errors"] > 10:
            recommendations.append("High error rate detected - investigate root causes")
        
        # Check uptime
        uptime_hours = (time.time() - self.start_time) / 3600
        if uptime_hours > 24:
            recommendations.append("System has been running for >24 hours - consider restart")
        
        if not recommendations:
            recommendations.append("System operating normally")
        
        return recommendations
    
    def _log_health_summary(self, report: SystemHealthReport) -> None:
        """Log a summary of system health."""
        self.logger.info(
            f"System Health: {report.system_mode.value} | "
            f"Components: {report.healthy_components}H/{report.degraded_components}D/"
            f"{report.failed_components}F | "
            f"Errors: {report.recent_errors} | "
            f"Uptime: {report.uptime_seconds/3600:.1f}h"
        )


# Global system health monitor instance
_global_health_monitor: Optional[SystemHealthMonitor] = None


def get_system_health_monitor() -> SystemHealthMonitor:
    """Get the global system health monitor instance."""
    global _global_health_monitor
    if _global_health_monitor is None:
        _global_health_monitor = SystemHealthMonitor()
    return _global_health_monitor


def initialize_system_health_monitor(log_file: Optional[str] = None) -> SystemHealthMonitor:
    """Initialize the global system health monitor."""
    global _global_health_monitor
    _global_health_monitor = SystemHealthMonitor(log_file)
    return _global_health_monitor