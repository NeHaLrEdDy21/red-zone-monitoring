"""
Comprehensive error handling and recovery system for the Red Zone Monitoring System.

This module provides:
- Component isolation to prevent cascade failures
- Graceful degradation mechanisms
- Automatic recovery strategies
- Centralized error logging and reporting

Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 15.2, 15.3
"""

import logging
import time
import traceback
from enum import Enum
from typing import Dict, Any, Optional, Callable, List
from dataclasses import dataclass, field
from contextlib import contextmanager

from .logging import setup_logger


class ComponentStatus(Enum):
    """Component operational status."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILED = "failed"
    RECOVERING = "recovering"
    DISABLED = "disabled"


class ErrorSeverity(Enum):
    """Error severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class ComponentError:
    """Represents an error that occurred in a system component."""
    component_name: str
    error_type: str
    message: str
    severity: ErrorSeverity
    timestamp: float
    traceback_info: Optional[str] = None
    recovery_attempted: bool = False
    recovery_successful: bool = False


@dataclass
class ComponentHealth:
    """Tracks the health status of a system component."""
    name: str
    status: ComponentStatus = ComponentStatus.HEALTHY
    last_error: Optional[ComponentError] = None
    error_count: int = 0
    consecutive_failures: int = 0
    last_success_time: float = field(default_factory=time.time)
    last_failure_time: Optional[float] = None
    recovery_attempts: int = 0
    max_recovery_attempts: int = 3
    is_critical: bool = True  # Whether component failure affects system operation


class ErrorHandler:
    """
    Centralized error handling and component health management.
    
    Provides:
    - Component isolation to prevent cascade failures
    - Graceful degradation strategies
    - Automatic recovery mechanisms
    - Error logging and reporting
    """
    
    def __init__(self, log_file: Optional[str] = None):
        """
        Initialize error handler.
        
        Args:
            log_file: Optional log file path for error logging
        """
        self.logger = setup_logger("ErrorHandler", "INFO", log_file)
        self.component_health: Dict[str, ComponentHealth] = {}
        self.error_history: List[ComponentError] = []
        self.max_error_history = 1000
        self.system_degraded = False
        
        # Recovery strategies for different component types
        self.recovery_strategies: Dict[str, Callable] = {}
        
        # Component dependencies - if a component fails, which others are affected
        self.component_dependencies: Dict[str, List[str]] = {}
        
        self.logger.info("Error handler initialized")
    
    def register_component(self, name: str, is_critical: bool = True, 
                          max_recovery_attempts: int = 3) -> None:
        """
        Register a component for health monitoring.
        
        Args:
            name: Component name
            is_critical: Whether component failure affects system operation
            max_recovery_attempts: Maximum recovery attempts before marking as failed
        """
        self.component_health[name] = ComponentHealth(
            name=name,
            is_critical=is_critical,
            max_recovery_attempts=max_recovery_attempts
        )
        self.logger.info(f"Registered component: {name} (critical: {is_critical})")
    
    def register_recovery_strategy(self, component_name: str, 
                                 recovery_func: Callable) -> None:
        """
        Register a recovery strategy for a component.
        
        Args:
            component_name: Name of the component
            recovery_func: Function to call for recovery (should return bool for success)
        """
        self.recovery_strategies[component_name] = recovery_func
        self.logger.info(f"Registered recovery strategy for {component_name}")
    
    def register_dependencies(self, component_name: str, 
                            dependencies: List[str]) -> None:
        """
        Register component dependencies.
        
        Args:
            component_name: Name of the component
            dependencies: List of components that depend on this component
        """
        self.component_dependencies[component_name] = dependencies
        self.logger.info(f"Registered dependencies for {component_name}: {dependencies}")
    
    @contextmanager
    def handle_component_operation(self, component_name: str, 
                                 operation_name: str = "operation"):
        """
        Context manager for handling component operations with error isolation.
        
        Args:
            component_name: Name of the component
            operation_name: Description of the operation
            
        Usage:
            with error_handler.handle_component_operation("YOLO", "detection"):
                result = detector.detect_people(frame)
        """
        if component_name not in self.component_health:
            self.register_component(component_name)
        
        health = self.component_health[component_name]
        
        # Check if component is disabled
        if health.status == ComponentStatus.DISABLED:
            self.logger.warning(f"Component {component_name} is disabled, skipping {operation_name}")
            yield None
            return
        
        try:
            # Mark operation start
            start_time = time.time()
            self.logger.debug(f"Starting {operation_name} for {component_name}")
            
            yield self
            
            # Operation successful
            self._record_success(component_name)
            
            duration = time.time() - start_time
            self.logger.debug(f"Completed {operation_name} for {component_name} in {duration:.3f}s")
            
        except Exception as e:
            # Handle the error
            error = ComponentError(
                component_name=component_name,
                error_type=type(e).__name__,
                message=f"{operation_name} failed: {str(e)}",
                severity=self._determine_severity(e),
                timestamp=time.time(),
                traceback_info=traceback.format_exc()
            )
            
            self._handle_error(error)
            
            # Re-raise if critical and no recovery possible
            if health.is_critical and health.status == ComponentStatus.FAILED:
                raise
    
    def report_error(self, component_name: str, error: Exception, 
                    operation: str = "unknown", severity: Optional[ErrorSeverity] = None) -> bool:
        """
        Report an error for a component.
        
        Args:
            component_name: Name of the component
            error: The exception that occurred
            operation: Description of the operation that failed
            severity: Error severity (auto-determined if None)
            
        Returns:
            True if component is still operational, False if failed
        """
        if component_name not in self.component_health:
            self.register_component(component_name)
        
        error_obj = ComponentError(
            component_name=component_name,
            error_type=type(error).__name__,
            message=f"{operation}: {str(error)}",
            severity=severity or self._determine_severity(error),
            timestamp=time.time(),
            traceback_info=traceback.format_exc()
        )
        
        return self._handle_error(error_obj)
    
    def get_component_status(self, component_name: str) -> ComponentStatus:
        """Get the current status of a component."""
        if component_name not in self.component_health:
            return ComponentStatus.HEALTHY
        return self.component_health[component_name].status
    
    def is_component_operational(self, component_name: str) -> bool:
        """Check if a component is operational (not failed or disabled)."""
        status = self.get_component_status(component_name)
        return status not in [ComponentStatus.FAILED, ComponentStatus.DISABLED]
    
    def get_system_health_report(self) -> Dict[str, Any]:
        """Get a comprehensive system health report."""
        report = {
            "system_status": "degraded" if self.system_degraded else "healthy",
            "components": {},
            "recent_errors": len([e for e in self.error_history 
                                if time.time() - e.timestamp < 300]),  # Last 5 minutes
            "total_errors": len(self.error_history)
        }
        
        for name, health in self.component_health.items():
            report["components"][name] = {
                "status": health.status.value,
                "error_count": health.error_count,
                "consecutive_failures": health.consecutive_failures,
                "last_success": health.last_success_time,
                "last_failure": health.last_failure_time,
                "recovery_attempts": health.recovery_attempts,
                "is_critical": health.is_critical
            }
        
        return report
    
    def reset_component(self, component_name: str) -> None:
        """Reset a component's health status."""
        if component_name in self.component_health:
            health = self.component_health[component_name]
            health.status = ComponentStatus.HEALTHY
            health.consecutive_failures = 0
            health.recovery_attempts = 0
            health.last_error = None
            self.logger.info(f"Reset component health for {component_name}")
    
    def disable_component(self, component_name: str) -> None:
        """Disable a component (manual intervention)."""
        if component_name in self.component_health:
            self.component_health[component_name].status = ComponentStatus.DISABLED
            self.logger.warning(f"Component {component_name} manually disabled")
    
    def enable_component(self, component_name: str) -> None:
        """Re-enable a disabled component."""
        if component_name in self.component_health:
            health = self.component_health[component_name]
            if health.status == ComponentStatus.DISABLED:
                health.status = ComponentStatus.HEALTHY
                health.consecutive_failures = 0
                health.recovery_attempts = 0
                self.logger.info(f"Component {component_name} re-enabled")
    
    def _handle_error(self, error: ComponentError) -> bool:
        """
        Handle a component error with recovery strategies.
        
        Returns:
            True if component is still operational, False if failed
        """
        # Add to error history
        self.error_history.append(error)
        if len(self.error_history) > self.max_error_history:
            self.error_history.pop(0)
        
        # Update component health
        health = self.component_health[error.component_name]
        health.last_error = error
        health.error_count += 1
        health.consecutive_failures += 1
        health.last_failure_time = error.timestamp
        
        # Log the error
        log_level = {
            ErrorSeverity.LOW: logging.INFO,
            ErrorSeverity.MEDIUM: logging.WARNING,
            ErrorSeverity.HIGH: logging.ERROR,
            ErrorSeverity.CRITICAL: logging.CRITICAL
        }[error.severity]
        
        self.logger.log(log_level, 
                       f"Component {error.component_name} error: {error.message}")
        
        if error.traceback_info and error.severity in [ErrorSeverity.HIGH, ErrorSeverity.CRITICAL]:
            self.logger.debug(f"Traceback for {error.component_name}:\n{error.traceback_info}")
        
        # Determine component status based on error severity and history
        if error.severity == ErrorSeverity.CRITICAL:
            health.status = ComponentStatus.FAILED
        elif health.consecutive_failures >= 3:
            health.status = ComponentStatus.DEGRADED
        elif health.consecutive_failures >= 5:
            health.status = ComponentStatus.FAILED
        
        # Attempt recovery if available and not exceeded max attempts
        if (health.status in [ComponentStatus.DEGRADED, ComponentStatus.FAILED] and
            health.recovery_attempts < health.max_recovery_attempts and
            error.component_name in self.recovery_strategies):
            
            self._attempt_recovery(error.component_name)
        
        # Update system status
        self._update_system_status()
        
        # Handle dependent components
        self._handle_dependent_components(error.component_name)
        
        return health.status not in [ComponentStatus.FAILED, ComponentStatus.DISABLED]
    
    def _record_success(self, component_name: str) -> None:
        """Record a successful operation for a component."""
        health = self.component_health[component_name]
        health.last_success_time = time.time()
        health.consecutive_failures = 0
        
        # Restore status if recovering
        if health.status in [ComponentStatus.DEGRADED, ComponentStatus.RECOVERING]:
            health.status = ComponentStatus.HEALTHY
            self.logger.info(f"Component {component_name} recovered to healthy status")
    
    def _attempt_recovery(self, component_name: str) -> None:
        """Attempt to recover a failed component."""
        health = self.component_health[component_name]
        health.recovery_attempts += 1
        health.status = ComponentStatus.RECOVERING
        
        self.logger.info(f"Attempting recovery for {component_name} "
                        f"(attempt {health.recovery_attempts}/{health.max_recovery_attempts})")
        
        try:
            recovery_func = self.recovery_strategies[component_name]
            success = recovery_func()
            
            if success:
                health.status = ComponentStatus.HEALTHY
                health.consecutive_failures = 0
                health.last_error.recovery_attempted = True
                health.last_error.recovery_successful = True
                self.logger.info(f"Recovery successful for {component_name}")
            else:
                health.status = ComponentStatus.FAILED
                health.last_error.recovery_attempted = True
                health.last_error.recovery_successful = False
                self.logger.error(f"Recovery failed for {component_name}")
                
        except Exception as e:
            health.status = ComponentStatus.FAILED
            health.last_error.recovery_attempted = True
            health.last_error.recovery_successful = False
            self.logger.error(f"Recovery attempt failed for {component_name}: {e}")
    
    def _determine_severity(self, error: Exception) -> ErrorSeverity:
        """Determine error severity based on exception type."""
        if isinstance(error, (MemoryError, SystemError)):
            return ErrorSeverity.CRITICAL
        elif isinstance(error, (ValueError, TypeError, AttributeError)):
            return ErrorSeverity.HIGH
        elif isinstance(error, (RuntimeWarning, UserWarning)):
            return ErrorSeverity.LOW
        else:
            return ErrorSeverity.MEDIUM
    
    def _update_system_status(self) -> None:
        """Update overall system status based on component health."""
        critical_failed = any(
            health.status == ComponentStatus.FAILED and health.is_critical
            for health in self.component_health.values()
        )
        
        any_degraded = any(
            health.status in [ComponentStatus.DEGRADED, ComponentStatus.RECOVERING]
            for health in self.component_health.values()
        )
        
        self.system_degraded = critical_failed or any_degraded
    
    def _handle_dependent_components(self, failed_component: str) -> None:
        """Handle components that depend on a failed component."""
        if failed_component in self.component_dependencies:
            dependent_components = self.component_dependencies[failed_component]
            
            for dependent in dependent_components:
                if dependent in self.component_health:
                    health = self.component_health[dependent]
                    if health.status == ComponentStatus.HEALTHY:
                        health.status = ComponentStatus.DEGRADED
                        self.logger.warning(
                            f"Component {dependent} degraded due to {failed_component} failure"
                        )


# Global error handler instance
_global_error_handler: Optional[ErrorHandler] = None


def get_error_handler() -> ErrorHandler:
    """Get the global error handler instance."""
    global _global_error_handler
    if _global_error_handler is None:
        _global_error_handler = ErrorHandler()
    return _global_error_handler


def initialize_error_handler(log_file: Optional[str] = None) -> ErrorHandler:
    """Initialize the global error handler."""
    global _global_error_handler
    _global_error_handler = ErrorHandler(log_file)
    return _global_error_handler