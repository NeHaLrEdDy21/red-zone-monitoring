"""
System integration module for the Red Zone Monitoring System.

This module provides the main system integration class that coordinates
all components and manages the frame processing pipeline.
"""

import time
import logging
from typing import Optional, Dict, Any, List
import numpy as np

from .data_models import (
    SystemState, FrameProcessingResult, SystemConfiguration,
    Detection, SLAMResult, TrackedPerson, Intrusion, CameraPose, TrackingStatus
)
from .interfaces import (
    DetectorInterface, SLAMInterface, TrackerInterface,
    ZoneManagerInterface, ZoneMonitorInterface, CoordinateTransformerInterface
)
from ..utils.performance import PerformanceMonitor
from ..utils.logging_manager import LoggingManager
from ..utils.error_handling import ErrorHandler, ComponentError


class SystemIntegration:
    """
    Main system integration class that coordinates all components
    and manages the frame processing pipeline.
    """
    
    def __init__(
        self,
        detector: DetectorInterface,
        slam_system: SLAMInterface,
        tracker: TrackerInterface,
        coordinate_transformer: CoordinateTransformerInterface,
        zone_manager: ZoneManagerInterface,
        zone_monitor: ZoneMonitorInterface,
        config: SystemConfiguration
    ):
        """
        Initialize system integration.
        
        Args:
            detector: YOLO person detector
            slam_system: SLAM system for camera pose estimation
            tracker: Person tracker
            coordinate_transformer: Coordinate transformation system
            zone_manager: Red zone management
            zone_monitor: Zone intrusion monitoring
            config: System configuration
        """
        self.detector = detector
        self.slam_system = slam_system
        self.tracker = tracker
        self.coordinate_transformer = coordinate_transformer
        self.zone_manager = zone_manager
        self.zone_monitor = zone_monitor
        self.config = config
        
        # Performance monitoring
        self.performance_monitor = PerformanceMonitor(window_size=100)
        
        # Logging and error handling
        self.logger = logging.getLogger(__name__)
        self.logging_manager = LoggingManager(config)
        self.error_handler = ErrorHandler()
        
        # System state
        self.system_state = SystemState(
            current_frame=np.zeros((480, 640, 3), dtype=np.uint8),
            camera_pose=None,
            tracked_people=[],
            active_zones=[],
            current_intrusions=[],
            slam_status=TrackingStatus.INITIALIZING,
            debug_mode=False,
            display_zones=[]
        )
        
        # Component independence tracking
        self._component_failures: Dict[str, int] = {
            'detector': 0,
            'slam': 0,
            'tracker': 0,
            'zone_manager': 0,
            'zone_monitor': 0
        }
        
        # Performance targets from config
        self.target_fps = config.performance_target_fps
        self.frame_time_budget_ms = 1000.0 / self.target_fps
        
        self.logger.info("System integration initialized")
        
    def process_frame(self, frame: np.ndarray) -> FrameProcessingResult:
        """
        Process a single frame through the complete pipeline.
        
        Args:
            frame: Input video frame
            
        Returns:
            FrameProcessingResult with all processing outputs
        """
        start_time = time.time()
        
        # Update system state with current frame
        self.system_state.current_frame = frame.copy()
        
        # Initialize result
        result = FrameProcessingResult(
            detections=[],
            slam_result=None,
            tracked_people=[],
            intrusions=[],
            processing_time_ms=0.0
        )
        
        try:
            # 1. Person Detection (Independent component)
            detections = self._run_detection(frame)
            result.detections = detections
            
            # 2. SLAM Processing (Independent component)
            slam_result = self._run_slam(frame)
            result.slam_result = slam_result
            
            # Update system state with SLAM results
            if slam_result and slam_result.pose:
                self.system_state.camera_pose = slam_result.pose
                self.system_state.slam_status = slam_result.tracking_status
            
            # 3. Person Tracking (Depends on detection, uses coordinate transformer)
            tracked_people = self._run_tracking(detections)
            result.tracked_people = tracked_people
            self.system_state.tracked_people = tracked_people
            
            # 4. Zone Management (Independent for existing zones)
            self._update_zone_management()
            
            # 5. Zone Monitoring (Depends on tracking and zones)
            intrusions = self._run_zone_monitoring(tracked_people)
            result.intrusions = intrusions
            self.system_state.current_intrusions = intrusions
            
            # Calculate total processing time
            processing_time = (time.time() - start_time) * 1000
            result.processing_time_ms = processing_time
            
            # Update performance metrics
            self.performance_monitor.start_timing("total_pipeline")
            self.performance_monitor.end_timing("total_pipeline")
            
            # Check performance requirements
            self._check_performance_requirements(processing_time)
            
            return result
            
        except Exception as e:
            self.error_handler.report_error("system_integration", e)
            self.logger.error(f"Frame processing failed: {e}")
            
            # Return partial result
            result.processing_time_ms = (time.time() - start_time) * 1000
            return result
    
    def _run_detection(self, frame: np.ndarray) -> List[Detection]:
        """Run person detection with error handling and performance monitoring."""
        try:
            self.performance_monitor.start_timing("detector")
            detections = self.detector.detect_people(frame)
            self.performance_monitor.end_timing("detector")
            
            # Reset failure count on success
            self._component_failures['detector'] = 0
            
            return detections
            
        except Exception as e:
            self._component_failures['detector'] += 1
            self.error_handler.report_error("detector", e)
            self.logger.warning(f"Detection failed: {e}")
            return []
    
    def _run_slam(self, frame: np.ndarray) -> Optional[SLAMResult]:
        """Run SLAM processing with error handling and performance monitoring."""
        try:
            self.performance_monitor.start_timing("slam")
            slam_result = self.slam_system.process_frame(frame)
            self.performance_monitor.end_timing("slam")
            
            # Reset failure count on success
            self._component_failures['slam'] = 0
            
            return slam_result
            
        except Exception as e:
            self._component_failures['slam'] += 1
            self.error_handler.report_error("slam", e)
            self.logger.warning(f"SLAM processing failed: {e}")
            return None
    
    def _run_tracking(self, detections: List[Detection]) -> List[TrackedPerson]:
        """Run person tracking with error handling and performance monitoring."""
        try:
            self.performance_monitor.start_timing("tracker")
            tracked_people = self.tracker.update_tracks(detections)
            
            # Update world positions for tracked people using current camera pose
            if tracked_people and self.system_state.camera_pose:
                self.tracker.update_world_positions(self.system_state.camera_pose)
                # Get updated tracked people with world positions
                tracked_people = self.tracker.get_active_tracks()
            
            self.performance_monitor.end_timing("tracker")
            
            # Reset failure count on success
            self._component_failures['tracker'] = 0
            
            return tracked_people
            
        except Exception as e:
            self._component_failures['tracker'] += 1
            self.error_handler.report_error("tracker", e)
            self.logger.warning(f"Tracking failed: {e}")
            return []
    
    def _update_zone_management(self) -> None:
        """Update zone management state."""
        try:
            # Get current zones for system state
            zones = self.zone_manager.get_all_zones()
            self.system_state.active_zones = zones
            
            # Update display zones with current camera pose
            # If SLAM is not working, still try to display zones with fallback
            camera_pose = self.system_state.camera_pose
            if camera_pose is None:
                self.logger.debug("No camera pose available for zone projection, using fallback")
            
            display_zones = self.zone_manager.get_zones_for_display(camera_pose)
            self.system_state.display_zones = display_zones
            
            self.logger.debug(f"Updated zone management: {len(zones)} active zones, {len(display_zones)} display zones")
            
        except Exception as e:
            self._component_failures['zone_manager'] += 1
            self.error_handler.report_error("zone_manager", e)
            self.logger.warning(f"Zone management update failed: {e}")
    
    def _run_zone_monitoring(self, tracked_people: List[TrackedPerson]) -> List[Intrusion]:
        """Run zone monitoring with error handling and performance monitoring."""
        try:
            self.performance_monitor.start_timing("zone_monitor")
            zones = self.system_state.active_zones
            intrusions = self.zone_monitor.check_intrusions(tracked_people, zones)
            self.performance_monitor.end_timing("zone_monitor")
            
            # Reset failure count on success
            self._component_failures['zone_monitor'] = 0
            
            return intrusions
            
        except Exception as e:
            self._component_failures['zone_monitor'] += 1
            self.error_handler.report_error("zone_monitor", e)
            self.logger.warning(f"Zone monitoring failed: {e}")
            return []
    
    def _check_performance_requirements(self, processing_time_ms: float) -> None:
        """Check if performance requirements are met."""
        if processing_time_ms > self.frame_time_budget_ms:
            self.logger.warning(
                f"Frame processing time {processing_time_ms:.2f}ms exceeds "
                f"budget {self.frame_time_budget_ms:.2f}ms for {self.target_fps} FPS"
            )
        
        # Check component-specific timing requirements
        detector_metrics = self.performance_monitor.get_metrics("detector")
        if detector_metrics and detector_metrics.avg_processing_time_ms > 30.0:
            self.logger.warning(
                f"YOLO detector average time {detector_metrics.avg_processing_time_ms:.2f}ms "
                "exceeds 30ms requirement"
            )
        
        slam_metrics = self.performance_monitor.get_metrics("slam")
        if slam_metrics and slam_metrics.avg_processing_time_ms > 50.0:
            self.logger.warning(
                f"SLAM average time {slam_metrics.avg_processing_time_ms:.2f}ms "
                "exceeds 50ms requirement"
            )
        
        zone_metrics = self.performance_monitor.get_metrics("zone_monitor")
        if zone_metrics and zone_metrics.avg_processing_time_ms > 10.0:
            self.logger.warning(
                f"Zone monitoring average time {zone_metrics.avg_processing_time_ms:.2f}ms "
                "exceeds 10ms requirement"
            )
    
    def get_system_state(self) -> SystemState:
        """Get current system state."""
        return self.system_state
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get comprehensive performance metrics."""
        metrics = self.performance_monitor.get_all_metrics()
        
        # Calculate overall system FPS
        total_metrics = metrics.get("total_pipeline")
        system_fps = total_metrics.fps if total_metrics else 0.0
        
        return {
            "system_fps": system_fps,
            "target_fps": self.target_fps,
            "component_metrics": {name: {
                "avg_time_ms": m.avg_processing_time_ms,
                "max_time_ms": m.max_processing_time_ms,
                "fps": m.fps,
                "total_frames": m.total_frames
            } for name, m in metrics.items()},
            "component_failures": self._component_failures.copy(),
            "performance_warnings": self._get_performance_warnings()
        }
    
    def _get_performance_warnings(self) -> List[str]:
        """Get current performance warnings."""
        warnings = []
        
        metrics = self.performance_monitor.get_all_metrics()
        
        # Check system FPS
        total_metrics = metrics.get("total_pipeline")
        if total_metrics and total_metrics.fps < self.target_fps * 0.9:
            warnings.append(f"System FPS {total_metrics.fps:.1f} below target {self.target_fps}")
        
        # Check component timing requirements
        component_limits = {
            "detector": 30.0,
            "slam": 50.0,
            "zone_monitor": 10.0
        }
        
        for component, limit in component_limits.items():
            component_metrics = metrics.get(component)
            if component_metrics and component_metrics.avg_processing_time_ms > limit:
                warnings.append(
                    f"{component} time {component_metrics.avg_processing_time_ms:.1f}ms "
                    f"exceeds {limit}ms limit"
                )
        
        return warnings
    
    def verify_component_independence(self) -> Dict[str, bool]:
        """
        Verify that components can operate independently.
        
        Returns:
            Dictionary mapping component names to independence status
        """
        independence_status = {}
        
        # Test detector independence (should work without SLAM)
        try:
            test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            detections = self.detector.detect_people(test_frame)
            independence_status['detector'] = True
        except Exception:
            independence_status['detector'] = False
        
        # Test SLAM independence (should work without detector)
        try:
            test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            slam_result = self.slam_system.process_frame(test_frame)
            independence_status['slam'] = True
        except Exception:
            independence_status['slam'] = False
        
        # Test coordinate transformer independence
        try:
            # Should work with any valid camera pose
            test_coords = self.coordinate_transformer.display_to_processing_coords(100, 100)
            independence_status['coordinate_transformer'] = True
        except Exception:
            independence_status['coordinate_transformer'] = False
        
        # Test zone manager independence
        try:
            zones = self.zone_manager.get_all_zones()
            independence_status['zone_manager'] = True
        except Exception:
            independence_status['zone_manager'] = False
        
        return independence_status
    
    def set_debug_mode(self, enabled: bool) -> None:
        """Enable or disable debug mode."""
        self.system_state.debug_mode = enabled
        self.logger.info(f"Debug mode {'enabled' if enabled else 'disabled'}")
    
    def reset_performance_metrics(self) -> None:
        """Reset all performance metrics."""
        self.performance_monitor.reset_metrics()
        self._component_failures = {k: 0 for k in self._component_failures}
        self.logger.info("Performance metrics reset")