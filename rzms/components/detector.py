"""
YOLO-based person detection component.

This module implements the DetectorInterface using YOLOv8 for real-time
person detection with configurable confidence thresholds.
"""

import time
import logging
from typing import List, Optional, Dict, Any
import numpy as np
import cv2

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from ..core.interfaces import DetectorInterface
from ..core.data_models import Detection
from ..utils.performance import PerformanceMonitor
from ..utils.error_handling import get_error_handler, ComponentStatus


class YOLODetector(DetectorInterface):
    """
    YOLO-based person detection implementation.
    
    This class provides real-time person detection using YOLOv8 with
    configurable confidence thresholds and performance monitoring.
    
    Requirements: 1.1, 1.2, 1.4, 1.5
    """
    
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize YOLO detector.
        
        Args:
            model_path: Path to YOLO model file (will download if not found)
            confidence_threshold: Minimum confidence score for detections
            
        Raises:
            ImportError: If ultralytics package is not installed
            RuntimeError: If model cannot be loaded
        """
        if YOLO is None:
            raise ImportError(
                "ultralytics package is required for YOLO detection. "
                "Install with: pip install ultralytics"
            )
        
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.performance_monitor = PerformanceMonitor()
        
        # Initialize error handling
        self.error_handler = get_error_handler()
        self.error_handler.register_component("YOLO", is_critical=True, max_recovery_attempts=3)
        self.error_handler.register_recovery_strategy("YOLO", self._recover_yolo)
        
        # Setup logging
        self.logger = logging.getLogger("YOLODetector")
        
        # Person class ID in COCO dataset (used by YOLO)
        self.person_class_id = 0
        
        # Initialize model with error handling
        try:
            with self.error_handler.handle_component_operation("YOLO", "model_initialization"):
                self.model = YOLO(model_path)
                self.logger.info(f"YOLO model loaded: {model_path}")
        except Exception as e:
            self.logger.error(f"Failed to load YOLO model from {model_path}: {e}")
            raise RuntimeError(f"Failed to load YOLO model from {model_path}: {e}")
        
        # Performance tracking
        self._total_detections = 0
        self._total_frames = 0
        self._last_fps_update = time.time()
        self._current_fps = 0.0
    
    def detect_people(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect people in the given frame.
        
        Args:
            frame: Input video frame as numpy array (BGR format)
            
        Returns:
            List of Detection objects with bounding boxes and confidence scores
            
        Requirements: 1.1, 1.2, 1.4
        """
        if frame is None or frame.size == 0:
            return []
        
        # Check if component is operational
        if not self.error_handler.is_component_operational("YOLO"):
            self.logger.warning("YOLO component not operational, returning empty detections")
            return []
        
        self.performance_monitor.start_timing("yolo_detection")
        
        try:
            with self.error_handler.handle_component_operation("YOLO", "person_detection"):
                # Run YOLO inference
                results = self.model(frame, verbose=False)
                
                detections = []
                
                # Process results
                for result in results:
                    if result.boxes is not None:
                        boxes = result.boxes
                        
                        # Filter for person class and confidence threshold
                        person_mask = (boxes.cls == self.person_class_id) & (boxes.conf >= self.confidence_threshold)
                        
                        if person_mask.any():
                            # Extract person detections
                            person_boxes = boxes.xyxy[person_mask].cpu().numpy()
                            person_confidences = boxes.conf[person_mask].cpu().numpy()
                            
                            for box, confidence in zip(person_boxes, person_confidences):
                                x1, y1, x2, y2 = box
                                
                                # Convert to (x, y, width, height) format
                                bbox = (
                                    int(x1),
                                    int(y1), 
                                    int(x2 - x1),
                                    int(y2 - y1)
                                )
                                
                                # Create detection object (center_point and bottom_center calculated automatically)
                                detection = Detection(
                                    bbox=bbox,
                                    confidence=float(confidence)
                                )
                                
                                detections.append(detection)
                
                # Update performance metrics
                self._total_detections += len(detections)
                self._total_frames += 1
                
                processing_time = self.performance_monitor.end_timing("yolo_detection")
                
                # Update FPS calculation
                self._update_fps()
                
                # Reset failure tracking on success
                self._consecutive_failures = 0
                self._last_successful_detection = time.time()
                
                return detections
                
        except Exception as e:
            self.performance_monitor.end_timing("yolo_detection")
            self._consecutive_failures += 1
            
            # Report error to error handler
            operational = self.error_handler.report_error("YOLO", e, "person_detection")
            
            if not operational:
                self.logger.error(f"YOLO component failed, switching to degraded mode")
            
            return []
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """
        Configure detection confidence threshold.
        
        Args:
            threshold: Minimum confidence score (0.0 to 1.0)
            
        Requirements: 1.1
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0")
        
        self.confidence_threshold = threshold
        print(f"YOLO confidence threshold set to: {threshold}")
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """
        Get performance statistics for monitoring.
        
        Returns:
            Dictionary with timing and throughput metrics
            
        Requirements: 1.5, 13.2
        """
        metrics = self.performance_monitor.get_metrics("yolo_detection")
        
        stats = {
            "component_name": "YOLODetector",
            "total_frames": self._total_frames,
            "total_detections": self._total_detections,
            "current_fps": self._current_fps,
            "confidence_threshold": self.confidence_threshold,
            "model_path": self.model_path
        }
        
        if metrics:
            stats.update({
                "avg_processing_time_ms": metrics.avg_processing_time_ms,
                "max_processing_time_ms": metrics.max_processing_time_ms,
                "min_processing_time_ms": metrics.min_processing_time_ms,
                "performance_fps": metrics.fps
            })
        
        return stats
    
    def _update_fps(self) -> None:
        """Update FPS calculation based on recent performance."""
        current_time = time.time()
        time_diff = current_time - self._last_fps_update
        
        # Update FPS every second
        if time_diff >= 1.0:
            metrics = self.performance_monitor.get_metrics("yolo_detection")
            if metrics and metrics.avg_processing_time_ms > 0:
                self._current_fps = 1000.0 / metrics.avg_processing_time_ms
            self._last_fps_update = current_time
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded YOLO model.
        
        Returns:
            Dictionary with model information
        """
        try:
            return {
                "model_path": self.model_path,
                "model_type": str(type(self.model)),
                "person_class_id": self.person_class_id,
                "confidence_threshold": self.confidence_threshold,
                "device": str(self.model.device) if hasattr(self.model, 'device') else "unknown"
            }
        except Exception as e:
            return {
                "model_path": self.model_path,
                "error": str(e)
            }
    
    def warmup(self, frame_shape: tuple = (640, 480, 3)) -> None:
        """
        Warm up the model with a dummy frame for better initial performance.
        
        Args:
            frame_shape: Shape of dummy frame (height, width, channels)
        """
        try:
            dummy_frame = np.zeros(frame_shape, dtype=np.uint8)
            self.logger.info("Warming up YOLO model...")
            self.detect_people(dummy_frame)
            self.logger.info("YOLO model warmup complete")
        except Exception as e:
            self.logger.error(f"YOLO warmup failed: {e}")
    
    def _recover_yolo(self) -> bool:
        """
        Attempt to recover YOLO detector from failure.
        
        Returns:
            True if recovery successful, False otherwise
        """
        try:
            self.logger.info("Attempting YOLO recovery...")
            
            # Try to reinitialize the model
            self.model = YOLO(self.model_path)
            
            # Test with a small dummy frame
            dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
            test_results = self.model(dummy_frame, verbose=False)
            
            # If we get here without exception, recovery succeeded
            self.logger.info("YOLO recovery successful")
            return True
            
        except Exception as e:
            self.logger.error(f"YOLO recovery failed: {e}")
            return False


class MockYOLODetector(DetectorInterface):
    """
    Mock YOLO detector for testing when ultralytics is not available.
    
    This class provides the same interface as YOLODetector but returns
    mock detections for testing purposes.
    """
    
    def __init__(self, confidence_threshold: float = 0.5):
        """Initialize mock detector."""
        self.confidence_threshold = confidence_threshold
        self.performance_monitor = PerformanceMonitor()
        self._total_frames = 0
    
    def detect_people(self, frame: np.ndarray) -> List[Detection]:
        """Return mock detections for testing."""
        if frame is None or frame.size == 0:
            return []
        
        self.performance_monitor.start_timing("mock_detection")
        
        # Simulate processing time
        time.sleep(0.01)  # 10ms simulated processing
        
        # Create mock detection in center of frame
        h, w = frame.shape[:2]
        mock_detection = Detection(
            bbox=(w//4, h//4, w//2, h//2),
            confidence=0.8
        )
        
        self._total_frames += 1
        self.performance_monitor.end_timing("mock_detection")
        
        # Apply confidence threshold filtering
        if mock_detection.confidence >= self.confidence_threshold:
            return [mock_detection]
        else:
            return []
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """Set confidence threshold."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0")
        self.confidence_threshold = threshold
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get mock performance stats."""
        metrics = self.performance_monitor.get_metrics("mock_detection")
        
        stats = {
            "component_name": "MockYOLODetector",
            "total_frames": self._total_frames,
            "confidence_threshold": self.confidence_threshold,
            "is_mock": True
        }
        
        if metrics:
            stats.update({
                "avg_processing_time_ms": metrics.avg_processing_time_ms,
                "max_processing_time_ms": metrics.max_processing_time_ms,
                "min_processing_time_ms": metrics.min_processing_time_ms,
                "performance_fps": metrics.fps
            })
        
        return stats