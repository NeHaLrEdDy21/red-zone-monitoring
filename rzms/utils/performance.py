"""
Performance monitoring utilities.
"""

import time
from typing import Dict, List, Optional
from collections import deque
from dataclasses import dataclass, field


@dataclass
class PerformanceMetrics:
    """Performance metrics for a component."""
    component_name: str
    avg_processing_time_ms: float = 0.0
    max_processing_time_ms: float = 0.0
    min_processing_time_ms: float = float('inf')
    fps: float = 0.0
    total_frames: int = 0
    
    
class PerformanceMonitor:
    """
    Monitor and track performance metrics for system components.
    """
    
    def __init__(self, window_size: int = 100):
        """
        Initialize performance monitor.
        
        Args:
            window_size: Number of recent measurements to keep for averaging
        """
        self.window_size = window_size
        self.metrics: Dict[str, PerformanceMetrics] = {}
        self.timing_windows: Dict[str, deque] = {}
        self.start_times: Dict[str, float] = {}
        
    def start_timing(self, component_name: str) -> None:
        """
        Start timing for a component.
        
        Args:
            component_name: Name of component being timed
        """
        self.start_times[component_name] = time.time()
        
    def end_timing(self, component_name: str) -> float:
        """
        End timing for a component and update metrics.
        
        Args:
            component_name: Name of component being timed
            
        Returns:
            Processing time in milliseconds
        """
        if component_name not in self.start_times:
            return 0.0
            
        processing_time = (time.time() - self.start_times[component_name]) * 1000
        self._update_metrics(component_name, processing_time)
        
        return processing_time
        
    def _update_metrics(self, component_name: str, processing_time_ms: float) -> None:
        """Update metrics for a component."""
        # Initialize if first time
        if component_name not in self.metrics:
            self.metrics[component_name] = PerformanceMetrics(component_name)
            self.timing_windows[component_name] = deque(maxlen=self.window_size)
            
        metrics = self.metrics[component_name]
        timing_window = self.timing_windows[component_name]
        
        # Update timing window
        timing_window.append(processing_time_ms)
        
        # Update metrics
        metrics.total_frames += 1
        metrics.avg_processing_time_ms = sum(timing_window) / len(timing_window)
        metrics.max_processing_time_ms = max(metrics.max_processing_time_ms, processing_time_ms)
        metrics.min_processing_time_ms = min(metrics.min_processing_time_ms, processing_time_ms)
        
        # Calculate FPS from average processing time
        if metrics.avg_processing_time_ms > 0:
            metrics.fps = 1000.0 / metrics.avg_processing_time_ms
            
    def get_metrics(self, component_name: str) -> Optional[PerformanceMetrics]:
        """
        Get performance metrics for a component.
        
        Args:
            component_name: Name of component
            
        Returns:
            PerformanceMetrics object or None if component not found
        """
        return self.metrics.get(component_name)
        
    def get_all_metrics(self) -> Dict[str, PerformanceMetrics]:
        """Get all performance metrics."""
        return self.metrics.copy()
        
    def reset_metrics(self, component_name: Optional[str] = None) -> None:
        """
        Reset metrics for a component or all components.
        
        Args:
            component_name: Component to reset, or None for all components
        """
        if component_name:
            if component_name in self.metrics:
                self.metrics[component_name] = PerformanceMetrics(component_name)
                self.timing_windows[component_name].clear()
        else:
            self.metrics.clear()
            self.timing_windows.clear()
            self.start_times.clear()
            
    def print_summary(self) -> None:
        """Print performance summary for all components."""
        print("\n=== Performance Summary ===")
        for name, metrics in self.metrics.items():
            print(f"{name}:")
            print(f"  Avg: {metrics.avg_processing_time_ms:.2f}ms")
            print(f"  Max: {metrics.max_processing_time_ms:.2f}ms") 
            print(f"  Min: {metrics.min_processing_time_ms:.2f}ms")
            print(f"  FPS: {metrics.fps:.1f}")
            print(f"  Frames: {metrics.total_frames}")
            print()