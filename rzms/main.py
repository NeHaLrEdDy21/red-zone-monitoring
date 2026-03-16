"""
Main application entry point for the Red Zone Monitoring System.

This module contains the main application logic and CLI interface with
camera integration, real-time display, and interactive zone drawing.
"""

import argparse
import sys
import time
import cv2
import numpy as np
import threading
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from urllib.parse import urlparse

from .utils.logging import setup_logger
from .utils.config import load_config, create_default_config, save_config
from .core.system_integration import SystemIntegration
from .core.data_models import SystemConfiguration, SystemState
from .components.detector import YOLODetector
from .components.slam import SLAMSystem
from .components.tracker import PersonTracker
from .components.zone_manager import ZoneManager
from .components.zone_monitor import ZoneMonitor
from .components.frame_renderer import FrameRenderer
from .components.ui_handler import UIHandler
from .core.coordinate_transformer import CoordinateTransformer


class CameraSource:
    """Handles different camera input sources."""
    
    def __init__(self, source: str):
        """
        Initialize camera source.
        
        Args:
            source: Camera source - can be:
                   - Integer for webcam (e.g., "0", "1")
                   - File path for video file
                   - IP address for DroidCam (e.g., "http://192.168.1.100:4747/video")
        """
        self.source = source
        self.cap = None
        self.is_video_file = False
        self.is_ip_camera = False
        self.logger = logging.getLogger(__name__)
        
    def initialize(self) -> bool:
        """Initialize the camera source."""
        try:
            # Check if source is a number (webcam)
            if self.source.isdigit():
                camera_id = int(self.source)
                self.cap = cv2.VideoCapture(camera_id)
                self.logger.info(f"Initialized webcam {camera_id}")
                
            # Check if source is an IP address (DroidCam)
            elif self.source.startswith(('http://', 'https://')):
                self.cap = cv2.VideoCapture(self.source)
                self.is_ip_camera = True
                self.logger.info(f"Initialized IP camera: {self.source}")
                
            # Otherwise treat as video file
            else:
                if not Path(self.source).exists():
                    self.logger.error(f"Video file not found: {self.source}")
                    return False
                self.cap = cv2.VideoCapture(self.source)
                self.is_video_file = True
                self.logger.info(f"Initialized video file: {self.source}")
            
            if not self.cap.isOpened():
                self.logger.error(f"Failed to open camera source: {self.source}")
                return False
                
            # Set camera properties for better performance
            if not self.is_video_file:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error initializing camera source: {e}")
            return False
    
    def read_frame(self) -> Tuple[bool, Optional[cv2.Mat]]:
        """Read a frame from the camera source."""
        if self.cap is None:
            return False, None
        return self.cap.read()
    
    def get_properties(self) -> Dict[str, Any]:
        """Get camera properties."""
        if self.cap is None:
            return {}
        
        return {
            'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.cap.get(cv2.CAP_PROP_FPS),
            'is_video_file': self.is_video_file,
            'is_ip_camera': self.is_ip_camera
        }
    
    def release(self):
        """Release the camera source."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class RedZoneMonitoringApp:
    """Main application class for Red Zone Monitoring System."""
    
    def __init__(self, config: SystemConfiguration, camera_source: str):
        """
        Initialize the application.
        
        Args:
            config: System configuration
            camera_source: Camera source identifier
        """
        self.config = config
        self.camera_source = CameraSource(camera_source)
        self.system = None
        self.renderer = None
        self.ui_handler = None
        self.logger = logging.getLogger(__name__)
        
        # Application state
        self.running = False
        self.debug_mode = False
        self.drawing_mode = False
        self.show_help = False
        self.paused = False
        
        # Performance tracking
        self.frame_count = 0
        self.fps_counter = 0
        self.last_fps_time = time.time()
        
        # Display windows
        self.main_window = "Red Zone Monitoring System"
        self.debug_window = "Debug View"
        self.trajectory_window = "Camera Trajectory"
        
    def initialize(self) -> bool:
        """Initialize all system components."""
        self.logger.info("Initializing Red Zone Monitoring System...")
        
        # Initialize camera
        if not self.camera_source.initialize():
            self.logger.error("Failed to initialize camera source")
            return False
        
        # Get camera properties and update coordinate transformer
        camera_props = self.camera_source.get_properties()
        self.logger.info(f"Camera properties: {camera_props}")
        
        # Initialize system integration
        self.system = create_system_integration(self.config)
        if self.system is None:
            self.logger.error("Failed to initialize system integration")
            return False
        
        # Initialize frame renderer
        self.renderer = FrameRenderer()
        
        # Initialize UI handler
        coordinate_transformer = self.system.coordinate_transformer
        zone_manager = self.system.zone_manager
        self.ui_handler = UIHandler(zone_manager, coordinate_transformer)
        
        # Set up display scaling for coordinate transformer
        display_size = (camera_props['width'], camera_props['height'])
        processing_size = (camera_props['width'], camera_props['height'])
        coordinate_transformer.set_display_scale(processing_size, display_size)
        
        # Set up OpenCV windows
        cv2.namedWindow(self.main_window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.main_window, self._mouse_callback)
        
        self.logger.info("System initialization completed successfully")
        return True
    
    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for zone drawing."""
        if event == cv2.EVENT_LBUTTONDOWN and self.drawing_mode:
            self.logger.debug(f"Mouse click at ({x}, {y}) in drawing mode")
            self.ui_handler.handle_mouse_click(float(x), float(y))
    
    def _handle_keyboard_input(self, key: int) -> bool:
        """
        Handle keyboard shortcuts.
        
        Args:
            key: Key code from cv2.waitKey()
            
        Returns:
            True to continue running, False to exit
        """
        key = key & 0xFF
        
        if key == ord('q') or key == 27:  # 'q' or ESC
            return False
        elif key == ord('d'):  # Toggle debug mode
            self.debug_mode = not self.debug_mode
            self.system.set_debug_mode(self.debug_mode)
            self.logger.info(f"Debug mode: {'ON' if self.debug_mode else 'OFF'}")
        elif key == ord('z'):  # Start zone drawing mode
            if not self.drawing_mode:
                self.drawing_mode = True
                self.ui_handler.set_drawing_mode(True)
                self.system.zone_manager.start_zone_drawing()
                self.logger.info("Zone drawing mode: ON - Click to add points, press 'c' to complete, 'x' to cancel")
            else:
                self.logger.info("Already in zone drawing mode - press 'c' to complete or 'x' to cancel")
        elif key == ord('c') and self.drawing_mode:  # Complete zone
            try:
                zone = self.system.zone_manager.complete_zone()
                if zone:
                    self.logger.info(f"Zone completed: {zone.zone_id} with {len(zone.world_points)} points")
                    self.drawing_mode = False
                    self.ui_handler.set_drawing_mode(False)
                else:
                    self.logger.warning("Failed to complete zone - need at least 3 points")
            except Exception as e:
                self.logger.error(f"Zone completion failed: {e}")
        elif key == ord('x') and self.drawing_mode:  # Cancel zone drawing
            if self.system.zone_manager.is_drawing:
                self.system.zone_manager.is_drawing = False
                self.system.zone_manager.current_zone_points = []
                self.system.zone_manager.current_zone_id = None
                self.logger.info("Zone drawing cancelled")
            self.drawing_mode = False
            self.ui_handler.set_drawing_mode(False)
        elif key == ord('r'):  # Reset SLAM
            self.system.slam_system.reinitialize()
            self.logger.info("SLAM system reinitialized")
        elif key == ord('p'):  # Pause/resume
            self.paused = not self.paused
            self.logger.info(f"System {'PAUSED' if self.paused else 'RESUMED'}")
        elif key == ord('h'):  # Toggle help
            self.show_help = not self.show_help
        elif key == ord('s'):  # Save configuration
            if save_config(self.config, "config.json"):
                self.logger.info("Configuration saved")
            else:
                self.logger.error("Failed to save configuration")
        
        return True
    
    def _draw_help_overlay(self, frame: cv2.Mat) -> cv2.Mat:
        """Draw help overlay on frame."""
        if not self.show_help:
            return frame
        
        help_text = [
            "KEYBOARD SHORTCUTS:",
            "q/ESC - Quit application",
            "d - Toggle debug mode",
            "z - Toggle zone drawing",
            "c - Complete current zone",
            "x - Cancel zone drawing",
            "r - Reset SLAM tracking",
            "p - Pause/Resume",
            "s - Save configuration",
            "h - Toggle this help",
            "",
            "ZONE DRAWING:",
            "1. Press 'z' to start drawing",
            "2. Click to add points",
            "3. Press 'c' to complete (min 3 points)",
            "4. Press 'x' to cancel"
        ]
        
        # Create semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (450, 400), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # Draw help text
        for i, text in enumerate(help_text):
            y = 35 + i * 22
            if text == "KEYBOARD SHORTCUTS:" or text == "ZONE DRAWING:":
                color = (0, 255, 255)  # Yellow for headers
            elif text == "":
                continue  # Skip empty lines
            else:
                color = (255, 255, 255)  # White for regular text
            cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return frame
    
    def _draw_status_overlay(self, frame: cv2.Mat, system_state: SystemState) -> cv2.Mat:
        """Draw status information overlay."""
        height, width = frame.shape[:2]
        
        # Status information
        slam_status_text = system_state.slam_status.value if system_state.slam_status else "unknown"
        status_lines = [
            f"FPS: {self.fps_counter:.1f}",
            f"People: {len(system_state.tracked_people)}",
            f"Zones: {len(system_state.active_zones)}",
            f"Intrusions: {len(system_state.current_intrusions)}",
            f"SLAM: {slam_status_text}",
            f"Debug: {'ON' if self.debug_mode else 'OFF'}",
            f"Drawing: {'ON' if self.drawing_mode else 'OFF'}"
        ]
        
        if self.paused:
            status_lines.insert(0, "PAUSED")
        
        # Draw status background
        status_height = len(status_lines) * 25 + 20
        cv2.rectangle(frame, (width - 200, 10), (width - 10, status_height), (0, 0, 0), -1)
        
        # Draw status text
        for i, line in enumerate(status_lines):
            y = 35 + i * 25
            color = (0, 0, 255) if line == "PAUSED" else (0, 255, 0)
            cv2.putText(frame, line, (width - 190, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return frame
    
    def _update_fps_counter(self):
        """Update FPS counter."""
        self.frame_count += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.fps_counter = self.frame_count / (current_time - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = current_time
    
    def run(self) -> int:
        """
        Run the main application loop.
        
        Returns:
            Exit code (0 for success, non-zero for error)
        """
        self.logger.info("Starting Red Zone Monitoring System...")
        self.running = True
        
        try:
            while self.running:
                # Read frame from camera
                ret, frame = self.camera_source.read_frame()
                if not ret:
                    if self.camera_source.is_video_file:
                        self.logger.info("End of video file reached")
                        break
                    else:
                        self.logger.warning("Failed to read frame from camera")
                        continue
                
                if not self.paused:
                    # Process frame through system
                    result = self.system.process_frame(frame)
                    
                    # Get current system state
                    system_state = self.system.get_system_state()
                    
                    # Render frame with overlays
                    rendered_frame = self.renderer.render_frame(frame, system_state)
                    
                    # Add status overlay
                    rendered_frame = self._draw_status_overlay(rendered_frame, system_state)
                    
                    # Add help overlay if enabled
                    rendered_frame = self._draw_help_overlay(rendered_frame)
                    
                    # Show preview zone if drawing
                    if self.drawing_mode:
                        preview_zone = self.ui_handler.get_preview_zone()
                        if preview_zone and len(preview_zone) > 0:
                            # Draw preview zone
                            points = [(int(x), int(y)) for x, y in preview_zone]
                            if len(points) > 1:
                                for i in range(len(points) - 1):
                                    cv2.line(rendered_frame, points[i], points[i + 1], (0, 255, 255), 2)
                            # Draw current points
                            for point in points:
                                cv2.circle(rendered_frame, point, 5, (0, 255, 255), -1)
                    
                    # Update FPS counter
                    self._update_fps_counter()
                else:
                    # Just show the current frame with overlays when paused
                    rendered_frame = frame.copy()
                    system_state = self.system.get_system_state()
                    rendered_frame = self._draw_status_overlay(rendered_frame, system_state)
                    rendered_frame = self._draw_help_overlay(rendered_frame)
                
                # Display frame
                cv2.imshow(self.main_window, rendered_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1)
                if key != -1:
                    if not self._handle_keyboard_input(key):
                        break
            
            self.logger.info("Application shutting down...")
            return 0
            
        except KeyboardInterrupt:
            self.logger.info("Application interrupted by user")
            return 0
        except Exception as e:
            self.logger.error(f"Application error: {e}")
            return 1
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        self.logger.info("Cleaning up resources...")
        
        # Release camera
        self.camera_source.release()
        
        # Close OpenCV windows
        cv2.destroyAllWindows()
        
        # Log final performance metrics
        if self.system:
            metrics = self.system.get_performance_metrics()
            self.logger.info(f"Final performance metrics: {metrics}")


def create_system_integration(config: SystemConfiguration) -> Optional[SystemIntegration]:
    """
    Create and initialize the complete system integration.
    
    Args:
        config: System configuration
        
    Returns:
        SystemIntegration instance or None if initialization fails
    """
    try:
        # Initialize coordinate transformer
        coordinate_transformer = CoordinateTransformer(config.camera_intrinsics)
        
        # Initialize components
        detector = YOLODetector(
            confidence_threshold=config.yolo_confidence_threshold
        )
        
        slam_system = SLAMSystem(
            min_matches=config.slam_min_matches,
            recovery_attempts=config.slam_recovery_attempts
        )
        
        tracker = PersonTracker(coordinate_transformer=coordinate_transformer)
        
        zone_manager = ZoneManager(coordinate_transformer=coordinate_transformer)
        
        zone_monitor = ZoneMonitor(
            confirmation_frames=config.zone_confirmation_frames
        )
        
        # Create system integration
        system = SystemIntegration(
            detector=detector,
            slam_system=slam_system,
            tracker=tracker,
            coordinate_transformer=coordinate_transformer,
            zone_manager=zone_manager,
            zone_monitor=zone_monitor,
            config=config
        )
        
        return system
        
    except Exception as e:
        print(f"Failed to initialize system: {e}")
        return None


def run_system_demo(system: SystemIntegration, config: SystemConfiguration) -> None:
    """
    Run a demonstration of the system integration.
    
    Args:
        system: Initialized system integration
        config: System configuration
    """
    logger = setup_logger("rzms_demo")
    
    # Initialize frame renderer for visualization
    renderer = FrameRenderer()
    
    # Create a test frame
    test_frame = cv2.imread("test_frame.jpg") if Path("test_frame.jpg").exists() else None
    
    if test_frame is None:
        # Create synthetic test frame
        test_frame = cv2.rectangle(
            np.zeros((480, 640, 3), dtype=np.uint8),
            (100, 100), (200, 200), (0, 255, 0), 2
        )
        cv2.putText(test_frame, "Test Frame", (250, 250), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    logger.info("Starting system integration demo...")
    
    # Process frames for demonstration
    for frame_count in range(10):
        logger.info(f"Processing frame {frame_count + 1}/10")
        
        # Process frame through complete pipeline
        result = system.process_frame(test_frame)
        
        # Log results
        logger.info(f"  Detections: {len(result.detections)}")
        logger.info(f"  Tracked people: {len(result.tracked_people)}")
        logger.info(f"  Intrusions: {len(result.intrusions)}")
        logger.info(f"  Processing time: {result.processing_time_ms:.2f}ms")
        
        # Get performance metrics
        if frame_count == 9:  # Last frame
            metrics = system.get_performance_metrics()
            logger.info(f"System FPS: {metrics['system_fps']:.1f}")
            logger.info(f"Performance warnings: {len(metrics['performance_warnings'])}")
            
            # Test component independence
            independence = system.verify_component_independence()
            logger.info(f"Component independence: {independence}")
        
        # Small delay to simulate real-time processing
        time.sleep(0.1)
    
    logger.info("System integration demo completed")


def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(
        description="Red Zone Monitoring System - Industrial Safety Monitoring",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Camera Source Examples:
  --camera 0                    # Use webcam 0
  --camera 1                    # Use webcam 1
  --camera video.mp4            # Use video file
  --camera http://192.168.1.100:4747/video  # Use DroidCam IP camera

Keyboard Shortcuts (during runtime):
  q/ESC    - Quit application
  d        - Toggle debug mode
  z        - Toggle zone drawing mode
  c        - Complete current zone (when drawing)
  r        - Reset SLAM tracking
  p        - Pause/Resume processing
  s        - Save current configuration
  h        - Toggle help overlay

Zone Drawing:
  1. Press 'z' to enter zone drawing mode
  2. Click points on the video to define zone boundary
  3. Press 'c' to complete the zone
  4. Press 'z' again to exit drawing mode
        """
    )
    
    # Camera and input options
    parser.add_argument(
        "--camera", 
        type=str, 
        default="0",
        help="Camera source: webcam ID (0,1...), video file path, or IP camera URL"
    )
    
    # Configuration options
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.json",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--create-config",
        action="store_true",
        help="Create default configuration file and exit"
    )
    
    # System options
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Start with debug mode enabled"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without GUI display (headless mode)"
    )
    
    # Performance options
    parser.add_argument(
        "--yolo-confidence",
        type=float,
        help="YOLO detection confidence threshold (0.0-1.0)"
    )
    parser.add_argument(
        "--slam-min-matches",
        type=int,
        help="Minimum SLAM feature matches required"
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        help="Target processing FPS"
    )
    
    # Calibration options
    parser.add_argument(
        "--camera-fx",
        type=float,
        help="Camera focal length X (pixels)"
    )
    parser.add_argument(
        "--camera-fy",
        type=float,
        help="Camera focal length Y (pixels)"
    )
    parser.add_argument(
        "--camera-cx",
        type=float,
        help="Camera principal point X (pixels)"
    )
    parser.add_argument(
        "--camera-cy",
        type=float,
        help="Camera principal point Y (pixels)"
    )
    
    # Legacy options
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run system integration demonstration (legacy mode)"
    )
    
    args = parser.parse_args()
    
    # Set up logging
    logger = setup_logger("rzms", level=args.log_level)
    
    # Create default config if requested
    if args.create_config:
        config = create_default_config()
        
        # Apply command line overrides
        if args.yolo_confidence is not None:
            config.yolo_confidence_threshold = args.yolo_confidence
        if args.slam_min_matches is not None:
            config.slam_min_matches = args.slam_min_matches
        if args.target_fps is not None:
            config.performance_target_fps = args.target_fps
        
        # Apply camera calibration overrides
        if any([args.camera_fx, args.camera_fy, args.camera_cx, args.camera_cy]):
            if args.camera_fx:
                config.camera_intrinsics.fx = args.camera_fx
            if args.camera_fy:
                config.camera_intrinsics.fy = args.camera_fy
            if args.camera_cx:
                config.camera_intrinsics.cx = args.camera_cx
            if args.camera_cy:
                config.camera_intrinsics.cy = args.camera_cy
        
        if save_config(config, args.config):
            logger.info(f"Default configuration saved to {args.config}")
            return 0
        else:
            logger.error(f"Failed to save configuration to {args.config}")
            return 1
    
    # Load configuration
    config = load_config(args.config)
    if config is None:
        logger.warning(f"Could not load config from {args.config}, using defaults")
        config = create_default_config()
    
    # Apply command line overrides to loaded config
    if args.yolo_confidence is not None:
        config.yolo_confidence_threshold = args.yolo_confidence
        logger.info(f"Override YOLO confidence: {args.yolo_confidence}")
    if args.slam_min_matches is not None:
        config.slam_min_matches = args.slam_min_matches
        logger.info(f"Override SLAM min matches: {args.slam_min_matches}")
    if args.target_fps is not None:
        config.performance_target_fps = args.target_fps
        logger.info(f"Override target FPS: {args.target_fps}")
    
    # Apply camera calibration overrides
    if any([args.camera_fx, args.camera_fy, args.camera_cx, args.camera_cy]):
        logger.info("Applying camera calibration overrides")
        if args.camera_fx:
            config.camera_intrinsics.fx = args.camera_fx
        if args.camera_fy:
            config.camera_intrinsics.fy = args.camera_fy
        if args.camera_cx:
            config.camera_intrinsics.cx = args.camera_cx
        if args.camera_cy:
            config.camera_intrinsics.cy = args.camera_cy
    
    logger.info("Red Zone Monitoring System starting...")
    logger.info(f"Camera source: {args.camera}")
    logger.info(f"Configuration: {args.config}")
    logger.info(f"Log level: {args.log_level}")
    logger.info(f"Debug mode: {args.debug}")
    
    # Run legacy demo if requested
    if args.demo:
        system = create_system_integration(config)
        if system is None:
            logger.error("Failed to initialize system integration")
            return 1
        logger.info("Running legacy demo mode...")
        run_system_demo(system, config)
        return 0
    
    # Check for headless mode
    if args.no_display:
        logger.error("Headless mode not yet implemented")
        return 1
    
    # Initialize and run main application
    try:
        app = RedZoneMonitoringApp(config, args.camera)
        
        if not app.initialize():
            logger.error("Failed to initialize application")
            return 1
        
        # Set initial debug mode if requested
        if args.debug:
            app.debug_mode = True
            app.system.set_debug_mode(True)
            logger.info("Debug mode enabled from command line")
        
        # Run the application
        return app.run()
        
    except Exception as e:
        logger.error(f"Application startup failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())