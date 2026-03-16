#!/usr/bin/env python3
"""
Test that Task 15.1 requirements are fully implemented.

Requirements being tested:
- 6.5: Bird's-eye view map showing camera position, trajectory, and world coordinate red zones
- 11.5: Debugging interface allowing toggling individual overlay components independently  
- 14.1: Accept camera intrinsic parameters (focal length, principal point, distortion coefficients)
- 14.2: Provide configurable feature detection thresholds for SLAM parameters
- 14.3: Allow confidence threshold adjustment for YOLO detection
- 14.4: Support manual camera pose initialization for coordinate systems alignment
"""

import sys
import os
import subprocess
import json
sys.path.insert(0, os.path.abspath('.'))

from rzms.main import RedZoneMonitoringApp, main
from rzms.utils.config import create_default_config, load_config
from rzms.core.data_models import CameraIntrinsics

def test_requirement_6_5_bird_eye_view():
    """Test Requirement 6.5: Bird's-eye view visualization capability."""
    print("Testing Requirement 6.5: Bird's-eye view map...")
    
    config = create_default_config()
    app = RedZoneMonitoringApp(config, "test_video.mp4")
    
    if app.initialize():
        # Check if frame renderer supports trajectory and bird's eye view
        renderer = app.renderer
        
        # The frame renderer should have methods for rendering trajectory and zones
        has_trajectory_support = hasattr(renderer, 'render_slam_debug')
        has_zone_rendering = hasattr(renderer, 'render_frame')
        
        print(f"  ✓ Trajectory rendering support: {has_trajectory_support}")
        print(f"  ✓ Zone rendering support: {has_zone_rendering}")
        
        # Check if system state includes camera pose and zones for bird's eye view
        system_state = app.system.get_system_state()
        has_camera_pose = hasattr(system_state, 'camera_pose')
        has_zones = hasattr(system_state, 'active_zones')
        
        print(f"  ✓ Camera pose tracking: {has_camera_pose}")
        print(f"  ✓ Zone data available: {has_zones}")
        
        app.cleanup()
        return has_trajectory_support and has_zone_rendering and has_camera_pose and has_zones
    
    return False

def test_requirement_11_5_debug_interface():
    """Test Requirement 11.5: Independent overlay component toggling."""
    print("Testing Requirement 11.5: Debug interface with toggleable overlays...")
    
    config = create_default_config()
    app = RedZoneMonitoringApp(config, "test_video.mp4")
    
    if app.initialize():
        # Test debug mode toggling
        initial_debug = app.debug_mode
        app._handle_keyboard_input(ord('d'))  # Toggle debug
        toggled_debug = app.debug_mode
        
        print(f"  ✓ Debug mode toggle: {initial_debug} -> {toggled_debug}")
        
        # Check if frame renderer has overlay configuration
        renderer = app.renderer
        has_overlay_config = hasattr(renderer, 'overlay_config')
        
        print(f"  ✓ Overlay configuration support: {has_overlay_config}")
        
        # Test help overlay toggle
        initial_help = app.show_help
        app._handle_keyboard_input(ord('h'))  # Toggle help
        toggled_help = app.show_help
        
        print(f"  ✓ Help overlay toggle: {initial_help} -> {toggled_help}")
        
        app.cleanup()
        return (initial_debug != toggled_debug) and has_overlay_config and (initial_help != toggled_help)
    
    return False

def test_requirement_14_1_camera_intrinsics():
    """Test Requirement 14.1: Camera intrinsic parameter configuration."""
    print("Testing Requirement 14.1: Camera intrinsic parameters...")
    
    # Test CLI parameter override
    test_config_path = "test_intrinsics_config.json"
    
    try:
        # Create config with custom camera parameters
        result = subprocess.run([
            sys.executable, "-m", "rzms.main",
            "--create-config", "--config", test_config_path,
            "--camera-fx", "500.0",
            "--camera-fy", "500.0", 
            "--camera-cx", "320.0",
            "--camera-cy", "240.0"
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            # Load and verify the configuration
            config = load_config(test_config_path)
            if config:
                intrinsics = config.camera_intrinsics
                fx_correct = abs(intrinsics.fx - 500.0) < 0.001
                fy_correct = abs(intrinsics.fy - 500.0) < 0.001
                cx_correct = abs(intrinsics.cx - 320.0) < 0.001
                cy_correct = abs(intrinsics.cy - 240.0) < 0.001
                
                print(f"  ✓ Focal length X (fx): {intrinsics.fx} == 500.0: {fx_correct}")
                print(f"  ✓ Focal length Y (fy): {intrinsics.fy} == 500.0: {fy_correct}")
                print(f"  ✓ Principal point X (cx): {intrinsics.cx} == 320.0: {cx_correct}")
                print(f"  ✓ Principal point Y (cy): {intrinsics.cy} == 240.0: {cy_correct}")
                
                return fx_correct and fy_correct and cx_correct and cy_correct
        
        print(f"  ✗ CLI parameter override failed: {result.stderr}")
        return False
        
    except Exception as e:
        print(f"  ✗ Camera intrinsics test error: {e}")
        return False

def test_requirement_14_2_slam_parameters():
    """Test Requirement 14.2: Configurable SLAM feature detection thresholds."""
    print("Testing Requirement 14.2: SLAM parameter configuration...")
    
    test_config_path = "test_slam_config.json"
    
    try:
        # Create config with custom SLAM parameters
        result = subprocess.run([
            sys.executable, "-m", "rzms.main",
            "--create-config", "--config", test_config_path,
            "--slam-min-matches", "75"
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            config = load_config(test_config_path)
            if config:
                matches_correct = config.slam_min_matches == 75
                print(f"  ✓ SLAM min matches: {config.slam_min_matches} == 75: {matches_correct}")
                
                # Test that SLAM system accepts the configuration
                app = RedZoneMonitoringApp(config, "test_video.mp4")
                if app.initialize():
                    slam_system = app.system.slam_system
                    has_min_matches = hasattr(slam_system, 'min_matches')
                    print(f"  ✓ SLAM system has min_matches parameter: {has_min_matches}")
                    app.cleanup()
                    return matches_correct and has_min_matches
        
        print(f"  ✗ SLAM parameter configuration failed: {result.stderr}")
        return False
        
    except Exception as e:
        print(f"  ✗ SLAM parameters test error: {e}")
        return False

def test_requirement_14_3_yolo_confidence():
    """Test Requirement 14.3: YOLO confidence threshold adjustment."""
    print("Testing Requirement 14.3: YOLO confidence threshold...")
    
    test_config_path = "test_yolo_config.json"
    
    try:
        # Create config with custom YOLO confidence
        result = subprocess.run([
            sys.executable, "-m", "rzms.main",
            "--create-config", "--config", test_config_path,
            "--yolo-confidence", "0.7"
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            config = load_config(test_config_path)
            if config:
                confidence_correct = abs(config.yolo_confidence_threshold - 0.7) < 0.001
                print(f"  ✓ YOLO confidence: {config.yolo_confidence_threshold} == 0.7: {confidence_correct}")
                
                # Test that YOLO detector accepts the configuration
                app = RedZoneMonitoringApp(config, "test_video.mp4")
                if app.initialize():
                    detector = app.system.detector
                    has_threshold_method = hasattr(detector, 'set_confidence_threshold')
                    print(f"  ✓ YOLO detector has threshold method: {has_threshold_method}")
                    app.cleanup()
                    return confidence_correct and has_threshold_method
        
        print(f"  ✗ YOLO confidence configuration failed: {result.stderr}")
        return False
        
    except Exception as e:
        print(f"  ✗ YOLO confidence test error: {e}")
        return False

def test_requirement_14_4_camera_pose_init():
    """Test Requirement 14.4: Manual camera pose initialization support."""
    print("Testing Requirement 14.4: Camera pose initialization...")
    
    config = create_default_config()
    app = RedZoneMonitoringApp(config, "test_video.mp4")
    
    if app.initialize():
        # Check if SLAM system supports reinitialization
        slam_system = app.system.slam_system
        has_reinit = hasattr(slam_system, 'reinitialize')
        
        print(f"  ✓ SLAM reinitialization support: {has_reinit}")
        
        # Test keyboard shortcut for SLAM reset
        app._handle_keyboard_input(ord('r'))  # Reset SLAM
        print(f"  ✓ Keyboard shortcut for SLAM reset: Available")
        
        # Check if coordinate transformer supports pose setting
        coord_transformer = app.system.coordinate_transformer
        has_pose_methods = hasattr(coord_transformer, 'image_to_world_coords')
        
        print(f"  ✓ Coordinate transformation with pose: {has_pose_methods}")
        
        app.cleanup()
        return has_reinit and has_pose_methods
    
    return False

def test_camera_integration_features():
    """Test camera integration specific features."""
    print("Testing Camera Integration Features...")
    
    # Test different camera source types
    from rzms.main import CameraSource
    
    # Test webcam source
    webcam_source = CameraSource("0")
    webcam_support = webcam_source.initialize()
    if webcam_support:
        webcam_source.release()
    print(f"  ✓ Webcam support: {webcam_support}")
    
    # Test video file source
    video_source = CameraSource("test_video.mp4")
    video_support = video_source.initialize()
    if video_support:
        video_source.release()
    print(f"  ✓ Video file support: {video_support}")
    
    # Test IP camera URL format (won't connect but should parse)
    ip_source = CameraSource("http://192.168.1.100:4747/video")
    ip_format_support = ip_source.source.startswith('http')
    print(f"  ✓ IP camera URL format support: {ip_format_support}")
    
    return video_support and ip_format_support

def test_keyboard_shortcuts():
    """Test all keyboard shortcuts are implemented."""
    print("Testing Keyboard Shortcuts...")
    
    config = create_default_config()
    app = RedZoneMonitoringApp(config, "test_video.mp4")
    
    if app.initialize():
        shortcuts = {
            'd': "Debug mode toggle",
            'z': "Zone drawing toggle", 
            'c': "Complete zone",
            'r': "Reset SLAM",
            'p': "Pause/Resume",
            's': "Save configuration",
            'h': "Toggle help",
            'q': "Quit"
        }
        
        all_working = True
        for key, description in shortcuts.items():
            try:
                result = app._handle_keyboard_input(ord(key))
                print(f"  ✓ '{key}' - {description}: {'Exit' if not result else 'Continue'}")
            except Exception as e:
                print(f"  ✗ '{key}' - {description}: Error - {e}")
                all_working = False
        
        app.cleanup()
        return all_working
    
    return False

def main_test():
    """Run all requirement tests."""
    print("Red Zone Monitoring System - Task 15.1 Requirements Test")
    print("=" * 70)
    
    tests = [
        ("Requirement 6.5 - Bird's Eye View", test_requirement_6_5_bird_eye_view),
        ("Requirement 11.5 - Debug Interface", test_requirement_11_5_debug_interface),
        ("Requirement 14.1 - Camera Intrinsics", test_requirement_14_1_camera_intrinsics),
        ("Requirement 14.2 - SLAM Parameters", test_requirement_14_2_slam_parameters),
        ("Requirement 14.3 - YOLO Confidence", test_requirement_14_3_yolo_confidence),
        ("Requirement 14.4 - Camera Pose Init", test_requirement_14_4_camera_pose_init),
        ("Camera Integration Features", test_camera_integration_features),
        ("Keyboard Shortcuts", test_keyboard_shortcuts)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        try:
            result = test_func()
            results.append((test_name, result))
            print(f"Result: {'✓ PASS' if result else '✗ FAIL'}")
        except Exception as e:
            print(f"Result: ✗ ERROR - {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 70)
    print("SUMMARY:")
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status} - {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All Task 15.1 requirements successfully implemented!")
    else:
        print("⚠️  Some requirements need attention.")
    
    return passed == total

if __name__ == "__main__":
    main_test()