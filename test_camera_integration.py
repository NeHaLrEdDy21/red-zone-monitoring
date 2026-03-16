#!/usr/bin/env python3
"""
Test the camera integration functionality of the Red Zone Monitoring System.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from rzms.main import CameraSource, RedZoneMonitoringApp
from rzms.utils.config import create_default_config

def test_camera_source():
    """Test the CameraSource class with different input types."""
    print("Testing CameraSource class...")
    
    # Test with video file
    print("\n1. Testing video file source:")
    camera = CameraSource("test_video.mp4")
    if camera.initialize():
        print("✓ Video file initialized successfully")
        
        # Get properties
        props = camera.get_properties()
        print(f"  Properties: {props}")
        
        # Read a few frames
        for i in range(3):
            ret, frame = camera.read_frame()
            if ret:
                print(f"  ✓ Frame {i+1} read successfully: {frame.shape}")
            else:
                print(f"  ✗ Failed to read frame {i+1}")
                break
        
        camera.release()
        print("  ✓ Camera released")
    else:
        print("✗ Failed to initialize video file")
    
    # Test with webcam (will likely fail in headless environment)
    print("\n2. Testing webcam source:")
    camera = CameraSource("0")
    if camera.initialize():
        print("✓ Webcam initialized successfully")
        props = camera.get_properties()
        print(f"  Properties: {props}")
        camera.release()
    else:
        print("✗ Webcam not available (expected in headless environment)")
    
    # Test with invalid source
    print("\n3. Testing invalid source:")
    camera = CameraSource("nonexistent.mp4")
    if camera.initialize():
        print("✗ Should have failed with invalid source")
    else:
        print("✓ Correctly failed with invalid source")

def test_app_initialization():
    """Test the RedZoneMonitoringApp initialization."""
    print("\n\nTesting RedZoneMonitoringApp initialization...")
    
    config = create_default_config()
    app = RedZoneMonitoringApp(config, "test_video.mp4")
    
    print("✓ App created successfully")
    print(f"  Camera source: {app.camera_source.source}")
    print(f"  Debug mode: {app.debug_mode}")
    print(f"  Drawing mode: {app.drawing_mode}")
    
    # Test initialization (without running the main loop)
    try:
        if app.initialize():
            print("✓ App initialized successfully")
            print(f"  System integration: {app.system is not None}")
            print(f"  Frame renderer: {app.renderer is not None}")
            print(f"  UI handler: {app.ui_handler is not None}")
            
            # Test keyboard input handling
            print("\nTesting keyboard input handling:")
            test_keys = [
                (ord('d'), "Toggle debug mode"),
                (ord('z'), "Toggle zone drawing"),
                (ord('p'), "Pause/resume"),
                (ord('h'), "Toggle help"),
                (ord('q'), "Quit (should return False)")
            ]
            
            for key, description in test_keys:
                result = app._handle_keyboard_input(key)
                print(f"  Key '{chr(key)}' ({description}): {'Continue' if result else 'Exit'}")
            
            app.cleanup()
            print("✓ App cleanup completed")
        else:
            print("✗ App initialization failed")
    except Exception as e:
        print(f"✗ App initialization error: {e}")

def test_cli_interface():
    """Test the CLI interface functionality."""
    print("\n\nTesting CLI interface...")
    
    # Test configuration creation
    import subprocess
    
    try:
        result = subprocess.run([
            sys.executable, "-m", "rzms.main", 
            "--create-config", "--config", "test_cli_config.json"
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            print("✓ Configuration creation successful")
        else:
            print(f"✗ Configuration creation failed: {result.stderr}")
    except subprocess.TimeoutExpired:
        print("✗ Configuration creation timed out")
    except Exception as e:
        print(f"✗ Configuration creation error: {e}")

if __name__ == "__main__":
    print("Red Zone Monitoring System - Camera Integration Test")
    print("=" * 60)
    
    test_camera_source()
    test_app_initialization()
    test_cli_interface()
    
    print("\n" + "=" * 60)
    print("Camera integration test completed!")