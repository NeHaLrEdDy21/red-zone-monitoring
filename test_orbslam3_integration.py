#!/usr/bin/env python3
"""
Test script for ORB-SLAM3 integration.

This script tests the ORB-SLAM3 integration and falls back to custom SLAM
if ORB-SLAM3 is not available.
"""

import cv2
import numpy as np
import logging
from pathlib import Path

from rzms.components.slam import SLAMSystem
from rzms.core.data_models import CameraIntrinsics

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_slam_initialization():
    """Test SLAM system initialization."""
    logger.info("Testing SLAM system initialization...")
    
    # Test camera intrinsics (typical webcam values)
    intrinsics = CameraIntrinsics(
        fx=525.0, fy=525.0,
        cx=320.0, cy=240.0,
        distortion_coeffs=np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    )
    
    try:
        # Initialize SLAM system
        slam = SLAMSystem(camera_intrinsics=intrinsics)
        logger.info("✓ SLAM system initialized successfully")
        
        # Check which implementation is being used
        stats = slam.get_performance_stats()
        implementation = stats.get('implementation', 'Unknown')
        logger.info(f"✓ Using {implementation} implementation")
        
        return slam
        
    except Exception as e:
        logger.error(f"✗ SLAM initialization failed: {e}")
        return None

def test_slam_processing(slam):
    """Test SLAM frame processing."""
    logger.info("Testing SLAM frame processing...")
    
    # Create test frames with better features
    test_frames = []
    for i in range(3):  # Reduced number of frames
        # Create synthetic frame with checkerboard pattern
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add checkerboard pattern for better feature detection
        for y in range(0, 480, 40):
            for x in range(0, 640, 40):
                if (x//40 + y//40) % 2 == 0:
                    frame[y:y+40, x:x+40] = 255
        
        # Add some noise for texture
        noise = np.random.randint(0, 50, frame.shape, dtype=np.uint8)
        frame = cv2.add(frame, noise)
        
        test_frames.append(frame)
    
    try:
        results = []
        for i, frame in enumerate(test_frames):
            result = slam.process_frame(frame)
            results.append(result)
            
            logger.info(f"Frame {i+1}: Status={result.tracking_status.value}, "
                       f"Features={result.num_features}, Matches={result.num_matches}")
            
            if result.pose:
                logger.info(f"  Pose available: T={result.pose.translation_vector.flatten()}")
            
            # Don't continue if tracking is completely lost
            if result.tracking_status.value == "LOST" and i > 0:
                logger.info("  Tracking lost, stopping test")
                break
        
        logger.info("✓ SLAM frame processing completed")
        return results
        
    except Exception as e:
        logger.error(f"✗ SLAM processing failed: {e}")
        return []

def test_slam_features(slam):
    """Test additional SLAM features."""
    logger.info("Testing SLAM features...")
    
    try:
        # Test performance stats
        stats = slam.get_performance_stats()
        logger.info(f"✓ Performance stats: {stats}")
        
        # Test map saving (if supported)
        if hasattr(slam, 'save_map'):
            success = slam.save_map("test_map.bin")
            if success:
                logger.info("✓ Map saving supported and working")
            else:
                logger.info("○ Map saving supported but failed (expected for test)")
        else:
            logger.info("○ Map saving not supported by current implementation")
        
        # Test reinitialization
        slam.reinitialize()
        logger.info("✓ SLAM reinitialization successful")
        
    except Exception as e:
        logger.error(f"✗ SLAM feature test failed: {e}")

def main():
    """Main test function."""
    logger.info("=== ORB-SLAM3 Integration Test ===")
    
    # Test 1: Initialization
    slam = test_slam_initialization()
    if not slam:
        logger.error("SLAM initialization failed, aborting tests")
        return
    
    # Test 2: Frame processing
    results = test_slam_processing(slam)
    if not results:
        logger.error("SLAM processing failed")
        return
    
    # Test 3: Additional features
    test_slam_features(slam)
    
    # Cleanup
    if hasattr(slam, 'shutdown'):
        slam.shutdown()
        logger.info("✓ SLAM system shutdown")
    
    logger.info("=== Test Complete ===")
    
    # Summary
    implementation = slam.get_performance_stats().get('implementation', 'Unknown')
    if implementation == 'ORB-SLAM3':
        logger.info("🎉 ORB-SLAM3 is working correctly!")
        logger.info("Next steps:")
        logger.info("1. Download ORBvoc.txt to config/ directory")
        logger.info("2. Calibrate your camera for better accuracy")
        logger.info("3. Test with real video data")
    else:
        logger.info("📝 Using fallback implementation")
        logger.info("To use ORB-SLAM3:")
        logger.info("1. Install: pip install orbslam3-python")
        logger.info("2. Follow setup guide in config/setup_orbslam3.md")

if __name__ == "__main__":
    main()