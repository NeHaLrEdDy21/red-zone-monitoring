#!/usr/bin/env python3
"""
Create a simple test video for testing the Red Zone Monitoring System.
"""

import cv2
import numpy as np

def create_test_video(filename="test_video.mp4", duration_seconds=5, fps=30):
    """Create a simple test video with moving objects."""
    
    # Video properties
    width, height = 640, 480
    total_frames = duration_seconds * fps
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    print(f"Creating test video: {filename}")
    print(f"Duration: {duration_seconds}s, FPS: {fps}, Frames: {total_frames}")
    
    for frame_num in range(total_frames):
        # Create a frame with moving rectangle (simulating a person)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Background
        frame[:] = (50, 50, 50)  # Dark gray background
        
        # Moving rectangle (simulating a person)
        x = int((frame_num / total_frames) * (width - 100))
        y = height // 2 - 50
        cv2.rectangle(frame, (x, y), (x + 60, y + 100), (0, 255, 0), -1)
        
        # Add some text
        cv2.putText(frame, f"Frame {frame_num + 1}/{total_frames}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add a static "hazard zone" area
        cv2.rectangle(frame, (400, 200), (600, 400), (0, 0, 255), 2)
        cv2.putText(frame, "Hazard Zone", (420, 190), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        out.write(frame)
        
        if frame_num % 30 == 0:
            print(f"Progress: {frame_num}/{total_frames} frames")
    
    out.release()
    print(f"Test video created: {filename}")

if __name__ == "__main__":
    create_test_video()