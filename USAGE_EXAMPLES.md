# Red Zone Monitoring System - Usage Examples

## Task 15.1 Implementation - Main Application with Camera Integration

The Red Zone Monitoring System now includes a complete main application with camera integration, CLI interface, and real-time display capabilities.

## Quick Start

### 1. Create Configuration File
```bash
# Create default configuration
python -m rzms.main --create-config --config my_config.json

# Create configuration with custom camera parameters
python -m rzms.main --create-config --config my_config.json \
    --camera-fx 500.0 --camera-fy 500.0 \
    --camera-cx 320.0 --camera-cy 240.0 \
    --yolo-confidence 0.7 \
    --slam-min-matches 75
```

### 2. Run with Different Camera Sources

#### Webcam
```bash
# Use default webcam (camera 0)
python -m rzms.main --camera 0 --config my_config.json

# Use secondary webcam
python -m rzms.main --camera 1 --config my_config.json
```

#### Video File
```bash
# Process video file
python -m rzms.main --camera video.mp4 --config my_config.json
```

#### DroidCam (Android/iOS Camera)
```bash
# Use DroidCam IP camera
python -m rzms.main --camera "http://192.168.1.100:4747/video" --config my_config.json
```

### 3. Runtime Options
```bash
# Start with debug mode enabled
python -m rzms.main --camera 0 --debug --config my_config.json

# Override configuration parameters
python -m rzms.main --camera 0 \
    --yolo-confidence 0.8 \
    --slam-min-matches 60 \
    --target-fps 20 \
    --config my_config.json
```

## Interactive Controls

### Keyboard Shortcuts (During Runtime)

| Key | Action | Description |
|-----|--------|-------------|
| `q` or `ESC` | Quit | Exit the application |
| `d` | Debug Mode | Toggle debug overlays (keypoints, matches, trajectory) |
| `z` | Zone Drawing | Enter/exit zone drawing mode |
| `c` | Complete Zone | Finish drawing current red zone polygon |
| `r` | Reset SLAM | Reinitialize SLAM tracking |
| `p` | Pause/Resume | Pause or resume frame processing |
| `s` | Save Config | Save current configuration to file |
| `h` | Help | Toggle help overlay display |

### Zone Drawing Workflow

1. **Enter Drawing Mode**: Press `z` to start drawing a red zone
2. **Click Points**: Click on the video display to define zone boundary points
3. **Complete Zone**: Press `c` to finish the polygon and save it
4. **Exit Drawing**: Press `z` again to exit drawing mode

## Display Features

### Main Display Window
- **Live Video Feed**: Real-time camera or video file display
- **Person Detection**: Bounding boxes around detected people
- **Red Zone Visualization**: Overlay of defined hazardous zones
- **Intrusion Alerts**: Visual alerts when people enter red zones
- **Status Information**: FPS, detection count, system status

### Debug Mode Overlays
- **SLAM Features**: ORB keypoints and feature matches
- **Camera Trajectory**: Path of camera movement in world coordinates
- **Pose Axes**: 3D coordinate axes showing camera orientation
- **Performance Metrics**: Processing times and system health

### Help Overlay
- **Keyboard Shortcuts**: On-screen reference for all controls
- **System Status**: Current mode indicators
- **Instructions**: Step-by-step zone drawing guide

## Configuration Options

### Camera Calibration
```bash
--camera-fx 500.0      # Focal length X (pixels)
--camera-fy 500.0      # Focal length Y (pixels)  
--camera-cx 320.0      # Principal point X (pixels)
--camera-cy 240.0      # Principal point Y (pixels)
```

### Detection Parameters
```bash
--yolo-confidence 0.7  # YOLO detection confidence threshold (0.0-1.0)
--slam-min-matches 50  # Minimum SLAM feature matches required
--target-fps 15        # Target processing frame rate
```

### System Options
```bash
--debug               # Start with debug mode enabled
--log-level DEBUG     # Set logging verbosity
--no-display         # Run without GUI (headless mode - not yet implemented)
```

## Example Workflows

### 1. Factory Floor Monitoring Setup
```bash
# 1. Create configuration for factory camera
python -m rzms.main --create-config --config factory_config.json \
    --camera-fx 800.0 --camera-fy 800.0 \
    --camera-cx 640.0 --camera-cy 360.0 \
    --yolo-confidence 0.6

# 2. Run with factory IP camera
python -m rzms.main --camera "http://factory-cam-01:8080/video" \
    --config factory_config.json

# 3. During runtime:
#    - Press 'z' to enter zone drawing mode
#    - Click around hazardous machinery to define red zones
#    - Press 'c' to complete each zone
#    - Press 'd' to enable debug mode for verification
```

### 2. Video Analysis Workflow
```bash
# 1. Process recorded video with custom settings
python -m rzms.main --camera safety_incident.mp4 \
    --yolo-confidence 0.5 \
    --slam-min-matches 40 \
    --debug

# 2. During playback:
#    - Press 'p' to pause at interesting moments
#    - Press 'z' to draw zones based on incident location
#    - Press 'd' to analyze SLAM tracking quality
#    - Press 's' to save configuration for similar videos
```

### 3. Development and Testing
```bash
# 1. Run legacy demo mode for system verification
python -m rzms.main --demo --config test_config.json

# 2. Test with webcam and debug enabled
python -m rzms.main --camera 0 --debug --log-level DEBUG

# 3. Create test configuration
python -m rzms.main --create-config --config test.json \
    --yolo-confidence 0.3 \
    --slam-min-matches 25 \
    --target-fps 10
```

## Performance Optimization

### Real-time Performance Tips
- Use lower YOLO confidence thresholds (0.5-0.7) for better detection
- Reduce SLAM minimum matches (30-50) for faster processing
- Set appropriate target FPS based on hardware capabilities
- Enable debug mode only when needed (impacts performance)

### Hardware Recommendations
- **Minimum**: 4GB RAM, integrated graphics, USB webcam
- **Recommended**: 8GB RAM, dedicated GPU, IP camera with good lighting
- **Optimal**: 16GB RAM, NVIDIA GPU with CUDA, multiple IP cameras

## Troubleshooting

### Common Issues

#### Camera Not Found
```bash
# Test different camera indices
python -m rzms.main --camera 0  # Try 0, 1, 2, etc.

# For IP cameras, verify URL format
python -m rzms.main --camera "http://192.168.1.100:4747/video"
```

#### Poor Detection Performance
```bash
# Lower confidence threshold
python -m rzms.main --camera 0 --yolo-confidence 0.4

# Reduce SLAM requirements
python -m rzms.main --camera 0 --slam-min-matches 30
```

#### SLAM Tracking Issues
```bash
# Enable debug mode to visualize features
python -m rzms.main --camera 0 --debug

# During runtime, press 'r' to reset SLAM tracking
```

## Integration with Existing Systems

### Configuration File Format
The system uses JSON configuration files that can be integrated with existing monitoring systems:

```json
{
  "camera_intrinsics": {
    "fx": 500.0,
    "fy": 500.0,
    "cx": 320.0,
    "cy": 240.0
  },
  "yolo_confidence_threshold": 0.7,
  "slam_min_matches": 50,
  "performance_target_fps": 15.0
}
```

### Log File Integration
The system generates structured logs that can be consumed by external monitoring systems:
- Intrusion events with timestamps and coordinates
- Performance metrics and system health
- Configuration changes and system events

This completes the implementation of Task 15.1 with full camera integration, CLI interface, and real-time monitoring capabilities.