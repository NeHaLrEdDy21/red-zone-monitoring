# ORB-SLAM3 Setup Guide

This guide helps you set up ORB-SLAM3 for the Red Zone Monitoring System.

## Prerequisites

### 1. Install System Dependencies

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install -y cmake build-essential
sudo apt install -y libeigen3-dev libopencv-dev
sudo apt install -y libpangolin-dev
sudo apt install -y libboost-all-dev
```

**macOS:**
```bash
brew install cmake eigen opencv
brew install pangolin
brew install boost
```

### 2. Install Python Dependencies

```bash
pip install orbslam3-python
pip install pangolin
```

## ORB-SLAM3 Configuration

### 1. Download Vocabulary File

Download the ORB vocabulary file from the ORB-SLAM3 repository:

```bash
mkdir -p config
cd config
wget https://github.com/UZ-SLAMLab/ORB_SLAM3/raw/master/Vocabulary/ORBvoc.txt
```

### 2. Camera Calibration

Calibrate your camera to get intrinsic parameters. You can use OpenCV's calibration tools or the provided calibration script:

```python
# Example camera calibration
import cv2
import numpy as np

# Use checkerboard pattern for calibration
# Update the camera parameters in the generated config file
```

### 3. Configuration Files

The system will automatically create configuration files, but you may need to adjust:

- `config/monocular.yaml` - Camera parameters and ORB settings
- `config/ORBvoc.txt` - ORB vocabulary (download required)

## Usage

### Basic Usage

```python
from rzms.components.slam import SLAMSystem
from rzms.core.data_models import CameraIntrinsics

# Camera intrinsics (replace with your calibrated values)
intrinsics = CameraIntrinsics(
    fx=525.0, fy=525.0,
    cx=319.5, cy=239.5,
    k1=0.0, k2=0.0, p1=0.0, p2=0.0
)

# Initialize SLAM system (will use ORB-SLAM3 if available)
slam = SLAMSystem(camera_intrinsics=intrinsics)

# Process frames
for frame in video_frames:
    result = slam.process_frame(frame)
    if result.pose:
        print(f"Camera pose: {result.pose}")
```

### Advanced Configuration

```python
# Custom ORB-SLAM3 settings
slam = SLAMSystem(
    camera_intrinsics=intrinsics,
    vocabulary_path="config/ORBvoc.txt",
    settings_path="config/monocular.yaml",
    use_viewer=True,  # Enable visualization
    save_map=True,    # Save map for persistence
    map_file="my_map.bin"
)
```

## Troubleshooting

### Common Issues

1. **ORB-SLAM3 not found**: Install `orbslam3-python` package
2. **Vocabulary file missing**: Download ORBvoc.txt to config directory
3. **Poor tracking**: Calibrate camera properly and adjust ORB parameters
4. **Memory issues**: Reduce ORB features or use map saving/loading

### Performance Optimization

- Adjust `ORBextractor.nFeatures` in settings file
- Use map persistence to avoid reinitialization
- Enable/disable viewer based on performance needs
- Consider using stereo or RGB-D for better robustness

## Map Persistence

ORB-SLAM3 supports saving and loading maps:

```python
# Save current map
slam.save_map("session_map.bin")

# Load existing map
slam.load_map("session_map.bin")
```

This allows you to:
- Resume tracking in known environments
- Share maps between sessions
- Reduce initialization time