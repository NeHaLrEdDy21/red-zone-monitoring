# Red Zone Monitoring System (RZMS)

An enterprise-grade computer vision solution for industrial safety monitoring that combines YOLO-based person detection, Visual SLAM, and interactive red zone management.

## Features

- **Real-time Person Detection**: YOLOv8-based person detection with configurable confidence thresholds
- **Advanced Visual SLAM**: ORB-SLAM3 integration with mapping, loop closure, and relocalization
- **Interactive Zone Drawing**: Click-to-draw red zone definition with accurate coordinate conversion
- **World Coordinate Storage**: Zones stored in world coordinates, independent of camera movement
- **Intrusion Detection**: Real-time monitoring with immediate alerts and confirmation mechanisms
- **Map Persistence**: Save and load SLAM maps for consistent tracking across sessions
- **Modular Architecture**: Clean separation of concerns with well-defined interfaces
- **Comprehensive Testing**: Both unit tests and property-based tests for reliability

## Architecture

The system follows a modular design with clear interfaces:

- **Core Components**: Data models and abstract interfaces
- **Detection**: YOLO-based person detection
- **SLAM**: ORB-SLAM3 for robust visual SLAM with mapping and loop closure
- **Tracking**: Multi-object person tracking across frames
- **Coordinate Transformation**: Mathematical coordinate system conversions
- **Zone Management**: Interactive zone creation and storage
- **Zone Monitoring**: Real-time intrusion detection
- **UI Handling**: User interaction management

## Installation

### Prerequisites

- Python 3.8 or higher
- OpenCV 4.8.0 or higher
- CUDA-capable GPU (recommended for real-time performance)

### ORB-SLAM3 Setup (Recommended)

For production-grade SLAM capabilities:

```bash
# Install system dependencies (Ubuntu/Debian)
sudo apt install -y cmake build-essential libeigen3-dev libopencv-dev libpangolin-dev

# Install Python packages
pip install orbslam3-python pangolin

# Download ORB vocabulary
mkdir -p config
wget -O config/ORBvoc.txt https://github.com/UZ-SLAMLab/ORB_SLAM3/raw/master/Vocabulary/ORBvoc.txt
```

See `config/setup_orbslam3.md` for detailed setup instructions.

### Install from Source

```bash
git clone https://github.com/rzms/red-zone-monitoring.git
cd red-zone-monitoring
pip install -r requirements.txt
pip install -e .
```

### Install Dependencies Only

```bash
pip install opencv-python numpy ultralytics pytest hypothesis
```

## Quick Start

### Test ORB-SLAM3 Integration

```bash
# Test the SLAM system
python test_orbslam3_integration.py
```

This will test both ORB-SLAM3 (if available) and the fallback implementation.

### Basic Usage

```python
from rzms.components.slam import SLAMSystem
from rzms.core.data_models import CameraIntrinsics

# Camera calibration (replace with your values)
intrinsics = CameraIntrinsics(
    fx=525.0, fy=525.0,
    cx=320.0, cy=240.0,
    k1=0.0, k2=0.0, p1=0.0, p2=0.0
)

# Initialize SLAM (uses ORB-SLAM3 if available)
slam = SLAMSystem(camera_intrinsics=intrinsics)

# Process video frames
for frame in video_frames:
    result = slam.process_frame(frame)
    if result.pose:
        print(f"Camera position: {result.pose.translation_vector}")
```

### Configuration

The system uses a JSON configuration file for camera calibration and system parameters:

```json
{
  "camera_intrinsics": {
    "fx": 800.0,
    "fy": 800.0,
    "cx": 320.0,
    "cy": 240.0,
    "distortion_coeffs": [0, 0, 0, 0, 0]
  },
  "yolo_confidence_threshold": 0.5,
  "slam_min_matches": 50,
  "zone_confirmation_frames": 3,
  "performance_target_fps": 15.0
}
```

## Development

### Project Structure

```
rzms/
├── core/                   # Core data models and interfaces
│   ├── data_models.py     # Data structures
│   └── interfaces.py      # Abstract interfaces
├── components/            # Component implementations
│   ├── detector.py        # YOLO person detection
│   ├── slam.py           # Visual SLAM system
│   ├── tracker.py        # Person tracking
│   ├── coordinate_transformer.py  # Coordinate conversions
│   ├── zone_manager.py   # Zone management
│   ├── zone_monitor.py   # Intrusion detection
│   └── ui_handler.py     # UI interactions
├── utils/                # Utility functions
│   ├── logging.py        # Logging setup
│   ├── config.py         # Configuration management
│   └── performance.py    # Performance monitoring
└── main.py              # Application entry point

tests/
├── unit/                 # Unit tests
├── property/            # Property-based tests
└── conftest.py          # Test configuration
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=rzms

# Run property-based tests only
pytest tests/property/

# Run unit tests only  
pytest tests/unit/
```

### Code Quality

```bash
# Format code
black rzms/ tests/

# Lint code
flake8 rzms/ tests/

# Type checking
mypy rzms/
```

## Requirements Traceability

This implementation addresses the following requirements:

- **Requirement 1**: YOLO Person Detection and Tracking
- **Requirement 2**: Interactive Red Zone Drawing Interface
- **Requirement 3**: Mouse Click Coordinate Accuracy
- **Requirement 4**: World Coordinate Red Zone Storage
- **Requirement 5**: Visual SLAM and Visual Odometry
- **Requirement 12**: Modular Architecture
- **Requirement 13**: Performance Requirements
- **Requirement 14**: Configuration and Calibration
- **Requirement 15**: Data Persistence and Logging

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes with appropriate tests
4. Ensure all tests pass
5. Submit a pull request

## Status

🚧 **In Development** - Core interfaces and data models complete. Component implementations in progress.

### Completed
- ✅ Project structure and packaging
- ✅ Core data models and interfaces
- ✅ Configuration management
- ✅ Logging and performance monitoring
- ✅ Test framework setup

### In Progress
- 🔄 Component implementations (Tasks 2-15)
- 🔄 Property-based testing
- 🔄 Integration testing
- 🔄 Main application entry point

### Planned
- 📋 Documentation and examples
- 📋 Performance optimization
- 📋 Multi-camera support
- 📋 Web interface (optional)