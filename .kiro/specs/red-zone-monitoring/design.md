# Design Document: Red Zone Monitoring System

## Overview

The Red Zone Monitoring System is an enterprise-grade computer vision solution that combines YOLO-based person detection, robust Visual SLAM, and interactive red zone management for industrial safety monitoring. The system addresses critical coordinate transformation issues, SLAM tracking failures, and UI interaction problems while maintaining real-time performance suitable for factory environments.

The architecture follows a modular design with clear separation of concerns, enabling independent operation of detection, tracking, coordinate transformation, and user interface components. The system transforms user-defined red zones from image coordinates to world coordinates, ensuring zones remain fixed in physical space regardless of camera movement.

## Architecture

### System Architecture Overview

```mermaid
graph TB
    subgraph "Input Layer"
        Camera[Camera Feed]
        UI[User Interface]
    end
    
    subgraph "Processing Core"
        YOLO[YOLO Detector]
        SLAM[SLAM System]
        Tracker[Person Tracker]
        CoordTrans[Coordinate Transformer]
    end
    
    subgraph "Monitoring Layer"
        ZoneManager[Zone Manager]
        ZoneMonitor[Zone Monitor]
        AlertSystem[Alert System]
    end
    
    subgraph "Visualization Layer"
        Renderer[Frame Renderer]
        DebugViz[Debug Visualizer]
        UIHandler[UI Handler]
    end
    
    subgraph "Storage Layer"
        ZoneStorage[Zone Storage]
        ConfigStorage[Config Storage]
        Logger[Event Logger]
    end
    
    Camera --> YOLO
    Camera --> SLAM
    Camera --> Renderer
    
    YOLO --> Tracker
    SLAM --> CoordTrans
    Tracker --> CoordTrans
    
    UI --> UIHandler
    UIHandler --> CoordTrans
    CoordTrans --> ZoneManager
    
    ZoneManager --> ZoneStorage
    ZoneManager --> ZoneMonitor
    
    CoordTrans --> ZoneMonitor
    ZoneMonitor --> AlertSystem
    
    Renderer --> DebugViz
    AlertSystem --> Renderer
    ZoneManager --> Renderer
    
    ZoneStorage --> ConfigStorage
    AlertSystem --> Logger
```

### Coordinate System Flow

```mermaid
graph LR
    subgraph "User Interaction"
        MouseClick[Mouse Click<br/>Display Frame]
    end
    
    subgraph "Coordinate Conversion"
        Scale[Scale to<br/>Processing Frame]
        Project[Project to<br/>Ground Plane]
        Transform[Transform to<br/>World Coordinates]
    end
    
    subgraph "Storage & Monitoring"
        Store[Store World<br/>Coordinates]
        Monitor[Monitor<br/>Intrusions]
    end
    
    subgraph "Visualization"
        WorldToCamera[World to<br/>Camera Transform]
        CameraToImage[Camera to<br/>Image Project]
        Display[Display on<br/>Current Frame]
    end
    
    MouseClick --> Scale
    Scale --> Project
    Project --> Transform
    Transform --> Store
    Store --> Monitor
    
    Store --> WorldToCamera
    WorldToCamera --> CameraToImage
    CameraToImage --> Display
```

## Components and Interfaces

### 1. YOLO Detector Component

**Purpose**: Real-time person detection with bounding box extraction

**Interface**:
```python
class YOLODetector:
    def detect_people(self, frame: np.ndarray) -> List[Detection]:
        """Detect people in frame, return bounding boxes with confidence"""
        pass
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """Configure detection confidence threshold"""
        pass

@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float
    center_point: Tuple[float, float]  # x, y center
    bottom_center: Tuple[float, float]  # x, y bottom center for ground projection
```

**Key Features**:
- Optimized for person class detection
- Configurable confidence thresholds (default 0.5)
- Efficient bounding box extraction
- Bottom center calculation for ground plane projection

### 2. SLAM System Component

**Purpose**: Robust camera pose estimation with enhanced feature matching

**Interface**:
```python
class SLAMSystem:
    def process_frame(self, frame: np.ndarray) -> SLAMResult:
        """Process frame and update camera pose"""
        pass
    
    def get_camera_pose(self) -> Optional[CameraPose]:
        """Get current camera pose in world coordinates"""
        pass
    
    def reinitialize(self) -> None:
        """Reinitialize SLAM after tracking failure"""
        pass

@dataclass
class SLAMResult:
    pose: Optional[CameraPose]
    keypoints: List[cv2.KeyPoint]
    matches: List[cv2.DMatch]
    tracking_status: TrackingStatus
    
@dataclass
class CameraPose:
    rotation_matrix: np.ndarray  # 3x3
    translation_vector: np.ndarray  # 3x1
    timestamp: float
```

**Enhanced Feature Matching**:
- ORB feature detector with 1000+ keypoints capacity
- KNN matching with Lowe ratio test (threshold 0.7)
- Minimum match threshold (50 matches) for pose estimation
- Recovery mechanism for tracking failures
- Graceful degradation with status reporting

### 3. Person Tracker Component

**Purpose**: Multi-object tracking across frames with ID assignment

**Interface**:
```python
class PersonTracker:
    def update_tracks(self, detections: List[Detection]) -> List[TrackedPerson]:
        """Update person tracks with new detections"""
        pass
    
    def get_active_tracks(self) -> List[TrackedPerson]:
        """Get all currently active person tracks"""
        pass

@dataclass
class TrackedPerson:
    track_id: int
    detection: Detection
    world_position: Optional[Tuple[float, float, float]]
    track_history: List[Detection]
    last_seen: float
```

### 4. Coordinate Transformer Component

**Purpose**: Handle all coordinate system conversions with mathematical precision

**Interface**:
```python
class CoordinateTransformer:
    def __init__(self, camera_intrinsics: CameraIntrinsics):
        self.intrinsics = camera_intrinsics
        self.display_scale = (1.0, 1.0)  # Updated when display size changes
    
    def set_display_scale(self, original_size: Tuple[int, int], display_size: Tuple[int, int]) -> None:
        """Update scaling factors for display frame conversion"""
        pass
    
    def display_to_processing_coords(self, x: float, y: float) -> Tuple[float, float]:
        """Convert display frame coordinates to processing frame coordinates"""
        pass
    
    def image_to_world_coords(self, image_point: Tuple[float, float], 
                             camera_pose: CameraPose, z_plane: float = 0.0) -> Tuple[float, float, float]:
        """Project image coordinates to world coordinates on specified z-plane"""
        pass
    
    def world_to_image_coords(self, world_point: Tuple[float, float, float], 
                             camera_pose: CameraPose) -> Tuple[float, float]:
        """Project world coordinates to image coordinates"""
        pass

@dataclass
class CameraIntrinsics:
    fx: float  # Focal length x
    fy: float  # Focal length y
    cx: float  # Principal point x
    cy: float  # Principal point y
    distortion_coeffs: np.ndarray  # Distortion coefficients
```

**Mathematical Implementation**:
- Correct matrix multiplication order: `point * extrinsic * intrinsic`
- Right-handed coordinate system conventions
- Sub-pixel accuracy for precise transformations
- Validation of transformation matrices

### 5. Zone Manager Component

**Purpose**: Manage red zone creation, storage, and coordinate conversion

**Interface**:
```python
class ZoneManager:
    def start_zone_drawing(self) -> None:
        """Begin interactive zone drawing mode"""
        pass
    
    def add_zone_point(self, display_coords: Tuple[float, float], 
                      camera_pose: CameraPose) -> None:
        """Add point to current zone being drawn"""
        pass
    
    def complete_zone(self) -> RedZone:
        """Complete current zone and store in world coordinates"""
        pass
    
    def get_zones_for_display(self, camera_pose: CameraPose) -> List[DisplayZone]:
        """Get zones projected to current camera view for display"""
        pass

@dataclass
class RedZone:
    zone_id: str
    world_points: List[Tuple[float, float, float]]  # World coordinate polygon
    created_timestamp: float
    
@dataclass
class DisplayZone:
    zone_id: str
    image_points: List[Tuple[float, float]]  # Projected to current view
    is_complete: bool
```

### 6. Zone Monitor Component

**Purpose**: Real-time intrusion detection with world coordinate comparison

**Interface**:
```python
class ZoneMonitor:
    def check_intrusions(self, tracked_people: List[TrackedPerson], 
                        zones: List[RedZone]) -> List[Intrusion]:
        """Check if any people are in red zones"""
        pass
    
    def is_point_in_zone(self, point: Tuple[float, float, float], 
                        zone: RedZone) -> bool:
        """Test if world coordinate point is inside zone polygon"""
        pass

@dataclass
class Intrusion:
    person_id: int
    zone_id: str
    world_position: Tuple[float, float, float]
    timestamp: float
    confidence_frames: int  # Frames of continuous detection
```

### 7. UI Handler Component

**Purpose**: Manage user interactions with coordinate accuracy fixes

**Interface**:
```python
class UIHandler:
    def handle_mouse_click(self, display_x: float, display_y: float) -> None:
        """Handle mouse click with proper coordinate conversion"""
        pass
    
    def set_drawing_mode(self, enabled: bool) -> None:
        """Enable/disable zone drawing mode"""
        pass
    
    def get_preview_zone(self) -> Optional[List[Tuple[float, float]]]:
        """Get current zone being drawn for preview display"""
        pass
```

## Data Models

### Core Data Structures

```python
@dataclass
class SystemState:
    """Central system state container"""
    current_frame: np.ndarray
    camera_pose: Optional[CameraPose]
    tracked_people: List[TrackedPerson]
    active_zones: List[RedZone]
    current_intrusions: List[Intrusion]
    slam_status: TrackingStatus
    debug_mode: bool

@dataclass
class FrameProcessingResult:
    """Result of processing a single frame"""
    detections: List[Detection]
    slam_result: SLAMResult
    tracked_people: List[TrackedPerson]
    intrusions: List[Intrusion]
    processing_time_ms: float

@dataclass
class SystemConfiguration:
    """System configuration parameters"""
    camera_intrinsics: CameraIntrinsics
    yolo_confidence_threshold: float
    slam_min_matches: int
    slam_recovery_attempts: int
    zone_confirmation_frames: int
    performance_target_fps: float
```

### Storage Schema

```python
# Zone storage format (JSON)
{
    "zones": [
        {
            "zone_id": "zone_001",
            "world_points": [[x1, y1, 0.0], [x2, y2, 0.0], ...],
            "created_timestamp": 1234567890.123,
            "name": "Conveyor Belt Area"
        }
    ],
    "camera_calibration": {
        "intrinsics": {...},
        "initial_pose": {...}
    }
}

# Event log format
{
    "timestamp": "2024-01-15T10:30:45.123Z",
    "event_type": "intrusion_detected",
    "person_id": 42,
    "zone_id": "zone_001",
    "world_position": [1.5, 2.3, 0.0],
    "confidence_frames": 5
}
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

<function_calls>
<invoke name="prework">
<parameter name="featureName">red-zone-monitoring

Based on the prework analysis, I'll now perform property reflection to eliminate redundancy:

**Property Reflection:**
- Properties 3.1, 3.2, 3.4 can be combined into a comprehensive coordinate scaling property
- Properties 4.1, 4.2, 4.5 can be combined into world coordinate conversion property  
- Properties 7.1, 7.2, 7.3 can be combined into transformation pipeline property
- Properties 8.1, 8.2, 8.4 can be combined into person position estimation property
- Properties 9.1, 9.3, 9.4 can be combined into intrusion detection property
- Properties 13.2, 13.3, 13.4 can be combined into component performance property

### Core System Properties

Property 1: **YOLO Detection Completeness**
*For any* video frame containing people, all detected persons should have confidence scores above the configured threshold and include complete bounding box, center point, and confidence data
**Validates: Requirements 1.1, 1.2**

Property 2: **Person Tracking Consistency**  
*For any* sequence of frames with detected people, track IDs should be maintained consistently across consecutive frames for the same individuals
**Validates: Requirements 1.3**

Property 3: **Coordinate Scaling Accuracy**
*For any* display frame size and processing frame size, coordinate conversions between display and processing frames should maintain mathematical precision using correct scaling factors (scale_x = original_width / display_width)
**Validates: Requirements 3.1, 3.2, 3.4, 3.5**

Property 4: **World Coordinate Conversion**
*For any* completed red zone polygon, all points should be converted from image coordinates to world coordinates with z=0 ground plane projection and stored exclusively in world coordinate format
**Validates: Requirements 4.1, 4.2, 4.5**

Property 5: **Zone Spatial Invariance**
*For any* defined red zone and camera pose change, the zone's world coordinates should remain unchanged while display projection updates correctly to the new camera view
**Validates: Requirements 4.3, 4.4**

Property 6: **SLAM Feature Extraction**
*For any* processed frame, the SLAM system should extract sufficient ORB features (minimum 500 keypoints) and apply KNN matching with Lowe ratio test when matching between frames
**Validates: Requirements 5.1, 5.2**

Property 7: **SLAM Recovery Behavior**
*For any* tracking failure scenario, the SLAM system should attempt recovery for up to 5 consecutive frames before reinitializing and logging the failure event
**Validates: Requirements 5.3, 5.4**

Property 8: **Transformation Pipeline Correctness**
*For any* coordinate transformation, the system should apply correct matrix multiplication order (point * extrinsic * intrinsic), use proper camera intrinsics, and maintain right-handed coordinate conventions
**Validates: Requirements 7.1, 7.2, 7.3, 7.4**

Property 9: **Person Position Estimation**
*For any* detected person, the system should compute bottom center of bounding box, project to ground plane (z=0), and convert to world coordinates using current camera pose
**Validates: Requirements 8.1, 8.2, 8.3, 8.4**

Property 10: **Intrusion Detection Completeness**
*For any* person with computed world position, the zone monitor should test against all red zones and manage alerts independently for each person with proper entry/exit state tracking
**Validates: Requirements 9.1, 9.3, 9.4**

Property 11: **Alert Timing and Confirmation**
*For any* person entering a red zone, the system should trigger visual alerts within 100ms and require position confirmation over 3 consecutive frames to minimize false positives
**Validates: Requirements 9.2, 9.5**

Property 12: **System Robustness**
*For any* component failure (SLAM tracking loss, insufficient matches, rapid motion, resolution changes), the system should handle gracefully without crashes and continue operating other components
**Validates: Requirements 10.1, 10.2, 10.3, 10.4, 10.5**

Property 13: **Debug Visualization Completeness**
*For any* debug mode activation, the system should display all requested overlays (keypoints, matches, trajectory, zones, pose axes) and allow independent toggling of overlay components
**Validates: Requirements 11.1, 11.2, 11.3, 11.4, 11.5**

Property 14: **Component Independence**
*For any* system operation, YOLO detection should work independently of SLAM, coordinate transformations should use unified interfaces, and zone monitoring should access world coordinates without direct camera dependencies
**Validates: Requirements 12.1, 12.2, 12.3, 12.4**

Property 15: **Performance Requirements**
*For any* normal operating conditions, the system should process frames at minimum 15 FPS with component-specific timing constraints (SLAM <50ms, YOLO <30ms, zone monitoring <10ms, UI response <100ms)
**Validates: Requirements 13.1, 13.2, 13.3, 13.4, 13.5**

Property 16: **Configuration Management**
*For any* system configuration (camera intrinsics, SLAM parameters, YOLO thresholds, pose initialization), the system should accept, apply, and persist configuration changes correctly
**Validates: Requirements 14.1, 14.2, 14.3, 14.4, 14.5**

Property 17: **Data Persistence and Logging**
*For any* red zone creation, intrusion event, or system error, the system should immediately save/log complete information with proper timestamps and maintain log rotation to prevent excessive disk usage
**Validates: Requirements 15.1, 15.2, 15.3, 15.4, 15.5**

Property 18: **Zone Drawing Interface**
*For any* user interaction during zone drawing, the system should capture clicks accurately, show real-time preview, store completed polygons persistently, and support multiple independent zones
**Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5**

Property 19: **Zone Storage and Loading**
*For any* system startup, previously defined red zones should be loaded automatically and remain available for monitoring and display
**Validates: Requirements 15.4**

Property 20: **Performance Monitoring**
*For any* frame processing operation, the system should maintain target frame rates and component timing requirements suitable for real-time industrial monitoring
**Validates: Requirements 1.5, 8.5**

## Error Handling

### SLAM Tracking Failures
- **Insufficient Feature Matches**: Log event, attempt recovery for 5 frames, then reinitialize
- **Rapid Camera Motion**: Pause pose updates until motion stabilizes below threshold
- **Complete Tracking Loss**: Display warning, continue person detection, attempt reinitialization

### Coordinate Transformation Errors
- **Invalid Camera Pose**: Use last known good pose, log warning
- **Matrix Singularity**: Validate matrices before operations, report invalid transformations
- **Out-of-Bounds Projections**: Clamp to valid image boundaries, log occurrence

### Detection and Tracking Errors
- **YOLO Inference Failure**: Log error, skip frame, continue with next frame
- **Track Loss**: Maintain track for 5 frames before deletion, attempt re-association
- **Memory Allocation Errors**: Graceful degradation, reduce processing quality if needed

### UI and Storage Errors
- **File I/O Failures**: Retry operations, fallback to memory-only mode, notify user
- **Configuration Errors**: Use default values, log invalid parameters
- **Display Rendering Errors**: Skip problematic overlays, maintain core functionality

## Testing Strategy

### Dual Testing Approach

The Red Zone Monitoring System requires both **unit testing** and **property-based testing** for comprehensive validation:

**Unit Tests** focus on:
- Specific coordinate transformation examples with known inputs/outputs
- Edge cases like empty frames, single-person scenarios, boundary conditions
- Integration points between YOLO, SLAM, and coordinate systems
- Error conditions and recovery mechanisms
- Configuration loading and validation

**Property-Based Tests** focus on:
- Universal properties that hold across all valid inputs
- Coordinate transformation accuracy across random frame sizes and poses
- SLAM robustness across various feature distributions and camera motions
- Zone detection correctness across random polygon shapes and person positions
- Performance characteristics across different system loads

### Property-Based Testing Configuration

**Framework**: Use **Hypothesis** (Python) for property-based testing with minimum 100 iterations per test

**Test Tagging**: Each property test must reference its design document property:
```python
# Feature: red-zone-monitoring, Property 3: Coordinate Scaling Accuracy
def test_coordinate_scaling_accuracy(display_size, processing_size, click_coords):
    # Test implementation
```

**Key Property Test Categories**:

1. **Coordinate Transformation Properties**
   - Round-trip accuracy: display → processing → world → camera → image
   - Scaling factor correctness across random frame size ratios
   - Sub-pixel precision maintenance

2. **SLAM Robustness Properties**
   - Feature extraction consistency across lighting and texture variations
   - Recovery behavior under simulated tracking failures
   - Pose estimation stability with controlled camera motions

3. **Zone Management Properties**
   - Polygon containment testing with random shapes and points
   - World coordinate persistence across camera pose changes
   - Multi-zone independence verification

4. **Performance Properties**
   - Frame processing timing across various input complexities
   - Memory usage stability during extended operation
   - Real-time constraint maintenance under load

### Integration Testing

**End-to-End Scenarios**:
- Complete workflow: camera setup → zone drawing → person detection → intrusion alerts
- System recovery from various failure modes
- Configuration changes during operation
- Multi-camera setup validation (if applicable)

**Performance Testing**:
- Sustained operation at target frame rates
- Memory leak detection during extended runs
- CPU/GPU utilization optimization
- Real-world factory environment simulation

### Test Data and Environments

**Synthetic Test Data**:
- Generated video sequences with known ground truth
- Controlled lighting and motion scenarios
- Synthetic person trajectories for intrusion testing

**Real-World Validation**:
- Factory floor recordings with safety zone scenarios
- Various camera angles and mounting positions
- Different lighting conditions and environmental factors

This comprehensive testing strategy ensures the system meets enterprise-grade reliability requirements for industrial safety monitoring applications.