"""
Pytest configuration and shared fixtures for RZMS tests.
"""

import pytest
import numpy as np
from typing import Tuple

from rzms.core.data_models import (
    CameraIntrinsics, SystemConfiguration, CameraPose, Detection
)


@pytest.fixture
def default_camera_intrinsics() -> CameraIntrinsics:
    """Default camera intrinsics for testing."""
    return CameraIntrinsics(
        fx=800.0,
        fy=800.0,
        cx=320.0,
        cy=240.0,
        distortion_coeffs=np.zeros(5)
    )


@pytest.fixture
def default_system_config(default_camera_intrinsics) -> SystemConfiguration:
    """Default system configuration for testing."""
    return SystemConfiguration(
        camera_intrinsics=default_camera_intrinsics,
        yolo_confidence_threshold=0.5,
        slam_min_matches=50,
        slam_recovery_attempts=5,
        zone_confirmation_frames=3,
        performance_target_fps=15.0,
        debug_enabled=True,
        log_level="DEBUG"
    )


@pytest.fixture
def sample_camera_pose() -> CameraPose:
    """Sample camera pose for testing."""
    return CameraPose(
        rotation_matrix=np.eye(3),
        translation_vector=np.array([[0.0], [0.0], [1.0]])
    )


@pytest.fixture
def sample_detection() -> Detection:
    """Sample person detection for testing."""
    return Detection(
        bbox=(100, 100, 50, 100),  # x, y, w, h
        confidence=0.85
    )


@pytest.fixture
def test_frame() -> np.ndarray:
    """Sample test frame."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def frame_sizes() -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Sample frame sizes for coordinate scaling tests."""
    processing_size = (640, 480)
    display_size = (320, 240)
    return processing_size, display_size