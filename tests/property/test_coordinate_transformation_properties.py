"""
Property-based tests for coordinate transformation accuracy.

This module implements property-based tests using Hypothesis to validate
coordinate transformation accuracy across random inputs. Tests verify
universal properties that hold for all valid coordinate transformations.

Property 3: Coordinate Scaling Accuracy
Property 8: Transformation Pipeline Correctness

Validates: Requirements 3.1, 3.2, 3.4, 3.5, 7.1, 7.2, 7.3, 7.4
"""

import pytest
import numpy as np
from hypothesis import given, strategies as st, assume, settings
from hypothesis.extra.numpy import arrays
from typing import Tuple

from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics, CameraPose


# Hypothesis strategies for generating test data
@st.composite
def camera_intrinsics_strategy(draw):
    """Generate valid camera intrinsics."""
    # Focal lengths should be positive and reasonable (100-2000 pixels)
    fx = draw(st.floats(min_value=100.0, max_value=2000.0))
    fy = draw(st.floats(min_value=100.0, max_value=2000.0))
    
    # Principal point should be reasonable (within typical image bounds)
    cx = draw(st.floats(min_value=50.0, max_value=1000.0))
    cy = draw(st.floats(min_value=50.0, max_value=1000.0))
    
    return CameraIntrinsics(
        fx=fx, fy=fy, cx=cx, cy=cy,
        distortion_coeffs=np.zeros(5)
    )


@st.composite
def frame_sizes_strategy(draw):
    """Generate valid frame size pairs for scaling tests."""
    # Original (processing) frame size
    orig_width = draw(st.integers(min_value=320, max_value=1920))
    orig_height = draw(st.integers(min_value=240, max_value=1080))
    
    # Display frame size (can be smaller or larger)
    disp_width = draw(st.integers(min_value=160, max_value=1920))
    disp_height = draw(st.integers(min_value=120, max_value=1080))
    
    return (orig_width, orig_height), (disp_width, disp_height)


@st.composite
def display_coordinates_strategy(draw, max_width=1920, max_height=1080):
    """Generate valid display coordinates."""
    x = draw(st.floats(min_value=0.0, max_value=float(max_width)))
    y = draw(st.floats(min_value=0.0, max_value=float(max_height)))
    return x, y


@st.composite
def rotation_matrix_strategy(draw):
    """Generate valid 3x3 rotation matrices."""
    # Generate random rotation angles
    roll = draw(st.floats(min_value=-np.pi, max_value=np.pi))
    pitch = draw(st.floats(min_value=-np.pi/2, max_value=np.pi/2))
    yaw = draw(st.floats(min_value=-np.pi, max_value=np.pi))
    
    # Create rotation matrix from Euler angles (ZYX convention)
    cos_r, sin_r = np.cos(roll), np.sin(roll)
    cos_p, sin_p = np.cos(pitch), np.sin(pitch)
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    
    # Rotation matrix = Rz(yaw) * Ry(pitch) * Rx(roll)
    R = np.array([
        [cos_y*cos_p, cos_y*sin_p*sin_r - sin_y*cos_r, cos_y*sin_p*cos_r + sin_y*sin_r],
        [sin_y*cos_p, sin_y*sin_p*sin_r + cos_y*cos_r, sin_y*sin_p*cos_r - cos_y*sin_r],
        [-sin_p, cos_p*sin_r, cos_p*cos_r]
    ])
    
    return R


@st.composite
def camera_pose_strategy(draw):
    """Generate valid camera poses."""
    rotation = draw(rotation_matrix_strategy())
    
    # Translation vector (camera position in world coordinates)
    tx = draw(st.floats(min_value=-10.0, max_value=10.0))
    ty = draw(st.floats(min_value=-10.0, max_value=10.0))
    tz = draw(st.floats(min_value=0.5, max_value=5.0))  # Camera above ground
    
    translation = np.array([[tx], [ty], [tz]])
    
    return CameraPose(
        rotation_matrix=rotation,
        translation_vector=translation,
        timestamp=0.0
    )


@st.composite
def world_point_strategy(draw):
    """Generate world points on ground plane."""
    x = draw(st.floats(min_value=-20.0, max_value=20.0))
    y = draw(st.floats(min_value=-20.0, max_value=20.0))
    z = 0.0  # Ground plane
    return x, y, z


class TestCoordinateTransformationProperties:
    """Property-based tests for coordinate transformation accuracy."""
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        frame_sizes=frame_sizes_strategy(),
        coords=display_coordinates_strategy()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_3_coordinate_scaling_accuracy(self, intrinsics, frame_sizes, coords):
        """
        **Validates: Requirements 3.1, 3.2, 3.4, 3.5**
        
        Property 3: Coordinate Scaling Accuracy
        For any display frame size and processing frame size, coordinate conversions 
        between display and processing frames should maintain mathematical precision 
        using correct scaling factors (scale_x = original_width / display_width).
        """
        transformer = CoordinateTransformer(intrinsics)
        (orig_width, orig_height), (disp_width, disp_height) = frame_sizes
        disp_x, disp_y = coords
        
        # Ensure coordinates are within display bounds
        assume(disp_x <= disp_width and disp_y <= disp_height)
        
        # Set display scaling
        transformer.set_display_scale((orig_width, orig_height), (disp_width, disp_height))
        
        # Property 1: Scaling factors should be computed correctly
        expected_scale_x = orig_width / disp_width
        expected_scale_y = orig_height / disp_height
        
        assert abs(transformer.display_scale_x - expected_scale_x) < 1e-10
        assert abs(transformer.display_scale_y - expected_scale_y) < 1e-10
        
        # Property 2: Forward transformation should apply scaling correctly
        proc_x, proc_y = transformer.display_to_processing_coords(disp_x, disp_y)
        
        expected_proc_x = disp_x * expected_scale_x
        expected_proc_y = disp_y * expected_scale_y
        
        assert abs(proc_x - expected_proc_x) < 1e-10
        assert abs(proc_y - expected_proc_y) < 1e-10
        
        # Property 3: Round-trip conversion should maintain precision
        back_disp_x, back_disp_y = transformer.processing_to_display_coords(proc_x, proc_y)
        
        assert abs(back_disp_x - disp_x) < 1e-10
        assert abs(back_disp_y - disp_y) < 1e-10
        
        # Property 4: Sub-pixel accuracy should be maintained
        # Test with fractional coordinates
        frac_x, frac_y = disp_x + 0.123456789, disp_y + 0.987654321
        if frac_x <= disp_width and frac_y <= disp_height:
            proc_frac_x, proc_frac_y = transformer.display_to_processing_coords(frac_x, frac_y)
            back_frac_x, back_frac_y = transformer.processing_to_display_coords(proc_frac_x, proc_frac_y)
            
            assert abs(back_frac_x - frac_x) < 1e-10
            assert abs(back_frac_y - frac_y) < 1e-10
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        pose=camera_pose_strategy(),
        world_point=world_point_strategy()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_8_transformation_pipeline_correctness(self, intrinsics, pose, world_point):
        """
        **Validates: Requirements 7.1, 7.2, 7.3, 7.4**
        
        Property 8: Transformation Pipeline Correctness
        For any coordinate transformation, the system should apply correct matrix 
        multiplication order (point * extrinsic * intrinsic), use proper camera 
        intrinsics, and maintain right-handed coordinate conventions.
        """
        transformer = CoordinateTransformer(intrinsics)
        
        # Ensure the camera pose is valid
        assume(transformer.validate_transformation_matrices(pose))
        
        # Property 1: Matrix validation should pass for valid poses
        assert transformer.validate_transformation_matrices(pose) is True
        
        # Property 2: Rotation matrix should be orthogonal with determinant = 1
        R = pose.rotation_matrix
        identity_check = R @ R.T
        assert np.allclose(identity_check, np.eye(3), atol=1e-6)
        assert abs(np.linalg.det(R) - 1.0) < 1e-6
        
        # Property 3: Forward transformation (world -> image) should follow correct order
        try:
            img_x, img_y = transformer.world_to_image_coords(world_point, pose)
            
            # If projection is valid (not behind camera), verify mathematical correctness
            if img_x != -1.0 and img_y != -1.0:
                # Manually compute expected result using correct matrix order
                world_homogeneous = np.array([[world_point[0]], [world_point[1]], [world_point[2]], [1.0]])
                
                # Extrinsic transformation: [R|t]
                extrinsic = np.hstack([pose.rotation_matrix, pose.translation_vector])
                camera_coords = extrinsic @ world_homogeneous
                
                # Skip if point is behind camera
                assume(camera_coords[2, 0] > 0)
                
                # Intrinsic transformation
                camera_matrix = transformer.get_camera_matrix()
                image_homogeneous = camera_matrix @ camera_coords
                
                # Perspective division
                expected_x = image_homogeneous[0, 0] / image_homogeneous[2, 0]
                expected_y = image_homogeneous[1, 0] / image_homogeneous[2, 0]
                
                assert abs(img_x - expected_x) < 1e-6
                assert abs(img_y - expected_y) < 1e-6
                
        except ValueError as e:
            # Handle expected errors (e.g., point behind camera, singular matrices)
            assert "behind camera" in str(e) or "singular" in str(e) or "Invalid" in str(e)
        
        # Property 4: Camera intrinsics should be applied correctly
        K = transformer.get_camera_matrix()
        expected_K = np.array([
            [intrinsics.fx, 0, intrinsics.cx],
            [0, intrinsics.fy, intrinsics.cy],
            [0, 0, 1]
        ])
        np.testing.assert_array_equal(K, expected_K)
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        pose=camera_pose_strategy(),
        world_point=world_point_strategy()
    )
    @settings(max_examples=100, deadline=None)
    def test_round_trip_transformation_accuracy(self, intrinsics, pose, world_point):
        """
        **Validates: Requirements 7.1, 7.2, 7.3, 7.4**
        
        Property: Round-trip transformation accuracy
        For any valid world point and camera pose, the transformation 
        world -> image -> world should recover the original point with 
        high precision (within numerical tolerance).
        """
        transformer = CoordinateTransformer(intrinsics)
        
        # Ensure valid camera pose
        assume(transformer.validate_transformation_matrices(pose))
        
        try:
            # Forward transformation: world -> image
            img_x, img_y = transformer.world_to_image_coords(world_point, pose)
            
            # Skip if point is behind camera or projection failed
            assume(img_x != -1.0 and img_y != -1.0)
            assume(not np.isnan(img_x) and not np.isnan(img_y))
            assume(not np.isinf(img_x) and not np.isinf(img_y))
            
            # Backward transformation: image -> world
            recovered_world = transformer.image_to_world_coords(
                (img_x, img_y), pose, z_plane=0.0
            )
            
            # Property: Should recover original world point with high precision
            assert abs(recovered_world[0] - world_point[0]) < 1e-6
            assert abs(recovered_world[1] - world_point[1]) < 1e-6
            assert abs(recovered_world[2] - world_point[2]) < 1e-6
            
        except ValueError as e:
            # Handle expected mathematical errors
            expected_errors = [
                "behind camera", "parallel to z-plane", "singular", 
                "Invalid", "division by zero"
            ]
            assert any(err in str(e) for err in expected_errors)
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        frame_sizes=frame_sizes_strategy()
    )
    @settings(max_examples=50, deadline=None)
    def test_scaling_factor_mathematical_properties(self, intrinsics, frame_sizes):
        """
        **Validates: Requirements 3.1, 3.2**
        
        Property: Scaling factor mathematical properties
        Scaling factors should satisfy mathematical relationships and 
        maintain consistency across different coordinate ranges.
        """
        transformer = CoordinateTransformer(intrinsics)
        (orig_width, orig_height), (disp_width, disp_height) = frame_sizes
        
        transformer.set_display_scale((orig_width, orig_height), (disp_width, disp_height))
        
        # Property 1: Scaling factors should be positive
        assert transformer.display_scale_x > 0
        assert transformer.display_scale_y > 0
        
        # Property 2: Scaling factors should equal expected ratios
        expected_x = orig_width / disp_width
        expected_y = orig_height / disp_height
        
        assert abs(transformer.display_scale_x - expected_x) < 1e-15
        assert abs(transformer.display_scale_y - expected_y) < 1e-15
        
        # Property 3: Inverse scaling should work correctly
        test_coords = [(0.0, 0.0), (100.5, 200.7), (disp_width-1, disp_height-1)]
        
        for disp_x, disp_y in test_coords:
            if disp_x < disp_width and disp_y < disp_height:
                proc_x, proc_y = transformer.display_to_processing_coords(disp_x, disp_y)
                back_x, back_y = transformer.processing_to_display_coords(proc_x, proc_y)
                
                assert abs(back_x - disp_x) < 1e-12
                assert abs(back_y - disp_y) < 1e-12
    
    @given(
        intrinsics=camera_intrinsics_strategy(),
        pose=camera_pose_strategy()
    )
    @settings(max_examples=50, deadline=None)
    def test_matrix_validation_properties(self, intrinsics, pose):
        """
        **Validates: Requirements 7.4**
        
        Property: Matrix validation properties
        The validation system should correctly identify valid and invalid 
        transformation matrices according to mathematical constraints.
        """
        transformer = CoordinateTransformer(intrinsics)
        
        # Property 1: Valid poses should pass validation
        if transformer.validate_transformation_matrices(pose):
            R = pose.rotation_matrix
            
            # Should be orthogonal
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
            
            # Should have determinant = 1 (proper rotation)
            assert abs(np.linalg.det(R) - 1.0) < 1e-6
            
            # Translation should have correct shape
            assert pose.translation_vector.shape == (3, 1)
        
        # Property 2: Camera intrinsics should be reasonable
        assert intrinsics.fx > 0
        assert intrinsics.fy > 0
        # Principal point can be anywhere, but should be finite
        assert np.isfinite(intrinsics.cx)
        assert np.isfinite(intrinsics.cy)