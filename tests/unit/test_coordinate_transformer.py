"""
Unit tests for the CoordinateTransformer class.

Tests coordinate transformation accuracy, matrix validation, and error handling
for display-to-processing scaling, image-to-world projection, and world-to-image
projection methods.
"""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from rzms.core.coordinate_transformer import CoordinateTransformer
from rzms.core.data_models import CameraIntrinsics, CameraPose


class TestCoordinateTransformer:
    """Test suite for CoordinateTransformer class."""
    
    @pytest.fixture
    def camera_intrinsics(self):
        """Create test camera intrinsics."""
        return CameraIntrinsics(
            fx=800.0,
            fy=800.0,
            cx=320.0,
            cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
    
    @pytest.fixture
    def camera_pose(self):
        """Create test camera pose with camera looking down at ground plane."""
        # Camera at height 2m, looking down at ground plane
        return CameraPose(
            rotation_matrix=np.eye(3),  # No rotation
            translation_vector=np.array([[0], [0], [2]]),  # 2m above ground
            timestamp=0.0
        )
    
    @pytest.fixture
    def transformer(self, camera_intrinsics):
        """Create CoordinateTransformer instance."""
        return CoordinateTransformer(camera_intrinsics)
    
    def test_initialization(self, camera_intrinsics):
        """Test CoordinateTransformer initialization."""
        transformer = CoordinateTransformer(camera_intrinsics)
        
        assert transformer.intrinsics == camera_intrinsics
        assert transformer.display_scale_x == 1.0
        assert transformer.display_scale_y == 1.0
        
        # Check camera matrix is correctly computed
        expected_matrix = np.array([
            [800.0, 0, 320.0],
            [0, 800.0, 240.0],
            [0, 0, 1]
        ])
        np.testing.assert_array_equal(transformer._camera_matrix, expected_matrix)
    
    def test_set_display_scale(self, transformer):
        """Test display scale factor calculation."""
        # Test normal scaling
        transformer.set_display_scale((1920, 1080), (960, 540))
        assert transformer.display_scale_x == 2.0
        assert transformer.display_scale_y == 2.0
        
        # Test different aspect ratio
        transformer.set_display_scale((1920, 1080), (640, 480))
        assert transformer.display_scale_x == 3.0
        assert transformer.display_scale_y == 2.25
        
        # Test invalid sizes
        with pytest.raises(ValueError, match="Display size must be positive"):
            transformer.set_display_scale((1920, 1080), (0, 540))
        
        with pytest.raises(ValueError, match="Original size must be positive"):
            transformer.set_display_scale((-1920, 1080), (960, 540))
    
    def test_display_to_processing_coords(self, transformer):
        """Test display to processing coordinate conversion."""
        # Set up scaling
        transformer.set_display_scale((1920, 1080), (960, 540))
        
        # Test coordinate conversion
        proc_x, proc_y = transformer.display_to_processing_coords(100.0, 50.0)
        assert proc_x == 200.0  # 100 * 2.0
        assert proc_y == 100.0  # 50 * 2.0
        
        # Test sub-pixel accuracy
        proc_x, proc_y = transformer.display_to_processing_coords(100.5, 50.25)
        assert proc_x == 201.0  # 100.5 * 2.0
        assert proc_y == 100.5  # 50.25 * 2.0
    
    def test_processing_to_display_coords(self, transformer):
        """Test processing to display coordinate conversion."""
        # Set up scaling
        transformer.set_display_scale((1920, 1080), (960, 540))
        
        # Test coordinate conversion
        disp_x, disp_y = transformer.processing_to_display_coords(200.0, 100.0)
        assert disp_x == 100.0  # 200 / 2.0
        assert disp_y == 50.0   # 100 / 2.0
        
        # Test round-trip accuracy
        original_x, original_y = 123.45, 67.89
        proc_x, proc_y = transformer.display_to_processing_coords(original_x, original_y)
        back_x, back_y = transformer.processing_to_display_coords(proc_x, proc_y)
        
        assert abs(back_x - original_x) < 1e-10
        assert abs(back_y - original_y) < 1e-10
    
    def test_validate_transformation_matrices_valid(self, transformer, camera_pose):
        """Test matrix validation with valid matrices."""
        assert transformer.validate_transformation_matrices(camera_pose) is True
    
    def test_validate_transformation_matrices_invalid_rotation(self, transformer):
        """Test matrix validation with invalid rotation matrix."""
        # Non-orthogonal matrix
        invalid_pose = CameraPose(
            rotation_matrix=np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]]),
            translation_vector=np.zeros((3, 1))
        )
        assert transformer.validate_transformation_matrices(invalid_pose) is False
        
        # Wrong determinant (reflection matrix)
        reflection_matrix = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
        invalid_pose = CameraPose(
            rotation_matrix=reflection_matrix,
            translation_vector=np.zeros((3, 1))
        )
        assert transformer.validate_transformation_matrices(invalid_pose) is False
    
    def test_validate_transformation_matrices_invalid_dimensions(self, transformer):
        """Test matrix validation with wrong dimensions."""
        # Create invalid poses by bypassing CameraPose validation
        # Wrong rotation matrix size
        invalid_pose = object.__new__(CameraPose)
        invalid_pose.rotation_matrix = np.eye(2)  # 2x2 instead of 3x3
        invalid_pose.translation_vector = np.zeros((3, 1))
        invalid_pose.timestamp = 0.0
        assert transformer.validate_transformation_matrices(invalid_pose) is False
        
        # Wrong translation vector size
        invalid_pose = object.__new__(CameraPose)
        invalid_pose.rotation_matrix = np.eye(3)
        invalid_pose.translation_vector = np.zeros((2, 1))  # 2x1 instead of 3x1
        invalid_pose.timestamp = 0.0
        assert transformer.validate_transformation_matrices(invalid_pose) is False
    
    def test_world_to_image_coords_identity_pose(self, transformer, camera_pose):
        """Test world to image projection with camera above ground plane."""
        # Point on ground plane in front of camera
        world_point = (1.0, 2.0, 0.0)
        
        # Camera is at (0, 0, 2) looking down
        # In camera coordinates: point = (1.0, 2.0, -2.0) (z is negative, in front)
        # Expected image coordinates using camera matrix
        expected_x = 800.0 * (1.0 / 2.0) + 320.0  # fx * (x/z) + cx = 800 * 0.5 + 320 = 720
        expected_y = 800.0 * (2.0 / 2.0) + 240.0  # fy * (y/z) + cy = 800 * 1.0 + 240 = 1040
        
        img_x, img_y = transformer.world_to_image_coords(world_point, camera_pose)
        
        assert abs(img_x - expected_x) < 1e-6
        assert abs(img_y - expected_y) < 1e-6
    
    def test_world_to_image_coords_behind_camera(self, transformer):
        """Test world to image projection with point behind camera."""
        # Camera at origin looking forward (positive z)
        identity_pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1))
        )
        
        # Point behind camera (negative z in camera coordinates)
        world_point = (0.0, 0.0, -1.0)
        
        img_x, img_y = transformer.world_to_image_coords(world_point, identity_pose)
        
        # Should return invalid coordinates
        assert img_x == -1.0
        assert img_y == -1.0
    
    def test_image_to_world_coords_ground_plane(self, transformer, camera_pose):
        """Test image to world projection on ground plane."""
        # Image center should project to point on ground directly below camera
        image_point = (320.0, 240.0)  # Principal point
        
        world_x, world_y, world_z = transformer.image_to_world_coords(
            image_point, camera_pose, z_plane=0.0
        )
        
        # With camera at (0, 0, 2) and principal point, should project to (0, 0, 0)
        assert abs(world_x) < 1e-6
        assert abs(world_y) < 1e-6
        assert abs(world_z) < 1e-6
    
    def test_image_to_world_coords_parallel_ray(self, transformer):
        """Test image to world projection with ray parallel to z-plane."""
        # Create pose where camera is looking parallel to ground
        rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # 90° pitch
        pose = CameraPose(
            rotation_matrix=rotation,
            translation_vector=np.array([[0], [0], [1]])  # 1m above ground
        )
        
        # Ray from principal point will be parallel to ground plane
        with pytest.raises(ValueError, match="Ray is parallel to z-plane"):
            transformer.image_to_world_coords((320.0, 240.0), pose, z_plane=0.0)
    
    def test_round_trip_coordinate_conversion(self, transformer, camera_pose):
        """Test round-trip accuracy: world -> image -> world."""
        original_world_point = (2.0, 3.0, 0.0)
        
        # Project to image
        img_x, img_y = transformer.world_to_image_coords(original_world_point, camera_pose)
        
        # Project back to world
        recovered_world = transformer.image_to_world_coords(
            (img_x, img_y), camera_pose, z_plane=0.0
        )
        
        # Should recover original point (within numerical precision)
        assert abs(recovered_world[0] - original_world_point[0]) < 1e-10
        assert abs(recovered_world[1] - original_world_point[1]) < 1e-10
        assert abs(recovered_world[2] - original_world_point[2]) < 1e-10
    
    def test_invalid_camera_pose_handling(self, transformer):
        """Test handling of invalid camera poses."""
        # Singular camera matrix (zero focal length)
        bad_intrinsics = CameraIntrinsics(
            fx=0.0, fy=800.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        bad_transformer = CoordinateTransformer(bad_intrinsics)
        
        pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1))
        )
        
        # Should fail validation
        assert bad_transformer.validate_transformation_matrices(pose) is False
        
        # Should raise error on coordinate conversion
        with pytest.raises(ValueError, match="Invalid camera pose matrices"):
            bad_transformer.world_to_image_coords((1.0, 1.0, 0.0), pose)
    
    def test_update_camera_intrinsics(self, transformer):
        """Test updating camera intrinsics."""
        new_intrinsics = CameraIntrinsics(
            fx=1000.0, fy=1000.0, cx=400.0, cy=300.0,
            distortion_coeffs=np.zeros(5)
        )
        
        transformer.update_camera_intrinsics(new_intrinsics)
        
        assert transformer.intrinsics == new_intrinsics
        
        expected_matrix = np.array([
            [1000.0, 0, 400.0],
            [0, 1000.0, 300.0],
            [0, 0, 1]
        ])
        np.testing.assert_array_equal(transformer._camera_matrix, expected_matrix)
    
    def test_get_camera_matrix(self, transformer):
        """Test getting camera matrix copy."""
        matrix = transformer.get_camera_matrix()
        
        # Should be a copy, not reference
        assert matrix is not transformer._camera_matrix
        np.testing.assert_array_equal(matrix, transformer._camera_matrix)
        
        # Modifying returned matrix shouldn't affect internal matrix
        matrix[0, 0] = 999.0
        assert transformer._camera_matrix[0, 0] == 800.0
    
    def test_boundary_conditions_image_edges(self, transformer, camera_pose):
        """Test coordinate transformations at image boundaries."""
        # Test corners of image frame
        corners = [
            (0.0, 0.0),      # Top-left
            (640.0, 0.0),    # Top-right  
            (0.0, 480.0),    # Bottom-left
            (640.0, 480.0)   # Bottom-right
        ]
        
        for corner in corners:
            # Should not raise exceptions for valid image coordinates
            world_coords = transformer.image_to_world_coords(corner, camera_pose, z_plane=0.0)
            assert len(world_coords) == 3
            assert world_coords[2] == 0.0  # Should be on ground plane
            
            # Round-trip should maintain reasonable accuracy
            recovered_img = transformer.world_to_image_coords(world_coords, camera_pose)
            assert abs(recovered_img[0] - corner[0]) < 1e-6
            assert abs(recovered_img[1] - corner[1]) < 1e-6
    
    def test_out_of_bounds_projections(self, transformer, camera_pose):
        """Test handling of out-of-bounds projections."""
        # Test negative image coordinates
        negative_coords = (-100.0, -50.0)
        world_coords = transformer.image_to_world_coords(negative_coords, camera_pose, z_plane=0.0)
        assert len(world_coords) == 3
        
        # Test very large image coordinates
        large_coords = (10000.0, 8000.0)
        world_coords = transformer.image_to_world_coords(large_coords, camera_pose, z_plane=0.0)
        assert len(world_coords) == 3
        
        # Test world points that project outside image bounds
        far_world_point = (100.0, 100.0, 0.0)  # Very far from camera
        img_coords = transformer.world_to_image_coords(far_world_point, camera_pose)
        # Should still return coordinates (may be outside image bounds)
        assert isinstance(img_coords[0], float)
        assert isinstance(img_coords[1], float)
    
    def test_sub_pixel_accuracy_maintenance(self, transformer):
        """Test sub-pixel accuracy in coordinate transformations."""
        # Set up fractional scaling factors
        transformer.set_display_scale((1920, 1080), (961, 541))  # Non-integer ratios
        
        # Test fractional display coordinates
        fractional_coords = [
            (100.5, 50.25),
            (123.456, 789.123),
            (0.1, 0.9),
            (999.999, 540.001)
        ]
        
        for disp_x, disp_y in fractional_coords:
            # Convert to processing coordinates
            proc_x, proc_y = transformer.display_to_processing_coords(disp_x, disp_y)
            
            # Convert back to display coordinates
            back_x, back_y = transformer.processing_to_display_coords(proc_x, proc_y)
            
            # Should maintain sub-pixel accuracy (within floating point precision)
            assert abs(back_x - disp_x) < 1e-12, f"Lost precision: {back_x} != {disp_x}"
            assert abs(back_y - disp_y) < 1e-12, f"Lost precision: {back_y} != {disp_y}"
    
    def test_invalid_matrix_conditions(self, transformer):
        """Test handling of various invalid matrix conditions."""
        # Test singular camera matrix (determinant = 0)
        singular_intrinsics = CameraIntrinsics(
            fx=800.0, fy=800.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        # Manually create singular matrix by setting it directly
        singular_transformer = CoordinateTransformer(singular_intrinsics)
        singular_transformer._camera_matrix = np.array([
            [800.0, 0, 320.0],
            [0, 800.0, 240.0], 
            [0, 0, 0]  # Singular row
        ])
        
        pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1))
        )
        
        with pytest.raises(ValueError, match="Camera matrix is singular"):
            singular_transformer.image_to_world_coords((320.0, 240.0), pose)
    
    def test_extreme_camera_poses(self, transformer):
        """Test coordinate transformations with extreme camera poses."""
        # Test camera very close to ground plane
        close_pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.array([[0], [0], [0.01]])  # 1cm above ground
        )
        
        # Should still work but may have large world coordinates
        world_coords = transformer.image_to_world_coords((400.0, 300.0), close_pose, z_plane=0.0)
        assert len(world_coords) == 3
        assert world_coords[2] == 0.0
        
        # Test camera very far from ground plane
        far_pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.array([[0], [0], [1000]])  # 1km above ground
        )
        
        world_coords = transformer.image_to_world_coords((320.0, 240.0), far_pose, z_plane=0.0)
        assert len(world_coords) == 3
        assert world_coords[2] == 0.0
    
    def test_rotated_camera_poses(self, transformer):
        """Test coordinate transformations with rotated camera poses."""
        # Test 45-degree rotation around Y-axis
        angle = np.pi / 4  # 45 degrees
        rotation_y = np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)]
        ])
        
        rotated_pose = CameraPose(
            rotation_matrix=rotation_y,
            translation_vector=np.array([[0], [0], [2]])
        )
        
        # Test that transformations still work with rotated camera
        world_point = (1.0, 0.0, 0.0)
        img_coords = transformer.world_to_image_coords(world_point, rotated_pose)
        recovered = transformer.image_to_world_coords(img_coords, rotated_pose, z_plane=0.0)
        
        assert abs(recovered[0] - world_point[0]) < 1e-6
        assert abs(recovered[1] - world_point[1]) < 1e-6
        assert abs(recovered[2] - world_point[2]) < 1e-6
    
    def test_perspective_division_edge_cases(self, transformer):
        """Test edge cases in perspective division."""
        # Test point very close to camera plane (z ≈ 0)
        pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1))
        )
        
        # Point very close to camera center
        close_point = (0.0, 0.0, 0.001)  # Very small positive z
        img_coords = transformer.world_to_image_coords(close_point, pose)
        
        # Should produce very large image coordinates but not crash
        assert isinstance(img_coords[0], float)
        assert isinstance(img_coords[1], float)
        assert not np.isnan(img_coords[0])
        assert not np.isnan(img_coords[1])
    
    def test_numerical_stability_extreme_values(self, transformer, camera_pose):
        """Test numerical stability with extreme coordinate values."""
        # Test very small world coordinates
        tiny_point = (1e-10, 1e-10, 0.0)
        img_coords = transformer.world_to_image_coords(tiny_point, camera_pose)
        recovered = transformer.image_to_world_coords(img_coords, camera_pose, z_plane=0.0)
        
        # Should maintain reasonable accuracy even with tiny values
        assert abs(recovered[0] - tiny_point[0]) < 1e-8
        assert abs(recovered[1] - tiny_point[1]) < 1e-8
        
        # Test moderately large world coordinates (avoid overflow)
        large_point = (50.0, 50.0, 0.0)
        img_coords = transformer.world_to_image_coords(large_point, camera_pose)
        recovered = transformer.image_to_world_coords(img_coords, camera_pose, z_plane=0.0)
        
        assert abs(recovered[0] - large_point[0]) < 1e-6
        assert abs(recovered[1] - large_point[1]) < 1e-6
    
    def test_zero_focal_length_handling(self, transformer):
        """Test handling of zero or negative focal lengths."""
        # Test zero focal length
        zero_fx_intrinsics = CameraIntrinsics(
            fx=0.0, fy=800.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        
        pose = CameraPose(
            rotation_matrix=np.eye(3),
            translation_vector=np.zeros((3, 1))
        )
        
        # Should fail validation
        zero_transformer = CoordinateTransformer(zero_fx_intrinsics)
        assert zero_transformer.validate_transformation_matrices(pose) is False
        
        # Test negative focal length
        neg_fy_intrinsics = CameraIntrinsics(
            fx=800.0, fy=-800.0, cx=320.0, cy=240.0,
            distortion_coeffs=np.zeros(5)
        )
        
        neg_transformer = CoordinateTransformer(neg_fy_intrinsics)
        assert neg_transformer.validate_transformation_matrices(pose) is False
    
    def test_display_scaling_edge_cases(self, transformer):
        """Test edge cases in display scaling."""
        # Test very small display size
        transformer.set_display_scale((1920, 1080), (1, 1))
        assert transformer.display_scale_x == 1920.0
        assert transformer.display_scale_y == 1080.0
        
        # Test very large display size
        transformer.set_display_scale((100, 100), (10000, 8000))
        assert transformer.display_scale_x == 0.01
        assert transformer.display_scale_y == 0.0125
        
        # Test equal sizes (no scaling)
        transformer.set_display_scale((640, 480), (640, 480))
        assert transformer.display_scale_x == 1.0
        assert transformer.display_scale_y == 1.0
        
        # Test coordinates at scaling boundaries
        proc_x, proc_y = transformer.display_to_processing_coords(0.0, 0.0)
        assert proc_x == 0.0
        assert proc_y == 0.0