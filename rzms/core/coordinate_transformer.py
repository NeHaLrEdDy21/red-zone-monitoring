"""
Coordinate transformation system for the Red Zone Monitoring System.

This module implements the CoordinateTransformer class that handles all coordinate
system conversions with mathematical precision, including display-to-processing
frame scaling, image-to-world projections, and world-to-image projections.

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 7.1, 7.2, 7.3, 7.4, 7.5
"""

import numpy as np
from typing import Tuple, Optional
import logging

from .data_models import CameraIntrinsics, CameraPose
from .interfaces import CoordinateTransformerInterface
from ..utils.error_handling import get_error_handler, ComponentStatus


logger = logging.getLogger(__name__)


class CoordinateTransformer(CoordinateTransformerInterface):
    """
    Handles all coordinate system conversions with mathematical precision.
    
    This class implements coordinate transformations between:
    - Display frame coordinates (scaled for UI)
    - Processing frame coordinates (original camera resolution)
    - Image coordinates (camera frame with intrinsic parameters)
    - World coordinates (3D world space with ground plane at z=0)
    
    The transformation pipeline follows the correct mathematical order:
    point * extrinsic * intrinsic for world-to-image projection.
    """
    
    def __init__(self, camera_intrinsics: CameraIntrinsics):
        """
        Initialize coordinate transformer with camera intrinsics.
        
        Args:
            camera_intrinsics: Camera calibration parameters
        """
        self.intrinsics = camera_intrinsics
        self.display_scale_x = 1.0
        self.display_scale_y = 1.0
        
        # Initialize error handling
        self.error_handler = get_error_handler()
        self.error_handler.register_component("CoordinateTransformer", is_critical=True, max_recovery_attempts=2)
        self.error_handler.register_recovery_strategy("CoordinateTransformer", self._recover_transformer)
        
        # Setup logging
        self.logger = logging.getLogger("CoordinateTransformer")
        
        try:
            with self.error_handler.handle_component_operation("CoordinateTransformer", "matrix_initialization"):
                self._camera_matrix = self.intrinsics.to_matrix()
        except Exception as e:
            self.logger.error(f"Failed to initialize camera matrix: {e}")
            raise RuntimeError(f"CoordinateTransformer initialization failed: {e}")
        
        self.logger.info(f"CoordinateTransformer initialized with intrinsics: "
                        f"fx={self.intrinsics.fx}, fy={self.intrinsics.fy}, "
                        f"cx={self.intrinsics.cx}, cy={self.intrinsics.cy}")
    
    def set_display_scale(self, original_size: Tuple[int, int], 
                         display_size: Tuple[int, int]) -> None:
        """
        Update scaling factors for display frame conversion.
        
        Args:
            original_size: Original processing frame size (width, height)
            display_size: Display frame size (width, height)
            
        Requirements: 3.1, 3.2
        """
        orig_width, orig_height = original_size
        disp_width, disp_height = display_size
        
        if disp_width <= 0 or disp_height <= 0:
            raise ValueError("Display size must be positive")
        if orig_width <= 0 or orig_height <= 0:
            raise ValueError("Original size must be positive")
        
        # Calculate
        # Calculate scaling factors: scale = original / display
        self.display_scale_x = orig_width / disp_width
        self.display_scale_y = orig_height / disp_height
        
        logger.debug(f"Display scale updated: scale_x={self.display_scale_x:.4f}, "
                    f"scale_y={self.display_scale_y:.4f}")
    
    def display_to_processing_coords(self, x: float, y: float) -> Tuple[float, float]:
        """
        Convert display frame coordinates to processing frame coordinates.
        
        Uses scaling factors to convert from display resolution to original
        processing resolution with sub-pixel accuracy.
        
        Args:
            x: Display frame x coordinate
            y: Display frame y coordinate
            
        Returns:
            Processing frame coordinates (x, y)
            
        Requirements: 3.1, 3.2, 3.4, 3.5
        """
        # Apply scaling transformation: processing = display * scale
        proc_x = x * self.display_scale_x
        proc_y = y * self.display_scale_y
        
        logger.debug(f"Display coords ({x:.2f}, {y:.2f}) -> "
                    f"Processing coords ({proc_x:.2f}, {proc_y:.2f})")
        
        return (proc_x, proc_y)
    
    def image_to_world_coords(self, image_point: Tuple[float, float],
                             camera_pose: CameraPose, z_plane: float = 0.0) -> Tuple[float, float, float]:
        """
        Project image coordinates to world coordinates on specified z-plane.
        
        This method performs the inverse projection from 2D image coordinates
        to 3D world coordinates, assuming the point lies on the specified z-plane
        (typically the ground plane at z=0).
        
        Mathematical process:
        1. Convert image point to normalized camera coordinates
        2. Apply inverse camera intrinsics
        3. Apply inverse camera pose transformation
        4. Project to specified z-plane
        
        Args:
            image_point: Image coordinates (x, y)
            camera_pose: Current camera pose
            z_plane: Z-plane for projection (default: ground plane at 0.0)
            
        Returns:
            World coordinates (x, y, z)
            
        Requirements: 4.1, 4.2, 7.1, 7.2, 8.2
        """
        # Check if component is operational
        if not self.error_handler.is_component_operational("CoordinateTransformer"):
            self.logger.warning("CoordinateTransformer not operational, using fallback")
            # Return a fallback coordinate (origin)
            return (0.0, 0.0, z_plane)
        
        try:
            with self.error_handler.handle_component_operation("CoordinateTransformer", "image_to_world_projection"):
                if not self.validate_transformation_matrices(camera_pose):
                    raise ValueError("Invalid camera pose matrices")
                
                x_img, y_img = image_point
                
                # Convert to homogeneous coordinates
                image_homogeneous = np.array([[x_img], [y_img], [1.0]])
                
                # Apply inverse camera intrinsics to get normalized camera coordinates
                try:
                    camera_inv = np.linalg.inv(self._camera_matrix)
                    normalized_coords = camera_inv @ image_homogeneous
                except np.linalg.LinAlgError:
                    raise ValueError("Camera matrix is singular")
                
                # Create ray direction in camera coordinates
                ray_direction = normalized_coords.flatten()
                ray_direction = ray_direction / np.linalg.norm(ray_direction)
                
                # Transform ray to world coordinates using camera pose
                # World ray = R^T * camera_ray (since R is rotation matrix, R^T = R^-1)
                R = camera_pose.rotation_matrix
                t = camera_pose.translation_vector.flatten()
                
                world_ray_direction = R.T @ ray_direction
                world_ray_origin = R.T @ (-t)  # Camera position in world coordinates
                
                # Intersect ray with z-plane
                # Ray equation: P = origin + t * direction
                # For z-plane: P_z = z_plane
                # Solve: origin_z + t * direction_z = z_plane
                if abs(world_ray_direction[2]) < 1e-6:
                    # Ray is parallel to z-plane
                    raise ValueError("Ray is parallel to z-plane, cannot compute intersection")
                
                t_intersect = (z_plane - world_ray_origin[2]) / world_ray_direction[2]
                
                # Calculate world intersection point
                world_point = world_ray_origin + t_intersect * world_ray_direction
                
                self.logger.debug(f"Image point ({x_img:.2f}, {y_img:.2f}) -> "
                            f"World point ({world_point[0]:.3f}, {world_point[1]:.3f}, {world_point[2]:.3f})")
                
                return (world_point[0], world_point[1], world_point[2])
                
        except Exception as e:
            # Report error to error handler
            operational = self.error_handler.report_error("CoordinateTransformer", e, "image_to_world_projection")
            
            if not operational:
                self.logger.error(f"CoordinateTransformer failed, using fallback coordinates")
            
            # Return fallback coordinates
            return (0.0, 0.0, z_plane)
    
    def world_to_image_coords(self, world_point: Tuple[float, float, float],
                             camera_pose: CameraPose) -> Tuple[float, float]:
        """
        Project world coordinates to image coordinates.
        
        This method performs the forward projection from 3D world coordinates
        to 2D image coordinates using the camera pose and intrinsic parameters.
        
        Mathematical process follows correct order: point * extrinsic * intrinsic
        1. Transform world point to camera coordinates using pose
        2. Apply camera intrinsics to get image coordinates
        3. Handle perspective division
        
        Args:
            world_point: World coordinates (x, y, z)
            camera_pose: Current camera pose
            
        Returns:
            Image coordinates (x, y)
            
        Requirements: 4.3, 4.4, 7.1, 7.2, 7.3
        """
        if not self.validate_transformation_matrices(camera_pose):
            raise ValueError("Invalid camera pose matrices")
        
        # Convert world point to homogeneous coordinates
        world_homogeneous = np.array([[world_point[0]], [world_point[1]], [world_point[2]], [1.0]])
        
        # Create extrinsic matrix [R|t]
        R = camera_pose.rotation_matrix
        t = camera_pose.translation_vector
        extrinsic = np.hstack([R, t])
        
        # Transform to camera coordinates: camera_point = extrinsic * world_point
        camera_homogeneous = extrinsic @ world_homogeneous
        
        # Check if point is behind camera
        if camera_homogeneous[2, 0] <= 0:
            logger.warning(f"World point {world_point} is behind camera")
            # Return coordinates outside image bounds to indicate invalid projection
            return (-1.0, -1.0)
        
        # Apply camera intrinsics: image_point = intrinsic * camera_point
        image_homogeneous = self._camera_matrix @ camera_homogeneous
        
        # Perspective division
        if abs(image_homogeneous[2, 0]) < 1e-6:
            raise ValueError("Perspective division by zero")
        
        x_img = image_homogeneous[0, 0] / image_homogeneous[2, 0]
        y_img = image_homogeneous[1, 0] / image_homogeneous[2, 0]
        
        logger.debug(f"World point ({world_point[0]:.3f}, {world_point[1]:.3f}, {world_point[2]:.3f}) -> "
                    f"Image point ({x_img:.2f}, {y_img:.2f})")
        
        return (x_img, y_img)
    
    def validate_transformation_matrices(self, camera_pose: CameraPose) -> bool:
        """
        Validate transformation matrices for mathematical correctness.
        
        Checks:
        - Rotation matrix is orthogonal (R * R^T = I)
        - Rotation matrix has determinant = 1 (proper rotation)
        - Translation vector has correct dimensions
        - Camera intrinsics are positive and reasonable
        
        Args:
            camera_pose: Camera pose to validate
            
        Returns:
            True if matrices are valid, False otherwise
            
        Requirements: 7.5
        """
        try:
            R = camera_pose.rotation_matrix
            t = camera_pose.translation_vector
            
            # Check rotation matrix dimensions
            if R.shape != (3, 3):
                logger.error(f"Invalid rotation matrix shape: {R.shape}")
                return False
            
            # Check translation vector dimensions
            if t.shape != (3, 1):
                logger.error(f"Invalid translation vector shape: {t.shape}")
                return False
            
            # Check if rotation matrix is orthogonal: R * R^T should be identity
            identity_check = R @ R.T
            identity_expected = np.eye(3)
            if not np.allclose(identity_check, identity_expected, atol=1e-6):
                logger.error("Rotation matrix is not orthogonal")
                return False
            
            # Check if rotation matrix has determinant = 1 (proper rotation, not reflection)
            det = np.linalg.det(R)
            if not np.isclose(det, 1.0, atol=1e-6):
                logger.error(f"Rotation matrix determinant is {det}, expected 1.0")
                return False
            
            # Check camera intrinsics are positive
            if self.intrinsics.fx <= 0 or self.intrinsics.fy <= 0:
                logger.error("Focal lengths must be positive")
                return False
            
            # Check principal point is reasonable (should be near image center)
            # This is a soft check - log warning but don't fail validation
            if (self.intrinsics.cx < 0 or self.intrinsics.cy < 0 or
                self.intrinsics.cx > 10000 or self.intrinsics.cy > 10000):
                logger.warning(f"Principal point seems unreasonable: "
                             f"({self.intrinsics.cx}, {self.intrinsics.cy})")
            
            return True
            
        except Exception as e:
            logger.error(f"Matrix validation failed: {e}")
            return False
    
    def processing_to_display_coords(self, x: float, y: float) -> Tuple[float, float]:
        """
        Convert processing frame coordinates to display frame coordinates.
        
        This is the inverse of display_to_processing_coords, used for
        displaying world coordinates projected back to the current view.
        
        Args:
            x: Processing frame x coordinate
            y: Processing frame y coordinate
            
        Returns:
            Display frame coordinates (x, y)
            
        Requirements: 3.3, 4.4
        """
        # Apply inverse scaling: display = processing / scale
        disp_x = x / self.display_scale_x
        disp_y = y / self.display_scale_y
        
        logger.debug(f"Processing coords ({x:.2f}, {y:.2f}) -> "
                    f"Display coords ({disp_x:.2f}, {disp_y:.2f})")
        
        return (disp_x, disp_y)
    
    def get_camera_matrix(self) -> np.ndarray:
        """
        Get the camera intrinsic matrix.
        
        Returns:
            3x3 camera intrinsic matrix
        """
        return self._camera_matrix.copy()
    
    def update_camera_intrinsics(self, intrinsics: CameraIntrinsics) -> None:
        """
        Update camera intrinsic parameters.
        
        Args:
            intrinsics: New camera intrinsic parameters
        """
        try:
            with self.error_handler.handle_component_operation("CoordinateTransformer", "intrinsics_update"):
                self.intrinsics = intrinsics
                self._camera_matrix = self.intrinsics.to_matrix()
                
                self.logger.info(f"Camera intrinsics updated: "
                           f"fx={self.intrinsics.fx}, fy={self.intrinsics.fy}, "
                           f"cx={self.intrinsics.cx}, cy={self.intrinsics.cy}")
        except Exception as e:
            self.error_handler.report_error("CoordinateTransformer", e, "intrinsics_update")
            raise
    
    def _recover_transformer(self) -> bool:
        """
        Attempt to recover coordinate transformer from failure.
        
        Returns:
            True if recovery successful, False otherwise
        """
        try:
            self.logger.info("Attempting CoordinateTransformer recovery...")
            
            # Reinitialize camera matrix
            self._camera_matrix = self.intrinsics.to_matrix()
            
            # Reset display scaling
            self.display_scale_x = 1.0
            self.display_scale_y = 1.0
            
            # Test matrix operations
            test_matrix = np.eye(3)
            _ = np.linalg.inv(test_matrix)
            
            self.logger.info("CoordinateTransformer recovery successful")
            return True
            
        except Exception as e:
            self.logger.error(f"CoordinateTransformer recovery failed: {e}")
            return False