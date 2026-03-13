"""
Property-based tests for YOLO detection completeness.

This module implements property-based tests using Hypothesis to validate
YOLO detection completeness across random inputs. Tests verify that all
detected persons have confidence scores above the configured threshold
and include complete bounding box, center point, and confidence data.

Property 1: YOLO Detection Completeness

Validates: Requirements 1.1, 1.2
"""

import pytest
import numpy as np
from hypothesis import given, strategies as st, assume, settings
from typing import List, Tuple
from unittest.mock import Mock, patch

from rzms.components.detector import YOLODetector, MockYOLODetector
from rzms.core.data_models import Detection


# Hypothesis strategies for generating test data
@st.composite
def confidence_threshold_strategy(draw):
    """Generate valid confidence thresholds."""
    return draw(st.floats(min_value=0.1, max_value=0.9))


@st.composite
def frame_strategy(draw):
    """Generate valid video frames."""
    height = draw(st.integers(min_value=240, max_value=1080))
    width = draw(st.integers(min_value=320, max_value=1920))
    channels = 3
    
    # Generate frame with random pixel values
    frame = draw(st.integers(min_value=0, max_value=255))
    return np.full((height, width, channels), frame, dtype=np.uint8)


@st.composite
def mock_detection_data_strategy(draw):
    """Generate mock detection data for testing."""
    num_detections = draw(st.integers(min_value=0, max_value=10))
    detections = []
    
    for _ in range(num_detections):
        # Generate bounding box coordinates
        x = draw(st.integers(min_value=0, max_value=1000))
        y = draw(st.integers(min_value=0, max_value=1000))
        w = draw(st.integers(min_value=10, max_value=500))
        h = draw(st.integers(min_value=20, max_value=500))
        
        # Generate confidence score
        confidence = draw(st.floats(min_value=0.0, max_value=1.0))
        
        detections.append({
            'bbox': (x, y, w, h),
            'confidence': confidence
        })
    
    return detections


@st.composite
def yolo_boxes_mock_strategy(draw):
    """Generate mock YOLO boxes for testing."""
    num_boxes = draw(st.integers(min_value=0, max_value=10))
    
    if num_boxes == 0:
        return None
    
    # Create mock boxes with required attributes
    mock_boxes = Mock()
    
    # Generate bounding boxes in YOLO format (x1, y1, x2, y2)
    boxes_data = []
    confidences = []
    classes = []
    
    for _ in range(num_boxes):
        x1 = draw(st.floats(min_value=0, max_value=1000))
        y1 = draw(st.floats(min_value=0, max_value=1000))
        x2 = draw(st.floats(min_value=x1 + 10, max_value=x1 + 500))
        y2 = draw(st.floats(min_value=y1 + 20, max_value=y1 + 500))
        
        confidence = draw(st.floats(min_value=0.0, max_value=1.0))
        class_id = draw(st.integers(min_value=0, max_value=79))  # COCO classes
        
        boxes_data.append([x1, y1, x2, y2])
        confidences.append(confidence)
        classes.append(class_id)
    
    # Mock the tensor-like behavior
    mock_boxes.xyxy = Mock()
    mock_boxes.xyxy.cpu = Mock()
    mock_boxes.xyxy.cpu.return_value.numpy.return_value = np.array(boxes_data)
    
    mock_boxes.conf = Mock()
    mock_boxes.conf.cpu = Mock()
    mock_boxes.conf.cpu.return_value.numpy.return_value = np.array(confidences)
    
    mock_boxes.cls = Mock()
    mock_boxes.cls.cpu = Mock()
    mock_boxes.cls.cpu.return_value.numpy.return_value = np.array(classes)
    
    return mock_boxes


class TestYOLODetectionProperties:
    """Property-based tests for YOLO detection completeness."""
    
    @given(
        confidence_threshold=confidence_threshold_strategy(),
        frame=frame_strategy()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_1_yolo_detection_completeness_mock(self, confidence_threshold, frame):
        """
        **Validates: Requirements 1.1, 1.2**
        
        Property 1: YOLO Detection Completeness
        For any video frame containing people, all detected persons should have 
        confidence scores above the configured threshold and include complete 
        bounding box, center point, and confidence data.
        
        This test uses MockYOLODetector for deterministic testing.
        """
        detector = MockYOLODetector(confidence_threshold=confidence_threshold)
        
        # Property 1: Detector should be properly configured
        assert detector.confidence_threshold == confidence_threshold
        
        # Property 2: Detection should handle valid frames
        detections = detector.detect_people(frame)
        
        # Property 3: All detections should be valid Detection objects
        assert isinstance(detections, list)
        for detection in detections:
            assert isinstance(detection, Detection)
        
        # Property 4: All detections should meet confidence threshold
        for detection in detections:
            assert detection.confidence >= confidence_threshold
            assert 0.0 <= detection.confidence <= 1.0
        
        # Property 5: All detections should have complete data
        for detection in detections:
            # Bounding box should be valid
            x, y, w, h = detection.bbox
            assert isinstance(x, int) and x >= 0
            assert isinstance(y, int) and y >= 0
            assert isinstance(w, int) and w > 0
            assert isinstance(h, int) and h > 0
            
            # Center point should be calculated correctly
            expected_center_x = x + w/2
            expected_center_y = y + h/2
            assert abs(detection.center_point[0] - expected_center_x) < 1e-10
            assert abs(detection.center_point[1] - expected_center_y) < 1e-10
            
            # Bottom center should be calculated correctly
            expected_bottom_x = x + w/2
            expected_bottom_y = y + h
            assert abs(detection.bottom_center[0] - expected_bottom_x) < 1e-10
            assert abs(detection.bottom_center[1] - expected_bottom_y) < 1e-10
        
        # Property 6: Detection should be consistent across multiple calls
        detections2 = detector.detect_people(frame)
        assert len(detections) == len(detections2)
        
        # Property 7: Performance stats should be updated
        stats = detector.get_performance_stats()
        assert stats["total_frames"] >= 2  # At least 2 calls made
        assert stats["component_name"] == "MockYOLODetector"
    
    @given(
        confidence_threshold=confidence_threshold_strategy(),
        frame=frame_strategy(),
        mock_boxes=yolo_boxes_mock_strategy()
    )
    @settings(max_examples=100, deadline=None)
    @patch('rzms.components.detector.YOLO')
    def test_property_1_yolo_detection_completeness_real(self, mock_yolo_class, confidence_threshold, frame, mock_boxes):
        """
        **Validates: Requirements 1.1, 1.2**
        
        Property 1: YOLO Detection Completeness
        For any video frame containing people, all detected persons should have 
        confidence scores above the configured threshold and include complete 
        bounding box, center point, and confidence data.
        
        This test uses mocked real YOLODetector for comprehensive testing.
        """
        # Setup mock YOLO model
        mock_model = Mock()
        mock_result = Mock()
        mock_result.boxes = mock_boxes
        mock_model.return_value = [mock_result]
        mock_yolo_class.return_value = mock_model
        
        detector = YOLODetector(confidence_threshold=confidence_threshold)
        
        # Property 1: Detector should be properly configured
        assert detector.confidence_threshold == confidence_threshold
        
        # Property 2: Detection should handle valid frames
        detections = detector.detect_people(frame)
        
        # Property 3: All detections should be valid Detection objects
        assert isinstance(detections, list)
        for detection in detections:
            assert isinstance(detection, Detection)
        
        # Property 4: All detections should meet confidence threshold
        for detection in detections:
            assert detection.confidence >= confidence_threshold
            assert 0.0 <= detection.confidence <= 1.0
        
        # Property 5: All detections should have complete data
        for detection in detections:
            # Bounding box should be valid
            x, y, w, h = detection.bbox
            assert isinstance(x, int) and x >= 0
            assert isinstance(y, int) and y >= 0
            assert isinstance(w, int) and w > 0
            assert isinstance(h, int) and h > 0
            
            # Center point should be calculated correctly
            expected_center_x = x + w/2
            expected_center_y = y + h/2
            assert abs(detection.center_point[0] - expected_center_x) < 1e-10
            assert abs(detection.center_point[1] - expected_center_y) < 1e-10
            
            # Bottom center should be calculated correctly
            expected_bottom_x = x + w/2
            expected_bottom_y = y + h
            assert abs(detection.bottom_center[0] - expected_bottom_x) < 1e-10
            assert abs(detection.bottom_center[1] - expected_bottom_y) < 1e-10
        
        # Property 6: Only person detections should be included (class_id = 0)
        # This is verified by the detector's internal filtering logic
        
        # Property 7: Performance stats should be updated
        stats = detector.get_performance_stats()
        assert stats["total_frames"] >= 1
        assert stats["component_name"] == "YOLODetector"
        assert stats["confidence_threshold"] == confidence_threshold
    
    @given(
        frame=frame_strategy()
    )
    @settings(max_examples=50, deadline=None)
    def test_confidence_threshold_filtering_property(self, frame):
        """
        **Validates: Requirements 1.1**
        
        Property: Confidence threshold filtering
        For any confidence threshold, only detections with confidence >= threshold
        should be returned, and changing the threshold should affect results consistently.
        """
        detector = MockYOLODetector()
        
        # Test with different thresholds
        thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
        detection_counts = []
        
        for threshold in thresholds:
            detector.set_confidence_threshold(threshold)
            detections = detector.detect_people(frame)
            detection_counts.append(len(detections))
            
            # Property: All detections should meet threshold
            for detection in detections:
                assert detection.confidence >= threshold
        
        # Property: Higher thresholds should result in fewer or equal detections
        for i in range(1, len(detection_counts)):
            assert detection_counts[i] <= detection_counts[i-1]
    
    @given(
        confidence_threshold=confidence_threshold_strategy()
    )
    @settings(max_examples=50, deadline=None)
    def test_empty_frame_handling_property(self, confidence_threshold):
        """
        **Validates: Requirements 1.1, 1.2**
        
        Property: Empty frame handling
        For any confidence threshold, empty or invalid frames should be handled
        gracefully without errors and return empty detection lists.
        """
        detector = MockYOLODetector(confidence_threshold=confidence_threshold)
        
        # Property 1: None frame should return empty list
        detections = detector.detect_people(None)
        assert detections == []
        
        # Property 2: Empty array should return empty list
        empty_frame = np.array([])
        detections = detector.detect_people(empty_frame)
        assert detections == []
        
        # Property 3: Zero-filled frame should be handled
        zero_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        detections = detector.detect_people(zero_frame)
        assert isinstance(detections, list)
        
        # Property 4: Performance stats should still be updated
        stats = detector.get_performance_stats()
        assert stats["total_frames"] >= 3
    
    @given(
        confidence_threshold=confidence_threshold_strategy(),
        frame=frame_strategy()
    )
    @settings(max_examples=50, deadline=None)
    def test_detection_data_completeness_property(self, confidence_threshold, frame):
        """
        **Validates: Requirements 1.2**
        
        Property: Detection data completeness
        For any valid detection, all required data fields should be present
        and mathematically consistent (center point, bottom center, confidence).
        """
        detector = MockYOLODetector(confidence_threshold=confidence_threshold)
        detections = detector.detect_people(frame)
        
        for detection in detections:
            # Property 1: All required fields should be present
            assert hasattr(detection, 'bbox')
            assert hasattr(detection, 'confidence')
            assert hasattr(detection, 'center_point')
            assert hasattr(detection, 'bottom_center')
            
            # Property 2: Bounding box should be valid
            x, y, w, h = detection.bbox
            assert w > 0 and h > 0  # Positive dimensions
            
            # Property 3: Center point calculation should be exact
            expected_center = (x + w/2, y + h/2)
            assert detection.center_point == expected_center
            
            # Property 4: Bottom center calculation should be exact
            expected_bottom = (x + w/2, y + h)
            assert detection.bottom_center == expected_bottom
            
            # Property 5: Confidence should be in valid range
            assert 0.0 <= detection.confidence <= 1.0
            assert detection.confidence >= confidence_threshold
    
    @given(
        frame=frame_strategy()
    )
    @settings(max_examples=30, deadline=None)
    def test_detector_consistency_property(self, frame):
        """
        **Validates: Requirements 1.1, 1.2**
        
        Property: Detector consistency
        For any frame and configuration, the detector should behave consistently
        across multiple calls and maintain internal state correctly.
        """
        detector = MockYOLODetector(confidence_threshold=0.5)
        
        # Property 1: Multiple calls with same frame should be consistent
        detections1 = detector.detect_people(frame)
        detections2 = detector.detect_people(frame)
        
        assert len(detections1) == len(detections2)
        
        # Property 2: Frame counter should increment correctly
        initial_stats = detector.get_performance_stats()
        detector.detect_people(frame)
        updated_stats = detector.get_performance_stats()
        
        assert updated_stats["total_frames"] == initial_stats["total_frames"] + 1
        
        # Property 3: Confidence threshold changes should be applied immediately
        detector.set_confidence_threshold(0.9)
        high_threshold_detections = detector.detect_people(frame)
        
        detector.set_confidence_threshold(0.1)
        low_threshold_detections = detector.detect_people(frame)
        
        # Higher threshold should result in fewer or equal detections
        assert len(high_threshold_detections) <= len(low_threshold_detections)
        
        # All detections should meet their respective thresholds
        for detection in high_threshold_detections:
            assert detection.confidence >= 0.9
        
        for detection in low_threshold_detections:
            assert detection.confidence >= 0.1