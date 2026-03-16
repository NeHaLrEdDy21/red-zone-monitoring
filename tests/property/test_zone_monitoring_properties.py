"""
Property-based tests for zone monitoring and intrusion detection.

This module implements property-based tests using Hypothesis to validate
intrusion detection completeness and alert timing across random inputs.

Property 10: Intrusion Detection Completeness
Property 11: Alert Timing and Confirmation

Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.5
"""

import pytest
import time
import numpy as np
from hypothesis import given, strategies as st, assume, settings
from typing import List, Tuple

from rzms.components.zone_monitor import ZoneMonitor
from rzms.core.data_models import TrackedPerson, RedZone, Intrusion, Detection


# Hypothesis strategies for generating test data
@st.composite
def world_point_strategy(draw):
    """Generate random world coordinate points."""
    x = draw(st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False))
    y = draw(st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False))
    z = draw(st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    return (x, y, z)


@st.composite
def polygon_strategy(draw, min_points=3, max_points=8):
    """Generate random polygon as list of world points."""
    num_points = draw(st.integers(min_value=min_points, max_value=max_points))
    
    # Generate points in a rough circle to ensure valid polygon
    center_x = draw(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False))
    center_y = draw(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False))
    radius = draw(st.floats(min_value=1.0, max_value=5.0, allow_nan=False, allow_infinity=False))
    
    points = []
    for i in range(num_points):
        angle = 2 * np.pi * i / num_points
        # Add some randomness to make irregular polygon
        angle_offset = draw(st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False))
        radius_offset = draw(st.floats(min_value=0.5, max_value=1.5, allow_nan=False, allow_infinity=False))
        
        x = center_x + radius * radius_offset * np.cos(angle + angle_offset)
        y = center_y + radius * radius_offset * np.sin(angle + angle_offset)
        z = 0.0  # Ground plane
        points.append((x, y, z))
    
    return points


@st.composite
def red_zone_strategy(draw):
    """Generate random red zone."""
    zone_id = draw(st.text(min_size=1, max_size=10, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'))))
    world_points = draw(polygon_strategy())
    # Use fixed timestamp range to avoid flaky tests
    created_timestamp = draw(st.floats(min_value=1700000000.0, max_value=1700003600.0, allow_nan=False, allow_infinity=False))
    name = draw(st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs'))))
    
    return RedZone(
        zone_id=zone_id,
        world_points=world_points,
        created_timestamp=created_timestamp,
        name=name
    )


@st.composite
def detection_strategy(draw):
    """Generate random detection."""
    x = draw(st.integers(min_value=0, max_value=1920))
    y = draw(st.integers(min_value=0, max_value=1080))
    w = draw(st.integers(min_value=20, max_value=200))
    h = draw(st.integers(min_value=40, max_value=300))
    confidence = draw(st.floats(min_value=0.5, max_value=1.0, allow_nan=False, allow_infinity=False))
    
    return Detection(
        bbox=(x, y, w, h),
        confidence=confidence
    )


@st.composite
def tracked_person_strategy(draw):
    """Generate random tracked person."""
    track_id = draw(st.integers(min_value=1, max_value=1000))
    detection = draw(detection_strategy())
    world_position = draw(world_point_strategy())
    # Use fixed timestamp range to avoid flaky tests
    last_seen = draw(st.floats(min_value=1700000000.0, max_value=1700003600.0, allow_nan=False, allow_infinity=False))
    
    return TrackedPerson(
        track_id=track_id,
        detection=detection,
        world_position=world_position,
        last_seen=last_seen
    )


class TestZoneMonitoringProperties:
    """Property-based tests for zone monitoring and intrusion detection."""
    
    @given(
        zones=st.lists(red_zone_strategy(), min_size=1, max_size=5),
        people=st.lists(tracked_person_strategy(), min_size=1, max_size=10),
        confirmation_frames=st.integers(min_value=1, max_value=10)
    )
    @settings(max_examples=100, deadline=5000)
    def test_property_10_intrusion_detection_completeness(self, zones, people, confirmation_frames):
        """
        **Property 10: Intrusion Detection Completeness**
        
        For any person with computed world position, the zone monitor should test 
        against all red zones and manage alerts independently for each person with 
        proper entry/exit state tracking.
        
        **Validates: Requirements 9.1, 9.3, 9.4**
        """
        # Feature: red-zone-monitoring, Property 10: Intrusion Detection Completeness
        
        # Ensure unique track IDs
        unique_people = []
        seen_ids = set()
        for person in people:
            if person.track_id not in seen_ids:
                unique_people.append(person)
                seen_ids.add(person.track_id)
        
        # Ensure unique zone IDs
        unique_zones = []
        seen_zone_ids = set()
        for zone in zones:
            if zone.zone_id not in seen_zone_ids:
                unique_zones.append(zone)
                seen_zone_ids.add(zone.zone_id)
        
        assume(len(unique_people) > 0 and len(unique_zones) > 0)
        
        monitor = ZoneMonitor(confirmation_frames=confirmation_frames)
        
        # Test that all people are checked against all zones
        intrusions = monitor.check_intrusions(unique_people, unique_zones)
        
        # Property: Every person with world position should be tested
        for person in unique_people:
            if person.world_position is not None:
                # Person should have state tracked
                assert person.track_id in monitor.person_states
                
                # Check if person is actually in any zone
                person_in_zone = False
                for zone in unique_zones:
                    if monitor.is_point_in_zone(person.world_position, zone):
                        person_in_zone = True
                        break
                
                # If person is in zone, state should reflect this
                person_state = monitor.person_states[person.track_id]
                if person_in_zone:
                    assert person_state.current_zone_id is not None
                    assert person_state.confirmation_frames >= 1
        
        # Property: Intrusions should only be returned for people actually in zones
        for intrusion in intrusions:
            # Find the person
            person = next((p for p in unique_people if p.track_id == intrusion.person_id), None)
            assert person is not None
            assert person.world_position is not None
            
            # Find the zone
            zone = next((z for z in unique_zones if z.zone_id == intrusion.zone_id), None)
            assert zone is not None
            
            # Verify person is actually in the zone
            assert monitor.is_point_in_zone(person.world_position, zone)
            
            # Verify intrusion has required confirmation frames
            assert intrusion.confidence_frames >= confirmation_frames
    
    @given(
        zone=red_zone_strategy(),
        test_points=st.lists(world_point_strategy(), min_size=5, max_size=20)
    )
    @settings(max_examples=100, deadline=3000)
    def test_point_in_polygon_consistency(self, zone, test_points):
        """
        Test that point-in-polygon testing is consistent and mathematically correct.
        
        **Validates: Requirements 9.1**
        """
        # Feature: red-zone-monitoring, Property 10: Intrusion Detection Completeness
        
        monitor = ZoneMonitor()
        
        # Property: Point-in-polygon should be deterministic
        for point in test_points:
            result1 = monitor.is_point_in_zone(point, zone)
            result2 = monitor.is_point_in_zone(point, zone)
            assert result1 == result2  # Should be deterministic
            
        # Property: Points clearly outside bounding box should be outside polygon
        if len(zone.world_points) >= 3:
            # Calculate bounding box
            xs = [p[0] for p in zone.world_points]
            ys = [p[1] for p in zone.world_points]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            
            # Test points clearly outside bounding box
            far_outside_points = [
                (min_x - 100, min_y - 100, 0.0),
                (max_x + 100, max_y + 100, 0.0),
                (min_x - 100, max_y + 100, 0.0),
                (max_x + 100, min_y - 100, 0.0)
            ]
            
            for point in far_outside_points:
                assert not monitor.is_point_in_zone(point, zone)
    
    @given(
        zones=st.lists(red_zone_strategy(), min_size=1, max_size=3),
        people=st.lists(tracked_person_strategy(), min_size=1, max_size=5),
        confirmation_frames=st.integers(min_value=1, max_value=5)
    )
    @settings(max_examples=50, deadline=10000)
    def test_property_11_alert_timing_and_confirmation(self, zones, people, confirmation_frames):
        """
        **Property 11: Alert Timing and Confirmation**
        
        For any person entering a red zone, the system should trigger visual alerts 
        within 100ms and require position confirmation over consecutive frames to 
        minimize false positives.
        
        **Validates: Requirements 9.2, 9.5**
        """
        # Feature: red-zone-monitoring, Property 11: Alert Timing and Confirmation
        
        # Ensure unique track IDs and zone IDs
        unique_people = []
        seen_ids = set()
        for person in people:
            if person.track_id not in seen_ids:
                unique_people.append(person)
                seen_ids.add(person.track_id)
        
        unique_zones = []
        seen_zone_ids = set()
        for zone in zones:
            if zone.zone_id not in seen_zone_ids:
                unique_zones.append(zone)
                seen_zone_ids.add(zone.zone_id)
        
        assume(len(unique_people) > 0 and len(unique_zones) > 0)
        
        monitor = ZoneMonitor(confirmation_frames=confirmation_frames, alert_timeout_ms=100.0)
        
        # Simulate multiple frames to test confirmation mechanism
        all_intrusions = []
        
        for frame_num in range(confirmation_frames + 2):
            start_time = time.time()
            
            # Check intrusions for this frame
            frame_intrusions = monitor.check_intrusions(unique_people, unique_zones)
            
            # Measure timing (requirement 9.2: within 100ms)
            processing_time_ms = (time.time() - start_time) * 1000
            assert processing_time_ms <= monitor.alert_timeout_ms
            
            all_intrusions.extend(frame_intrusions)
            
            # Update intrusion states
            monitor.update_intrusion_states(frame_intrusions)
        
        # Property: Intrusions should only be confirmed after required frames
        for intrusion in all_intrusions:
            assert intrusion.confidence_frames >= confirmation_frames
        
        # Property: People not in zones should not have intrusions
        for person in unique_people:
            if person.world_position is not None:
                person_in_any_zone = any(
                    monitor.is_point_in_zone(person.world_position, zone)
                    for zone in unique_zones
                )
                
                if not person_in_any_zone:
                    # Should not have any intrusions for this person
                    person_intrusions = [i for i in all_intrusions if i.person_id == person.track_id]
                    assert len(person_intrusions) == 0
    
    @given(
        zone=red_zone_strategy(),
        person=tracked_person_strategy(),
        confirmation_frames=st.integers(min_value=2, max_value=5)
    )
    @settings(max_examples=50, deadline=5000)
    def test_false_positive_reduction(self, zone, person, confirmation_frames):
        """
        Test that confirmation mechanism reduces false positives.
        
        **Validates: Requirements 9.5**
        """
        # Feature: red-zone-monitoring, Property 11: Alert Timing and Confirmation
        
        monitor = ZoneMonitor(confirmation_frames=confirmation_frames)
        
        # Place person inside zone
        if len(zone.world_points) >= 3:
            # Calculate center of polygon for reliable inside position
            center_x = sum(p[0] for p in zone.world_points) / len(zone.world_points)
            center_y = sum(p[1] for p in zone.world_points) / len(zone.world_points)
            person.world_position = (center_x, center_y, 0.0)
            
            # First frame - should not trigger intrusion yet
            intrusions = monitor.check_intrusions([person], [zone])
            assert len(intrusions) == 0  # No intrusion on first frame
            
            # Subsequent frames up to confirmation threshold - 1
            for frame in range(1, confirmation_frames - 1):
                intrusions = monitor.check_intrusions([person], [zone])
                assert len(intrusions) == 0  # Still no intrusion
            
            # Frame that should trigger confirmation (at confirmation_frames count)
            intrusions = monitor.check_intrusions([person], [zone])
            if monitor.is_point_in_zone(person.world_position, zone):
                assert len(intrusions) == 1  # Now should have intrusion
                assert intrusions[0].confidence_frames >= confirmation_frames
    
    @given(
        zones=st.lists(red_zone_strategy(), min_size=2, max_size=4),
        people=st.lists(tracked_person_strategy(), min_size=1, max_size=3)
    )
    @settings(max_examples=30, deadline=5000)
    def test_independent_person_tracking(self, zones, people):
        """
        Test that alerts are managed independently for each person.
        
        **Validates: Requirements 9.4**
        """
        # Feature: red-zone-monitoring, Property 10: Intrusion Detection Completeness
        
        # Ensure unique IDs
        unique_people = []
        seen_ids = set()
        for person in people:
            if person.track_id not in seen_ids:
                unique_people.append(person)
                seen_ids.add(person.track_id)
        
        unique_zones = []
        seen_zone_ids = set()
        for zone in zones:
            if zone.zone_id not in seen_zone_ids:
                unique_zones.append(zone)
                seen_zone_ids.add(zone.zone_id)
        
        assume(len(unique_people) > 0 and len(unique_zones) > 0)
        
        monitor = ZoneMonitor(confirmation_frames=1)  # Immediate confirmation for testing
        
        # Check intrusions
        intrusions = monitor.check_intrusions(unique_people, unique_zones)
        
        # Property: Each person should be tracked independently
        for person in unique_people:
            if person.world_position is not None:
                assert person.track_id in monitor.person_states
                
                # Person's state should not affect other people's states
                person_state = monitor.person_states[person.track_id]
                for other_person in unique_people:
                    if other_person.track_id != person.track_id and other_person.track_id in monitor.person_states:
                        other_state = monitor.person_states[other_person.track_id]
                        # States should be independent (different objects)
                        assert person_state is not other_state
        
        # Property: Intrusions should be person-specific
        person_intrusion_counts = {}
        for intrusion in intrusions:
            person_intrusion_counts[intrusion.person_id] = person_intrusion_counts.get(intrusion.person_id, 0) + 1
        
        # Each person should have at most one intrusion per zone
        for person_id, count in person_intrusion_counts.items():
            assert count <= len(unique_zones)