import numpy as np
import pytest

from conftest import make_track
from core.zones import ZoneManager


class TestZoneManagerCreation:

    def test_rectangle_zone_produces_four_vertices(self):
        mgr = ZoneManager({"A": (0.0, 0.0, 0.5, 0.5)}, 100, 100)
        poly = mgr.zones["A"].poly_px.reshape(-1, 2)
        assert len(poly) == 4

    def test_polygon_zone_preserves_vertex_count(self):
        pts = [(0.1, 0.1), (0.5, 0.1), (0.6, 0.5), (0.3, 0.9), (0.1, 0.5)]
        mgr = ZoneManager({"Poly": pts}, 100, 100)
        poly = mgr.zones["Poly"].poly_px.reshape(-1, 2)
        assert len(poly) == 5

    def test_normalised_coords_scale_to_frame_dimensions(self):
        mgr = ZoneManager({"A": (0.0, 0.0, 1.0, 1.0)}, 200, 100)
        poly = mgr.zones["A"].poly_px.reshape(-1, 2)
        assert poly[:, 0].max() == pytest.approx(200, abs=1)
        assert poly[:, 1].max() == pytest.approx(100, abs=1)

    def test_multiple_zones_all_registered(self):
        mgr = ZoneManager(
            {"A": (0.0, 0.0, 0.5, 0.5), "B": (0.5, 0.5, 1.0, 1.0)},
            100, 100,
        )
        assert set(mgr.zones.keys()) == {"A", "B"}

    def test_initial_occupancy_is_zero(self, center_zone_mgr):
        assert center_zone_mgr.zones["Center"].occupants == 0

    def test_initial_total_visits_is_zero(self, center_zone_mgr):
        assert center_zone_mgr.zones["Center"].total_visits == 0


class TestZoneHitTest:

    def test_centre_point_is_inside_centre_zone(self, center_zone_mgr):
        # bbox centre at (50, 50) — inside (25,25)→(75,75)
        # update() returns {zone_name: [tid, …]}
        track = make_track(1, x1=40, y1=40, x2=60, y2=60)
        zone_map = center_zone_mgr.update([track])
        assert 1 in zone_map.get("Center", [])

    def test_corner_point_is_outside_centre_zone(self, center_zone_mgr):
        # bbox centre at (5, 5) — outside centre zone
        track = make_track(1, x1=0, y1=0, x2=10, y2=10)
        zone_map = center_zone_mgr.update([track])
        assert 1 not in zone_map.get("Center", [])

    def test_empty_track_list_returns_empty_map(self, center_zone_mgr):
        # zones still present as keys but every occupant list is empty
        zone_map = center_zone_mgr.update([])
        assert all(len(ids) == 0 for ids in zone_map.values())

    def test_occupancy_equals_persons_in_zone(self, full_zone_mgr):
        tracks = [make_track(i, 10 * i, 10, 10 * i + 5, 20) for i in range(4)]
        full_zone_mgr.update(tracks)
        assert full_zone_mgr.zones["Full"].occupants == 4

    def test_occupancy_resets_to_zero_when_zone_empty(self, center_zone_mgr):
        center_zone_mgr.update([make_track(1, 40, 40, 60, 60)])
        center_zone_mgr.update([])
        assert center_zone_mgr.zones["Center"].occupants == 0

    def test_track_outside_all_zones_not_in_map(self):
        mgr = ZoneManager({"Left": (0.0, 0.0, 0.4, 1.0)}, 100, 100)
        track = make_track(1, x1=70, y1=10, x2=90, y2=30)  # centre ~(80, 20)
        zone_map = mgr.update([track])
        assert 1 not in zone_map


class TestVisitCounting:

    def test_first_entry_increments_total_visits(self, center_zone_mgr):
        center_zone_mgr.update([make_track(1, 40, 40, 60, 60)])
        assert center_zone_mgr.zones["Center"].total_visits == 1

    def test_sustained_presence_does_not_re_increment(self, center_zone_mgr):
        track = make_track(1, 40, 40, 60, 60)
        for _ in range(10):
            center_zone_mgr.update([track])
        assert center_zone_mgr.zones["Center"].total_visits == 1

    def test_re_entry_after_exit_counts_as_new_visit(self, center_zone_mgr):
        inside = make_track(1, 40, 40, 60, 60)
        outside = make_track(1, 0, 0, 5, 5)
        center_zone_mgr.update([inside])
        center_zone_mgr.update([outside])
        center_zone_mgr.update([inside])
        assert center_zone_mgr.zones["Center"].total_visits == 2

    def test_distinct_tracks_each_counted_as_separate_visit(self, center_zone_mgr):
        for tid in range(1, 5):
            center_zone_mgr.update([make_track(tid, 40, 40, 60, 60)])
        assert center_zone_mgr.zones["Center"].total_visits == 4

    def test_active_ids_reflect_current_frame_only(self, center_zone_mgr):
        center_zone_mgr.update([make_track(1, 40, 40, 60, 60)])
        center_zone_mgr.update([make_track(2, 40, 40, 60, 60)])
        assert center_zone_mgr.zones["Center"].active_ids == {2}

class TestDraw:

    def test_draw_returns_ndarray(self, center_zone_mgr, blank_frame):
        result = center_zone_mgr.draw(blank_frame.copy())
        assert isinstance(result, np.ndarray)

    def test_draw_output_shape_unchanged(self, center_zone_mgr, blank_frame):
        result = center_zone_mgr.draw(blank_frame.copy())
        assert result.shape == blank_frame.shape

    def test_draw_modifies_frame(self, center_zone_mgr, blank_frame):
        result = center_zone_mgr.draw(blank_frame.copy())
        assert not np.array_equal(result, blank_frame)

    def test_draw_multiple_zones(self, blank_frame):
        mgr = ZoneManager(
            {"Left": (0.0, 0.0, 0.5, 1.0), "Right": (0.5, 0.0, 1.0, 1.0)},
            100, 100,
        )
        result = mgr.draw(blank_frame.copy())
        assert result.shape == blank_frame.shape