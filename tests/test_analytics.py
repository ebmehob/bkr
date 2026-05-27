import json as _json
import numpy as np
import pytest
from unittest.mock import patch

from conftest import make_track
from config.settings import Config
from core.analytics import Analytics


class TestAnalyticsInitialisation:

    def test_heatmap_shape_matches_frame(self):
        a = Analytics()
        a.init_heatmap(h=480, w=640)
        assert a.heatmap.shape == (480, 640)

    def test_heatmap_dtype_is_float32(self):
        a = Analytics()
        a.init_heatmap(100, 100)
        assert a.heatmap.dtype == np.float32

    def test_heatmap_initialised_to_zeros(self):
        a = Analytics()
        a.init_heatmap(100, 100)
        assert a.heatmap.sum() == 0.0

    def test_unique_counter_starts_at_zero(self):
        assert Analytics().total_unique == 0

    def test_frame_counter_starts_at_zero(self):
        assert Analytics().frame_count == 0


class TestUpdateTracking:

    def test_new_track_appears_in_first_seen(self, analytics):
        with patch("time.time", return_value=1000.0):
            analytics.update([make_track(1)], {}, fps=25.0)
        assert 1 in analytics.first_seen

    def test_first_seen_timestamp_recorded(self, analytics):
        with patch("time.time", return_value=1000.0):
            analytics.update([make_track(1)], {}, fps=25.0)
        assert analytics.first_seen[1] == pytest.approx(1000.0)

    def test_unique_count_increments_per_new_id(self, analytics):
        for tid in range(1, 4):
            analytics.update([make_track(tid)], {}, fps=25.0)
        assert analytics.total_unique == 3

    def test_repeated_track_does_not_increment_unique(self, analytics):
        track = make_track(1)
        for _ in range(5):
            analytics.update([track], {}, fps=25.0)
        assert analytics.total_unique == 1

    def test_positions_list_grows_each_frame(self, analytics):
        track = make_track(1, 10, 10, 30, 50)
        analytics.update([track], {}, fps=25.0)
        analytics.update([track], {}, fps=25.0)
        assert len(analytics.positions[1]) == 2

    def test_path_length_positive_after_movement(self, analytics):
        t1 = make_track(1, x1=0,  y1=0,  x2=10,  y2=10)
        t2 = make_track(1, x1=90, y1=90, x2=100, y2=100)
        analytics.update([t1], {}, fps=25.0)
        analytics.update([t2], {}, fps=25.0)
        assert analytics.path_lengths.get(1, 0) > 0

    def test_path_length_zero_for_stationary_track(self, analytics):
        track = make_track(1, 40, 40, 60, 60)
        analytics.update([track], {}, fps=25.0)
        analytics.update([track], {}, fps=25.0)
        assert analytics.path_lengths.get(1, 0) == pytest.approx(0.0, abs=0.01)

    # ── zone_map format: {zone_name: set_of_track_ids} ──────────────────────

    def test_zone_history_records_first_zone(self, analytics):
        analytics.update([make_track(1)], {"Entrance": {1}}, fps=25.0)
        assert "Entrance" in analytics.zone_history.get(1, [])

    def test_zone_history_no_duplicate_on_sustained_presence(self, analytics):
        for _ in range(5):
            analytics.update([make_track(1)], {"Aisle": {1}}, fps=25.0)
        assert analytics.zone_history[1].count("Aisle") == 1

    def test_zone_history_appends_on_transition(self, analytics):
        analytics.update([make_track(1)], {"Entrance": {1}}, fps=25.0)
        analytics.update([make_track(1)], {"Aisle":    {1}}, fps=25.0)
        assert analytics.zone_history[1] == ["Entrance", "Aisle"]

    def test_transition_recorded_when_zone_changes(self, analytics):
        analytics.update([make_track(1)], {"A": {1}}, fps=25.0)
        analytics.update([make_track(1)], {"B": {1}}, fps=25.0)
        assert len(analytics.transitions) == 1

    def test_transition_contains_correct_zones(self, analytics):
        analytics.update([make_track(1)], {"A": {1}}, fps=25.0)
        analytics.update([make_track(1)], {"B": {1}}, fps=25.0)
        _, tid, from_z, to_z = analytics.transitions[0]
        assert tid == 1 and from_z == "A" and to_z == "B"

    def test_no_transition_recorded_within_same_zone(self, analytics):
        for _ in range(3):
            analytics.update([make_track(1)], {"A": {1}}, fps=25.0)
        assert len(analytics.transitions) == 0

    def test_frame_count_increments_every_call(self, analytics):
        for _ in range(7):
            analytics.update([], {}, fps=25.0)
        assert analytics.frame_count == 7

    def test_heatmap_accumulates_after_detection(self, analytics):
        analytics.update([make_track(1, 40, 40, 60, 60)], {}, fps=25.0)
        assert analytics.heatmap.sum() > 0.0

    def test_update_with_empty_frame_does_not_raise(self, analytics):
        analytics.update([], {}, fps=25.0)

    def test_update_returns_set_of_active_ids(self, analytics):
        tracks = [make_track(1), make_track(2)]
        active = analytics.update(tracks, {}, fps=25.0)
        assert isinstance(active, set)
        assert active == {1, 2}


class TestDwellTime:

    def test_dwell_increases_over_time(self, analytics):
        track = make_track(1)
        with patch("time.time", return_value=100.0):
            analytics.update([track], {}, fps=25.0)
        with patch("time.time", return_value=115.0):
            analytics.update([track], {}, fps=25.0)
        assert analytics.get_dwell_time(1) == pytest.approx(15.0, abs=0.1)

    def test_dwell_zero_on_first_seen_frame(self, analytics):
        with patch("time.time", return_value=200.0):
            analytics.update([make_track(1)], {}, fps=25.0)
        assert analytics.get_dwell_time(1) == pytest.approx(0.0, abs=0.1)

    def test_dwell_returns_zero_for_unknown_track(self, analytics):
        assert analytics.get_dwell_time(999) == 0.0


class TestAlerts:

    def test_no_alerts_below_both_thresholds(self, analytics):
        # count=2 is safely below any reasonable max_people threshold
        active = {1, 2}
        assert analytics.get_alerts(active_ids=active, current_count=2) == []

    def test_capacity_alert_fires_above_max_people(self, analytics):
        # Read the real threshold from the instance — not from Config
        current_count = analytics.max_people + 1
        alerts = analytics.get_alerts(
            active_ids=set(range(current_count)),
            current_count=current_count,
        )
        assert len(alerts) > 0

    def test_dwell_alert_fires_after_threshold_exceeded(self, analytics):
        track = make_track(1)
        with patch("time.time", return_value=0.0):
            analytics.update([track], {}, fps=25.0)
        # Read the real threshold from the instance — not from Config
        with patch("time.time", return_value=analytics.dwell_alert + 5.0):
            analytics.update([track], {}, fps=25.0)
        alerts = analytics.get_alerts(active_ids={1}, current_count=1)
        assert len(alerts) > 0

    def test_dwell_alert_absent_before_threshold(self, analytics):
        track = make_track(1)
        with patch("time.time", return_value=0.0):
            analytics.update([track], {}, fps=25.0)
        # Read the real threshold from the instance — not from Config
        with patch("time.time", return_value=analytics.dwell_alert - 5.0):
            analytics.update([track], {}, fps=25.0)
        alerts = analytics.get_alerts(active_ids={1}, current_count=1)
        assert alerts == []

    def test_alerts_list_type(self, analytics):
        result = analytics.get_alerts(active_ids=set(), current_count=0)
        assert isinstance(result, list)


class TestInvertZoneMap:

    def test_empty_map_returns_empty_dict(self):
        assert Analytics._invert_zone_map({}) == {}

    def test_id_to_zone_format_passes_through(self):
        result = Analytics._invert_zone_map({1: "A", 2: "B"})
        assert result == {1: "A", 2: "B"}

    def test_zone_to_ids_list_format_inverted(self):
        result = Analytics._invert_zone_map({"A": [1, 2], "B": [3]})
        assert result == {1: "A", 2: "A", 3: "B"}

    def test_zone_to_ids_set_format_inverted(self):
        result = Analytics._invert_zone_map({"X": {7, 8}})
        assert set(result.keys()) == {7, 8}
        assert result[7] == "X"


class TestGetTid:

    def test_returns_none_for_none_track_id(self):
        class BadTrack:
            track_id = None        # int(None) → TypeError
        assert Analytics._get_tid(BadTrack()) is None

    def test_returns_none_for_string_track_id(self):
        class BadTrack:
            track_id = "NaN"       # int("NaN") → ValueError
        assert Analytics._get_tid(BadTrack()) is None

    def test_returns_int_for_valid_track(self):
        class GoodTrack:
            track_id = 42
        assert Analytics._get_tid(GoodTrack()) == 42


class TestCollectZoneStats:

    def test_bad_track_id_skipped_without_error(self, analytics):
        class BadTrack:
            track_id = None
        analytics._collect_zone_stats([BadTrack()], {}, fps=25.0)   # no raise

    def test_disappeared_track_dwell_recorded(self, analytics):
        """Track leaves zone → dwell time stored in zone_dwell_times."""
        inside = make_track(1, 40, 40, 60, 60)
        analytics.update([inside], {"A": {1}}, fps=25.0)
        analytics.update([inside], {"A": {1}}, fps=25.0)
        analytics.update([],       {},          fps=25.0)   # track gone
        assert "A" in analytics.zone_dwell_times
        assert len(analytics.zone_dwell_times["A"]) == 1

    def test_transition_to_outside_recorded(self, analytics):
        inside  = make_track(1, 40, 40, 60, 60)
        outside = make_track(1,  0,  0,  5,  5)
        analytics.update([inside],  {"A": {1}}, fps=25.0)
        analytics.update([outside], {},          fps=25.0)
        assert any(t[2] == "A" and t[3] == "outside"
                   for t in analytics.transitions)


class TestOccupancyTimeline:

    def test_no_record_before_sample_interval(self, analytics):
        for _ in range(Analytics.TIMELINE_SAMPLE_EVERY - 1):
            analytics.update([], {}, fps=25.0)
        assert len(analytics.occupancy_timeline) == 0

    def test_record_at_sample_interval(self, analytics):
        for _ in range(Analytics.TIMELINE_SAMPLE_EVERY):
            analytics.update([], {}, fps=25.0)
        assert len(analytics.occupancy_timeline) == 1

    def test_timeline_entry_has_correct_frame(self, analytics):
        for _ in range(Analytics.TIMELINE_SAMPLE_EVERY):
            analytics.update([], {}, fps=25.0)
        frame_no, elapsed, count = analytics.occupancy_timeline[0]
        assert frame_no == Analytics.TIMELINE_SAMPLE_EVERY

    def test_timeline_count_matches_track_count(self, analytics):
        tracks = [make_track(i) for i in range(3)]
        for _ in range(Analytics.TIMELINE_SAMPLE_EVERY):
            analytics.update(tracks, {}, fps=25.0)
        _, _, count = analytics.occupancy_timeline[-1]
        assert count == 3


class TestGetAvgFps:

    def test_avg_fps_reflects_updates(self, analytics):
        for _ in range(10):
            analytics.update([], {}, fps=30.0)
        assert analytics.get_avg_fps() == pytest.approx(30.0)

    def test_avg_fps_zero_before_any_update(self):
        assert Analytics().get_avg_fps() == pytest.approx(0.0)


class TestGetSummaryStats:

    def test_returns_dict(self, analytics):
        assert isinstance(analytics.get_summary_stats(), dict)

    def test_contains_all_expected_keys(self, analytics):
        result = analytics.get_summary_stats()
        for key in ("peak_occupancy", "avg_occupancy",
                    "zone_dwell", "zone_conversion", "top_transitions"):
            assert key in result

    def test_peak_occupancy_reflects_max_count(self, analytics):
        tracks = [make_track(i) for i in range(4)]
        for _ in range(Analytics.TIMELINE_SAMPLE_EVERY):
            analytics.update(tracks, {}, fps=25.0)
        result = analytics.get_summary_stats()
        assert result["peak_occupancy"]["count"] == 4

    def test_top_transitions_populated_after_zone_change(self, analytics):
        analytics.update([make_track(1)], {"A": {1}}, fps=25.0)
        analytics.update([make_track(1)], {"B": {1}}, fps=25.0)
        result = analytics.get_summary_stats()
        assert "A \u2192 B" in result["top_transitions"]

    def test_avg_occupancy_is_numeric(self, analytics):
        for _ in range(Analytics.TIMELINE_SAMPLE_EVERY):
            analytics.update([], {}, fps=25.0)
        assert isinstance(analytics.get_summary_stats()["avg_occupancy"], float)


class TestRenderHeatmapOverlay:

    def test_returns_frame_when_heatmap_empty(self, analytics):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = analytics.render_heatmap_overlay(frame)
        assert result.shape == frame.shape

    def test_output_shape_matches_input_when_data_present(self, analytics):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        analytics.update([make_track(1, 40, 40, 60, 60)], {}, fps=25.0)
        result = analytics.render_heatmap_overlay(frame)
        assert result.shape == frame.shape

    def test_resize_branch_when_frame_differs_from_heatmap(self, analytics):
        """Frame size differs from heatmap → resize branch executes."""
        analytics.update([make_track(1, 40, 40, 60, 60)], {}, fps=25.0)
        small_frame = np.zeros((50, 50, 3), dtype=np.uint8)   # heatmap is 100×100
        result = analytics.render_heatmap_overlay(small_frame)
        assert result.shape == small_frame.shape


class TestExportFunctions:

    def test_save_csv_creates_file(self, analytics, tmp_path):
        analytics.update([make_track(1, 40, 40, 60, 60)], {}, fps=25.0)
        path = tmp_path / "out.csv"
        analytics.save_csv(str(path), min_dwell=0.0)
        assert path.exists()

    def test_save_csv_contains_header(self, analytics, tmp_path):
        path = tmp_path / "out.csv"
        analytics.save_csv(str(path), min_dwell=0.0)
        assert "track_id" in path.read_text()

    def test_save_csv_min_dwell_filters_short_tracks(self, analytics, tmp_path):
        analytics.update([make_track(1, 40, 40, 60, 60)], {}, fps=25.0)
        path = tmp_path / "out.csv"
        analytics.save_csv(str(path), min_dwell=9999.0)   # all filtered
        lines = [l for l in path.read_text().splitlines() if l]
        assert len(lines) == 1   # header only

    def test_save_timeline_csv_creates_file(self, analytics, tmp_path):
        for _ in range(Analytics.TIMELINE_SAMPLE_EVERY):
            analytics.update([], {}, fps=25.0)
        path = tmp_path / "timeline.csv"
        analytics.save_timeline_csv(str(path))
        assert path.exists()

    def test_save_timeline_csv_contains_header(self, analytics, tmp_path):
        path = tmp_path / "timeline.csv"
        analytics.save_timeline_csv(str(path))
        assert "frame" in path.read_text()

    def test_save_summary_json_creates_file(self, analytics, tmp_path):
        path = tmp_path / "summary.json"
        analytics.save_summary_json(str(path))
        assert path.exists()

    def test_save_summary_json_valid_json(self, analytics, tmp_path):
        path = tmp_path / "summary.json"
        analytics.save_summary_json(str(path))
        data = _json.loads(path.read_text())
        assert isinstance(data, dict)

    def test_save_heatmap_empty_does_not_raise(self, analytics, tmp_path):
        analytics.save_heatmap_variants(out_dir=str(tmp_path))   # heatmap all zeros

    def test_save_heatmap_with_data_creates_clean_png(self, analytics, tmp_path):
        analytics.update([make_track(1, 40, 40, 60, 60)], {}, fps=25.0)
        analytics.save_heatmap_variants(out_dir=str(tmp_path))
        assert (tmp_path / "heatmap_clean.png").exists()

    def test_save_heatmap_with_frame_creates_overlay(self, analytics, tmp_path):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        analytics.update([make_track(1, 40, 40, 60, 60)], {}, fps=25.0)
        analytics.save_heatmap_variants(last_frame=frame, out_dir=str(tmp_path))
        assert (tmp_path / "heatmap_overlay.png").exists()

    def test_save_heatmap_creates_raw_png(self, analytics, tmp_path):
        analytics.update([make_track(1, 40, 40, 60, 60)], {}, fps=25.0)
        analytics.save_heatmap_variants(out_dir=str(tmp_path))
        assert (tmp_path / "heatmap_raw.png").exists()