import numpy as np
import pytest

from conftest import make_track
from config.settings import Config
from core.analytics import Analytics
from core.visualizer import Visualizer


@pytest.fixture
def viz():
    # Visualizer requires a config object
    return Visualizer(Config)


@pytest.fixture
def fresh_analytics():
    a = Analytics()
    a.init_heatmap(480, 640)
    return a


@pytest.fixture
def frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


class TestDrawTracks:

    def test_returns_ndarray(self, viz, frame, fresh_analytics):
        result = viz.draw_tracks(frame.copy(), [], fresh_analytics)
        assert isinstance(result, np.ndarray)

    def test_output_shape_unchanged(self, viz, frame, fresh_analytics):
        tracks = [make_track(1, 100, 100, 200, 300)]
        result = viz.draw_tracks(frame.copy(), tracks, fresh_analytics)
        assert result.shape == frame.shape

    def test_empty_tracks_does_not_raise(self, viz, frame, fresh_analytics):
        viz.draw_tracks(frame.copy(), [], fresh_analytics)

    def test_multiple_tracks_do_not_raise(self, viz, frame, fresh_analytics):
        tracks = [make_track(i, 10 + 50 * i, 10, 40 + 50 * i, 60)
                  for i in range(5)]
        result = viz.draw_tracks(frame.copy(), tracks, fresh_analytics)
        assert result.shape == frame.shape

    def test_annotated_frame_differs_from_blank(self, viz, frame, fresh_analytics):
        tracks = [make_track(1, 100, 100, 200, 300)]
        result = viz.draw_tracks(frame.copy(), tracks, fresh_analytics)
        assert not np.array_equal(result, frame)


class TestDrawStats:

    def test_returns_ndarray(self, viz, frame, fresh_analytics):
        result = viz.draw_stats(frame.copy(), 3, fresh_analytics, [])
        assert isinstance(result, np.ndarray)

    def test_output_shape_unchanged(self, viz, frame, fresh_analytics):
        result = viz.draw_stats(frame.copy(), 0, fresh_analytics, [])
        assert result.shape == frame.shape

    def test_with_alerts_does_not_raise(self, viz, frame, fresh_analytics):
        viz.draw_stats(frame.copy(), 1, fresh_analytics, ["⚠ Test alert"])

    def test_zero_people_does_not_raise(self, viz, frame, fresh_analytics):
        viz.draw_stats(frame.copy(), 0, fresh_analytics, [])