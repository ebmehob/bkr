import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from core.tracker import TrackObject


class TestTrackObject:

    def test_track_id_stored(self):
        t = TrackObject(7, np.array([0., 0., 10., 10.]), 0.9, 0)
        assert t.track_id == 7

    def test_score_stored(self):
        t = TrackObject(1, np.array([0., 0., 10., 10.]), 0.75, 0)
        assert t.score == pytest.approx(0.75)

    def test_cls_stored(self):
        t = TrackObject(1, np.array([0., 0., 10., 10.]), 0.9, 0)
        assert t.cls == 0

    def test_centre_x_derivable_from_tlbr(self):
        t = TrackObject(1, np.array([10., 0., 30., 0.]), 0.9, 0)
        cx = (t.tlbr[0] + t.tlbr[2]) / 2
        assert cx == pytest.approx(20.0)

    def test_centre_y_derivable_from_tlbr(self):
        t = TrackObject(1, np.array([0., 20., 0., 60.]), 0.9, 0)
        cy = (t.tlbr[1] + t.tlbr[3]) / 2
        assert cy == pytest.approx(40.0)

    def test_bbox_width(self):
        t = TrackObject(1, np.array([10., 0., 50., 0.]), 0.9, 0)
        w = t.tlbr[2] - t.tlbr[0]
        assert w == pytest.approx(40.0)
    
    def test_repr_contains_track_id(self):
        t = TrackObject(99, np.array([0., 0., 10., 10.]), 0.9, 0)
        assert "99" in repr(t)

    def test_repr_contains_conf(self):
        t = TrackObject(1, np.array([0., 0., 10., 10.]), 0.85, 0)
        assert "0.85" in repr(t)

class TestPersonTracker:

    @patch("core.tracker.YOLO")
    def test_init_stores_conf(self, MockYOLO):
        from core.tracker import PersonTracker
        pt = PersonTracker("m.pt", 0.5, 0.4, "cpu", "bt.yaml")
        assert pt.conf == pytest.approx(0.5)

    @patch("core.tracker.YOLO")
    def test_init_stores_iou(self, MockYOLO):
        from core.tracker import PersonTracker
        pt = PersonTracker("m.pt", 0.5, 0.4, "cpu", "bt.yaml")
        assert pt.iou == pytest.approx(0.4)

    @patch("core.tracker.YOLO")
    def test_predict_empty_results_returns_empty_list(self, MockYOLO):
        from core.tracker import PersonTracker
        MockYOLO.return_value.track.return_value = []
        pt = PersonTracker("m.pt", 0.5, 0.4, "cpu", "bt.yaml")
        assert pt.predict(np.zeros((100, 100, 3), dtype=np.uint8)) == []

    @patch("core.tracker.YOLO")
    def test_predict_none_boxes_returns_empty_list(self, MockYOLO):
        from core.tracker import PersonTracker
        mock_res = MagicMock()
        mock_res.boxes = None
        MockYOLO.return_value.track.return_value = [mock_res]
        pt = PersonTracker("m.pt", 0.5, 0.4, "cpu", "bt.yaml")
        assert pt.predict(np.zeros((100, 100, 3), dtype=np.uint8)) == []

    @patch("core.tracker.YOLO")
    def test_predict_no_track_ids_returns_empty_list(self, MockYOLO):
        from core.tracker import PersonTracker
        mock_res = MagicMock()
        mock_res.boxes.id = None
        MockYOLO.return_value.track.return_value = [mock_res]
        pt = PersonTracker("m.pt", 0.5, 0.4, "cpu", "bt.yaml")
        assert pt.predict(np.zeros((100, 100, 3), dtype=np.uint8)) == []