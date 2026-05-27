import numpy as np
import pytest

from core.analytics import Analytics
from core.tracker import TrackObject
from core.zones import ZoneManager


# ── helpers ──────────────────────────────────────────────────────────────────

def make_track(
    track_id: int,
    x1: float = 10.0,
    y1: float = 10.0,
    x2: float = 50.0,
    y2: float = 100.0,
    score: float = 0.9,
) -> TrackObject:
    return TrackObject(
        track_id=track_id,
        tlbr=np.array([x1, y1, x2, y2], dtype=np.float32),
        score=score,
        cls=0,
    )


# ── shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture
def blank_frame():
    return np.zeros((100, 100, 3), dtype=np.uint8)


@pytest.fixture
def large_blank_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def center_zone_mgr():
    """ZoneManager — one rectangle zone covering centre quarter of 100×100."""
    # positional args: zones_dict, frame_w, frame_h
    return ZoneManager({"Center": (0.25, 0.25, 0.75, 0.75)}, 100, 100)


@pytest.fixture
def full_zone_mgr():
    """ZoneManager — single zone covering the entire 100×100 frame."""
    return ZoneManager({"Full": (0.0, 0.0, 1.0, 1.0)}, 100, 100)


@pytest.fixture
def analytics():
    a = Analytics()
    a.init_heatmap(h=100, w=100)
    return a