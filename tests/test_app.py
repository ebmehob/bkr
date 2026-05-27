import pytest
from unittest.mock import patch, MagicMock

from app import app, state


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.fixture(autouse=True)
def reset_app_state():
    """Isolate every test — restore flags and reset runtime state."""
    with state.lock:
        state.frame_bytes   = b""
        state.show_heatmap  = False
        state.show_zones    = True
        state.selected_source = None
        state.run_dir         = None
        state.analytics       = None
        state.stats.update({
            "running":      False,
            "people_now":   0,
            "total_unique": 0,
            "alerts":       [],
            "fps":          0.0,
        })
    yield
    state._stop_event.set()
    state._preview_stop.set()


class TestIndexRoute:

    def test_returns_200(self, client):
        assert client.get("/").status_code == 200

    def test_returns_html_content_type(self, client):
        r = client.get("/")
        assert "text/html" in r.content_type


class TestApiStats:

    def test_returns_200(self, client):
        assert client.get("/api/stats").status_code == 200

    def test_response_is_json(self, client):
        r = client.get("/api/stats")
        assert r.content_type == "application/json"

    def test_running_false_when_idle(self, client):
        data = client.get("/api/stats").get_json()
        assert data.get("running") is False

    def test_stats_contains_people_now_key(self, client):
        data = client.get("/api/stats").get_json()
        assert "people_now" in data


class TestToggleEndpoints:

    def test_toggle_heatmap_returns_200(self, client):
        assert client.post("/api/toggle_heatmap").status_code == 200

    def test_toggle_heatmap_flips_flag(self, client):
        before = state.show_heatmap
        client.post("/api/toggle_heatmap")
        assert state.show_heatmap is not before

    def test_toggle_heatmap_twice_restores_original(self, client):
        original = state.show_heatmap
        client.post("/api/toggle_heatmap")
        client.post("/api/toggle_heatmap")
        assert state.show_heatmap == original

    def test_toggle_zones_returns_200(self, client):
        assert client.post("/api/toggle_zones").status_code == 200

    def test_toggle_zones_flips_flag(self, client):
        before = state.show_zones
        client.post("/api/toggle_zones")
        assert state.show_zones is not before


class TestSetSource:

    def test_valid_source_returns_200(self, client):
        r = client.post("/api/set_source", json={"source": "input/test.mp4"})
        assert r.status_code == 200

    def test_valid_source_stored_in_state(self, client):
        client.post("/api/set_source", json={"source": "input/test.mp4"})
        assert state.selected_source == "input/test.mp4"

    def test_webcam_index_accepted_as_source(self, client):
        r = client.post("/api/set_source", json={"source": "0"})
        assert r.status_code == 200

    def test_missing_source_field_returns_400(self, client):
        r = client.post("/api/set_source", json={})
        assert r.status_code == 400


class TestStartStop:

    def test_start_without_source_returns_error(self, client):
        state.selected_source = None
        r = client.post("/api/start")
        assert r.status_code in (400, 422)

    def test_stop_when_idle_returns_200(self, client):
        assert client.post("/api/stop").status_code == 200

    def test_stop_response_is_json(self, client):
        r = client.post("/api/stop")
        assert r.content_type == "application/json"


class TestApiSources:

    def test_sources_returns_200(self, client):
        assert client.get("/api/sources").status_code == 200

    def test_sources_response_is_json(self, client):
        r = client.get("/api/sources")
        assert r.content_type == "application/json"

    def test_sources_contains_files_key(self, client):
        data = client.get("/api/sources").get_json()
        assert "files" in data

class TestSetSourceBlocked:

    def test_set_source_blocked_when_running(self, client):
        state.stats["running"] = True
        r = client.post("/api/set_source", json={"source": "input/test.mp4"})
        assert r.status_code == 400

    def test_set_source_blocked_response_is_json(self, client):
        state.stats["running"] = True
        r = client.post("/api/set_source", json={"source": "x"})
        assert r.content_type == "application/json"


class TestUploadEndpoint:

    def test_upload_no_file_returns_400(self, client):
        r = client.post("/api/upload")
        assert r.status_code == 400

    def test_upload_unsupported_format_returns_400(self, client):
        from io import BytesIO
        data = {"file": (BytesIO(b"data"), "video.txt")}
        r = client.post("/api/upload",
                        data=data,
                        content_type="multipart/form-data")
        assert r.status_code == 400

    def test_upload_blocked_when_running(self, client):
        state.stats["running"] = True
        r = client.post("/api/upload")
        assert r.status_code == 400

    def test_upload_response_is_json(self, client):
        r = client.post("/api/upload")
        assert r.content_type == "application/json"


class TestPreviewEndpoints:

    def test_preview_start_no_source_returns_400(self, client):
        r = client.post("/api/preview/start")
        assert r.status_code == 400

    def test_preview_start_returns_json(self, client):
        r = client.post("/api/preview/start")
        assert r.content_type == "application/json"

    def test_preview_start_when_tracking_active_returns_200(self, client):
        state.stats["running"] = True
        state.selected_source = "0"
        r = client.post("/api/preview/start")
        assert r.status_code == 200
        assert r.get_json().get("status") == "tracking_active"

    def test_preview_stop_returns_200(self, client):
        assert client.post("/api/preview/stop").status_code == 200

    def test_preview_stop_is_json(self, client):
        r = client.post("/api/preview/stop")
        assert r.content_type == "application/json"


class TestSummaryEndpoint:

    def test_summary_returns_200(self, client):
        assert client.get("/api/summary").status_code == 200

    def test_summary_is_json(self, client):
        assert "application/json" in client.get("/api/summary").content_type

    def test_summary_empty_when_no_analytics(self, client):
        state.analytics = None
        assert client.get("/api/summary").get_json() == {}


class TestScreenshotEndpoint:

    def test_screenshot_no_frame_returns_400(self, client):
        state.frame_bytes = None
        state.run_dir     = None
        r = client.post("/api/screenshot")
        assert r.status_code == 400

    def test_screenshot_response_is_json(self, client):
        state.frame_bytes = None
        r = client.post("/api/screenshot")
        assert r.content_type == "application/json"


class TestDownloadEndpoints:

    def test_download_csv_no_session_returns_400(self, client):
        state.run_dir = None
        assert client.get("/api/download/csv").status_code == 400

    def test_download_csv_response_is_json_on_error(self, client):
        state.run_dir = None
        r = client.get("/api/download/csv")
        assert r.content_type == "application/json"

    def test_download_heatmap_no_session_returns_400(self, client):
        state.run_dir = None
        assert client.get("/api/download/heatmap").status_code == 400

    def test_download_timeline_no_session_returns_400(self, client):
        state.run_dir = None
        assert client.get("/api/download/timeline").status_code == 400