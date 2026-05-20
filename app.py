"""
Flask web wrapper for the Supermarket Tracker.
Run:  python app.py
Open: http://localhost:5000
"""

import time
import threading
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, send_file, request

from analytics  import Analytics
from config     import Config
from tracker    import PersonTracker
from visualizer import Visualizer
from zones      import ZoneManager


app = Flask(__name__)
cfg = Config()

INPUT_DIR = Path("input")
INPUT_DIR.mkdir(exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


# ──────────────────────────────────────────────────────────────────────
# Shared state
# ──────────────────────────────────────────────────────────────────────

class AppState:
    def __init__(self):
        self.lock        = threading.Lock()
        self._stop_event = threading.Event()
        self.thread      = None

        self.frame_bytes: bytes      = None
        self.last_frame:  np.ndarray = None

        self.show_heatmap = False
        self.show_zones   = True

        self.analytics: Analytics   = None
        self.zone_mgr:  ZoneManager = None
        self.run_dir:   Path        = None

        # ── Source selection ──────────────────────────────────────────
        self.selected_source: str = str(cfg.SOURCE)

        self.stats = {
            "running":      False,
            "frame_count":  0,
            "people_now":   0,
            "unique_total": 0,
            "avg_fps":      0.0,
            "zones":        {},
            "alerts":       [],
            "source":       str(cfg.SOURCE),
        }

        self._preview_stop  = threading.Event()
        self.preview_thread: threading.Thread = None


state = AppState()


# ──────────────────────────────────────────────────────────────────────
# Source helpers
# ──────────────────────────────────────────────────────────────────────

def list_video_files() -> list[dict]:
    files = []
    for p in sorted(INPUT_DIR.iterdir()):
        if p.suffix.lower() in VIDEO_EXTENSIONS:
            files.append({
                "name":  p.name,
                "path":  str(p),
                "size":  f"{p.stat().st_size / 1_048_576:.1f} MB",
            })
    return files


def detect_webcams(max_index: int = 4) -> list[dict]:
    cams = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cams.append({"name": f"Webcam {i}", "path": str(i)})
            cap.release()
    return cams


# ──────────────────────────────────────────────────────────────────────
# Tracking thread
# ──────────────────────────────────────────────────────────────────────

def tracking_loop(source: str):
    run_dir = Path("output") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── Fix: pass YAML string, not cfg object ─────────────────────────
    tracker_cfg = getattr(cfg, "TRACKER_CFG", "bytetrack.yaml")
    tracker     = PersonTracker(cfg.MODEL_PATH, cfg.CONFIDENCE,
                                cfg.IOU_THRESHOLD, cfg.DEVICE,
                                tracker_cfg)

    analytics  = Analytics(
        cfg.DWELL_ALERT_SECONDS,
        cfg.MAX_PEOPLE_ALERT,
        getattr(cfg, "HEATMAP_BLOB_FACTOR", 5),
        getattr(cfg, "HEATMAP_MIN_RADIUS",  8),
    )
    visualizer = Visualizer(cfg)

    # Open source (int for webcam, str for file)
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}")
        with state.lock:
            state.stats["running"] = False
        return

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    is_file = not source.isdigit()

    zone_mgr = ZoneManager(cfg.ZONES, frame_w, frame_h)
    analytics.init_heatmap(frame_h, frame_w)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(run_dir / "annotated.mp4"), fourcc, fps_src, (frame_w, frame_h)
    )

    with state.lock:
        state.analytics = analytics
        state.zone_mgr  = zone_mgr
        state.run_dir   = run_dir
        state.stats["source"] = source

    prev_time = time.perf_counter()

    while not state._stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        tracks   = tracker.predict(frame)
        zone_map = zone_mgr.update(tracks)

        t_now     = time.perf_counter()
        fps       = 1.0 / max(t_now - prev_time, 1e-6)
        prev_time = t_now

        active = analytics.update(tracks, zone_map, fps)
        alerts = analytics.get_alerts(active, len(tracks))

        with state.lock:
            show_hm    = state.show_heatmap
            show_zones = state.show_zones

        display = frame.copy()
        if show_hm:
            display = analytics.render_heatmap_overlay(display)
        if show_zones:
            display = zone_mgr.draw(display)

        display = visualizer.draw_tracks(display, tracks, analytics)
        display = visualizer.draw_stats(display, len(tracks), analytics, alerts)

        label = f"FPS: {fps:.1f}"
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(display, label, (frame_w - tw - 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

        writer.write(display)

        _, jpeg = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 75])

        zone_stats = {
            name: {"current": z.occupants, "total": z.total_visits}
            for name, z in zone_mgr.zones.items()
        }

        with state.lock:
            state.frame_bytes = jpeg.tobytes()
            state.last_frame  = frame.copy()
            state.stats = {
                "running":      True,
                "frame_count":  analytics.frame_count,
                "people_now":   len(tracks),
                "unique_total": analytics.total_unique,
                "avg_fps":      round(analytics.get_avg_fps(), 1),
                "zones":        zone_stats,
                "alerts":       [str(a) for a in alerts[:5]],
                "source":       source,
            }

    cap.release()
    writer.release()

    with state.lock:
        lf = state.last_frame

    min_dwell = getattr(cfg, "MIN_TRACK_DWELL_SEC", 1.0)
    analytics.save_csv(str(run_dir / "analytics.csv"), min_dwell=min_dwell)
    analytics.save_heatmap_variants(last_frame=lf, out_dir=str(run_dir))

    with state.lock:
        state.stats["running"] = False

    print(f"[DONE] Results saved → {run_dir}/")

def preview_loop(source: str):
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        print(f"[PREVIEW] Cannot open: {source}")
        return

    is_file  = not source.isdigit()
    fps_src  = cap.get(cv2.CAP_PROP_FPS) or 30.0
    interval = 1.0 / max(fps_src, 1.0)

    while not state._preview_stop.is_set():
        ret, frame = cap.read()
        if not ret:
            if is_file:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with state.lock:
            # Only write if tracking hasn't taken over
            if not state.stats.get("running"):
                state.frame_bytes = jpeg.tobytes()

        time.sleep(interval)

    cap.release()


def stop_preview():
    """Signal preview thread to stop and wait for it."""
    state._preview_stop.set()
    if state.preview_thread and state.preview_thread.is_alive():
        state.preview_thread.join(timeout=3)
    state._preview_stop.clear()
    state.preview_thread = None

# ──────────────────────────────────────────────────────────────────────
# MJPEG stream
# ──────────────────────────────────────────────────────────────────────

def _placeholder() -> bytes:
    img = np.zeros((480, 854, 3), dtype=np.uint8)
    cv2.putText(img, "Select a source and press  START",
                (170, 230), cv2.FONT_HERSHEY_SIMPLEX,
                0.85, (55, 55, 55), 2, cv2.LINE_AA)
    cv2.putText(img, "Use the source panel on the right →",
                (195, 270), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (40, 40, 40), 1, cv2.LINE_AA)
    _, j = cv2.imencode(".jpg", img)
    return j.tobytes()


PLACEHOLDER = _placeholder()


def generate_frames():
    while True:
        with state.lock:
            data = state.frame_bytes or PLACEHOLDER
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
        time.sleep(0.033)


# ──────────────────────────────────────────────────────────────────────
# Routes — pages
# ──────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ──────────────────────────────────────────────────────────────────────
# Routes — source management
# ──────────────────────────────────────────────────────────────────────

@app.route("/api/sources")
def api_sources():
    return jsonify({
        "files":   list_video_files(),
        "webcams": detect_webcams(),
        "current": state.selected_source,
    })


@app.route("/api/set_source", methods=["POST"])
def api_set_source():
    with state.lock:
        running = state.stats.get("running", False)
    if running:
        return jsonify({"error": "Stop tracking before changing source"}), 400

    data   = request.get_json(force=True)
    source = str(data.get("source", "")).strip()
    if not source:
        return jsonify({"error": "No source provided"}), 400

    with state.lock:
        state.selected_source    = source
        state.stats["source"]    = source
        state.frame_bytes        = None    # clear old stream

    return jsonify({"status": "ok", "source": source})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    with state.lock:
        running = state.stats.get("running", False)
    if running:
        return jsonify({"error": "Stop tracking before uploading"}), 400

    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file"}), 400

    suffix = Path(f.filename).suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        return jsonify({"error": f"Unsupported format: {suffix}"}), 400

    save_path = INPUT_DIR / f.filename
    f.save(str(save_path))

    with state.lock:
        state.selected_source = str(save_path)

    return jsonify({
        "status": "uploaded",
        "path":   str(save_path),
        "name":   f.filename,
    })


# ──────────────────────────────────────────────────────────────────────
# Routes — tracking control
# ──────────────────────────────────────────────────────────────────────

@app.route("/api/start", methods=["POST"])
def api_start():
    with state.lock:
        running = state.stats.get("running", False)
        source  = state.selected_source

    if running:
        return jsonify({"status": "already_running"})

    if not source:
        return jsonify({"error": "No source selected"}), 400
    
    stop_preview()

    state._stop_event.clear()
    state.thread = threading.Thread(
        target=tracking_loop, args=(source,), daemon=True
    )
    state.thread.start()

    with state.lock:
        state.stats["running"] = True

    return jsonify({"status": "started", "source": source})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    state._stop_event.set()
    with state.lock:
        state.stats["running"] = False
    return jsonify({"status": "stopped"})

@app.route("/api/preview/start", methods=["POST"])
def api_preview_start():
    with state.lock:
        running = state.stats.get("running", False)
        source  = state.selected_source

    if running:
        return jsonify({"status": "tracking_active"})   # tracking already streams

    if not source:
        return jsonify({"error": "No source selected"}), 400

    # Restart preview (kills any existing one first)
    stop_preview()

    state._preview_stop.clear()
    state.preview_thread = threading.Thread(
        target=preview_loop, args=(source,), daemon=True
    )
    state.preview_thread.start()

    return jsonify({"status": "preview_started", "source": source})


@app.route("/api/preview/stop", methods=["POST"])
def api_preview_stop():
    stop_preview()
    with state.lock:
        state.frame_bytes = None     # revert to placeholder
    return jsonify({"status": "preview_stopped"})


@app.route("/api/toggle_heatmap", methods=["POST"])
def api_toggle_heatmap():
    with state.lock:
        state.show_heatmap = not state.show_heatmap
        val = state.show_heatmap
    return jsonify({"heatmap": val})


@app.route("/api/toggle_zones", methods=["POST"])
def api_toggle_zones():
    with state.lock:
        state.show_zones = not state.show_zones
        val = state.show_zones
    return jsonify({"zones": val})


@app.route("/api/stats")
def api_stats():
    with state.lock:
        return jsonify(state.stats)


@app.route("/api/screenshot", methods=["POST"])
def api_screenshot():
    with state.lock:
        fb      = state.frame_bytes
        run_dir = state.run_dir
    if not fb or not run_dir:
        return jsonify({"error": "No frame yet"}), 400
    path = run_dir / f"snapshot_{int(time.time())}.jpg"
    path.write_bytes(fb)
    return jsonify({"saved": str(path)})


@app.route("/api/download/csv")
def api_download_csv():
    with state.lock:
        run_dir   = state.run_dir
        analytics = state.analytics
    if not run_dir:
        return jsonify({"error": "No session"}), 400
    path = run_dir / "analytics.csv"
    if not path.exists() and analytics:
        analytics.save_csv(str(path),
                           min_dwell=getattr(cfg, "MIN_TRACK_DWELL_SEC", 1.0))
    return send_file(str(path), as_attachment=True,
                     download_name="analytics.csv") if path.exists() \
        else (jsonify({"error": "Not ready"}), 404)


@app.route("/api/download/heatmap")
def api_download_heatmap():
    with state.lock:
        run_dir   = state.run_dir
        analytics = state.analytics
        lf        = state.last_frame
    if not run_dir:
        return jsonify({"error": "No session"}), 400
    path = run_dir / "heatmap_overlay.png"
    if not path.exists() and analytics and lf is not None:
        analytics.save_heatmap_variants(last_frame=lf, out_dir=str(run_dir))
    return send_file(str(path), as_attachment=True,
                     download_name="heatmap.png") if path.exists() \
        else (jsonify({"error": "Not ready"}), 404)


# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  Supermarket Tracker — Web UI")
    print("  http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)