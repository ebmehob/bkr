// ── State ─────────────────────────────────────────────────────────────

let pollId        = null;
let summaryPollId = null;
let maxVisit      = 1;
let currentSrc    = "";
let previewActive = false;
let wasRunning    = false;
let toastTimer    = null;

// ── Occupancy sparkline ───────────────────────────────────────────────

const OCC_HISTORY_MAX = 90;
let   occHistory      = [];

function pushOccupancy(count) {
    occHistory.push(count);
    if (occHistory.length > OCC_HISTORY_MAX) occHistory.shift();
    drawSparkline();
}

function drawSparkline() {
    const canvas = document.getElementById("occ-chart");
    if (!canvas) return;

    canvas.width  = canvas.offsetWidth || 268;
    const ctx = canvas.getContext("2d");
    const W   = canvas.width;
    const H   = canvas.height;

    ctx.clearRect(0, 0, W, H);
    if (occHistory.length < 2) return;

    const maxVal = Math.max(...occHistory, 1);
    const step   = W / (occHistory.length - 1);
    const pad    = 4;
    const toY    = v => H - pad - (v / maxVal) * (H - pad * 2);

    // average dashed line
    const avg  = occHistory.reduce((a, b) => a + b, 0) / occHistory.length;
    const avgY = toY(avg);
    ctx.save();
    ctx.strokeStyle = "#2d3148";
    ctx.lineWidth   = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(0, avgY);
    ctx.lineTo(W, avgY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    // filled area
    ctx.beginPath();
    occHistory.forEach((v, i) => {
        i === 0 ? ctx.moveTo(i * step, toY(v))
                : ctx.lineTo(i * step, toY(v));
    });
    ctx.lineTo((occHistory.length - 1) * step, H);
    ctx.lineTo(0, H);
    ctx.closePath();
    ctx.fillStyle = "rgba(59,130,246,0.12)";
    ctx.fill();

    // line
    ctx.beginPath();
    occHistory.forEach((v, i) => {
        i === 0 ? ctx.moveTo(i * step, toY(v))
                : ctx.lineTo(i * step, toY(v));
    });
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth   = 1.5;
    ctx.lineJoin    = "round";
    ctx.stroke();

    document.getElementById("occ-min").textContent = 0;
    document.getElementById("occ-max").textContent = maxVal;
}

// ── Preview ───────────────────────────────────────────────────────────

function togglePreview() {
    previewActive ? stopPreview() : startPreview();
}

async function startPreview() {
    if (!currentSrc) { toast("⚠ Select a source first"); return; }
    const r = await fetch("/api/preview/start", { method: "POST" });
    const d = await r.json();
    if (d.error) { toast("⚠ " + d.error); return; }
    if (d.status === "preview_started") {
        previewActive = true;
        const btn = document.getElementById("b-preview");
        btn.classList.add("on");
        btn.textContent = "👁 Stop Preview";
        toast("Preview ▶ " + currentSrc.split("/").pop());
    }
}

async function stopPreview() {
    await fetch("/api/preview/stop", { method: "POST" });
    previewActive = false;
    const btn = document.getElementById("b-preview");
    btn.classList.remove("on");
    btn.textContent = "👁 Preview";
    toast("Preview stopped");
}

// ── Source management ─────────────────────────────────────────────────

async function loadSources() {
    const r = await fetch("/api/sources");
    const d = await r.json();
    currentSrc = d.current || "";
    renderSources(d.files, d.webcams, d.current);
    updateBadge(d.current);
}

function renderSources(files, webcams, current) {
    const el    = document.getElementById("source-list");
    const items = [];
    webcams.forEach(w => items.push(sourceItem(w.path, "📷", w.name, "Webcam", current)));
    files.forEach(f   => items.push(sourceItem(f.path, "🎬", f.name, f.size,   current)));
    el.innerHTML = items.length
        ? items.join("")
        : '<div class="empty">No video files in input/ folder</div>';
}

function sourceItem(path, icon, name, meta, current) {
    const active = path === current ? "active" : "";
    const esc    = path.replace(/"/g, "&quot;");
    return `
        <div class="source-item ${active}" onclick="selectSource('${esc}')">
            <span class="icon">${icon}</span>
            <div class="info">
                <div class="name">${name}</div>
                <div class="meta">${meta}</div>
            </div>
            <span class="check">✓</span>
        </div>`;
}

async function selectSource(path) {
    const r = await fetch("/api/set_source", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify({ source: path }),
    });
    const d = await r.json();
    if (d.error) { toast("⚠ " + d.error); return; }
    currentSrc = path;
    updateBadge(path);
    loadSources();
    toast("Source: " + path.split("/").pop());
    startPreview();
}

function updateBadge(src) {
    const el = document.getElementById("source-badge");
    el.textContent = !src          ? "No source selected"
                   : src.match(/^\d+$/) ? `Webcam ${src}`
                   : src.split("/").pop();
}

// ── File upload ───────────────────────────────────────────────────────

function handleDrop(e) {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f) uploadFile(f);
}

async function uploadFile(file) {
    if (!file) return;

    const prog = document.getElementById("upload-progress");
    const bar  = document.getElementById("upload-bar");
    prog.style.display = "block";
    bar.style.width    = "0%";

    const fd   = new FormData();
    fd.append("file", file);

    let pct  = 0;
    const tick = setInterval(() => {
        pct = Math.min(pct + 8, 85);
        bar.style.width = pct + "%";
    }, 120);

    try {
        const r = await fetch("/api/upload", { method: "POST", body: fd });
        const d = await r.json();
        clearInterval(tick);
        if (d.error) {
            bar.style.background = "#dc2626";
            toast("⚠ " + d.error);
        } else {
            bar.style.width = "100%";
            toast(`Uploaded: ${d.name}`);
            currentSrc = d.path;
            updateBadge(d.path);
            loadSources();
        }
    } catch (e) {
        clearInterval(tick);
        toast("Upload failed");
    }

    setTimeout(() => {
        prog.style.display   = "none";
        bar.style.width      = "0%";
        bar.style.background = "#3b82f6";
    }, 1500);
}

// ── Tracking control ──────────────────────────────────────────────────

async function apiStart() {
    if (!currentSrc) { toast("⚠ Select a source first"); return; }

    const r = await fetch("/api/start", { method: "POST" });
    const d = await r.json();
    if (d.error) { toast("⚠ " + d.error); return; }

    if (d.status === "started" || d.status === "already_running") {
        previewActive = false;
        const btn = document.getElementById("b-preview");
        btn.classList.remove("on");
        btn.textContent = "👁 Preview";

        occHistory = [];
        drawSparkline();

        setRunning(true);
        wasRunning = true;
        startPoll();
        startSummaryPoll();
        toast("Tracking started ▶");
    }
}

async function apiStop() {
    await fetch("/api/stop", { method: "POST" });
    wasRunning = false;
    setRunning(false);
    stopPoll();
    stopSummaryPoll();
    occHistory = [];
    drawSparkline();
    toast("Stopping — saving outputs…");
    setTimeout(startPreview, 2500);
    setTimeout(fetchSummary, 3000);
}

async function apiToggle(what) {
    const r   = await fetch(`/api/toggle_${what}`, { method: "POST" });
    const d   = await r.json();
    const val = d[what];
    const id  = what === "heatmap" ? "b-heat" : "b-zones";
    document.getElementById(id).classList.toggle("on", val);
    toast(`${what.charAt(0).toUpperCase() + what.slice(1)} ${val ? "ON" : "OFF"}`);
}

async function apiScreenshot() {
    const r = await fetch("/api/screenshot", { method: "POST" });
    const d = await r.json();
    toast(d.saved ? `Snapshot → ${d.saved}` : "No frame yet");
}

function dl(type) {
    window.location.href = `/api/download/${type}`;
    toast(`Downloading ${type}…`);
}

// ── Stats polling ─────────────────────────────────────────────────────

function startPoll() { if (!pollId) pollId = setInterval(fetchStats, 1000); }
function stopPoll()  { clearInterval(pollId); pollId = null; }

async function fetchStats() {
    try {
        const r = await fetch("/api/stats");
        const d = await r.json();
        renderStats(d);
    } catch (e) {}
}

function renderStats(d) {
    document.getElementById("m-now").textContent    = d.people_now   ?? 0;
    document.getElementById("m-unique").textContent = d.unique_total ?? 0;
    document.getElementById("m-frames").textContent = d.frame_count  ?? 0;
    document.getElementById("m-fps").textContent    = d.avg_fps      ?? 0;

    pushOccupancy(d.people_now ?? 0);
    document.getElementById("dot").classList.toggle("live", d.running);

    // Natural video end
    if (wasRunning && !d.running && pollId) {
        stopPoll();
        stopSummaryPoll();
        setRunning(false);
        wasRunning = false;
        occHistory = [];
        drawSparkline();
        toast("✅ Video ended — outputs saved");
        setTimeout(fetchSummary, 3000);
    }
    wasRunning = d.running;

    renderZones(d.zones   || {});
    renderAlerts(d.alerts || []);
}

function renderZones(zones) {
    const el      = document.getElementById("zones");
    const entries = Object.entries(zones);
    if (!entries.length) {
        el.innerHTML = '<div class="empty">No data yet</div>';
        return;
    }
    maxVisit     = Math.max(1, ...entries.map(([, z]) => z.total));
    el.innerHTML = entries.map(([name, z]) => {
        const pct  = Math.round(z.total / maxVisit * 100);
        const nowH = z.current > 0
            ? `<span class="zone-now">${z.current} · </span>` : "";
        return `
            <div class="zone-row">
                <div class="zone-top">
                    <span class="zone-name">${name}</span>
                    <span class="zone-meta">${nowH}${z.total} visits</span>
                </div>
                <div class="bar-bg">
                    <div class="bar-fill" style="width:${pct}%"></div>
                </div>
            </div>`;
    }).join("");
}

function renderAlerts(alerts) {
    const el     = document.getElementById("alerts");
    el.innerHTML = alerts.length
        ? alerts.map(a => `<div class="alert">${a}</div>`).join("")
        : '<div class="empty">No alerts</div>';
}

// ── Summary stats ─────────────────────────────────────────────────────

function startSummaryPoll() {
    if (!summaryPollId) summaryPollId = setInterval(fetchSummary, 3000);
}
function stopSummaryPoll() { clearInterval(summaryPollId); summaryPollId = null; }

async function fetchSummary() {
    try {
        const r = await fetch("/api/summary");
        const d = await r.json();
        renderSummary(d);
    } catch (e) {}
}

function renderSummary(d) {
    const pk = d.peak_occupancy || {};
    document.getElementById("s-peak").textContent = pk.count        ?? "—";
    document.getElementById("s-avg").textContent  = d.avg_occupancy ?? "—";

    const lbl = document.getElementById("s-peak-label");
    if (pk.elapsed_sec > 0) {
        const m = Math.floor(pk.elapsed_sec / 60);
        const s = Math.floor(pk.elapsed_sec % 60);
        lbl.textContent = `Peak reached at ${m}m ${s}s into session`;
    } else {
        lbl.textContent = "";
    }

    renderZoneDwell(d.zone_dwell      || {});
    renderZoneFlow (d.top_transitions || {});
}

function renderZoneDwell(dwell) {
    const el      = document.getElementById("zone-dwell");
    const entries = Object.entries(dwell);
    if (!entries.length) {
        el.innerHTML = '<div class="empty">No data yet</div>';
        return;
    }
    entries.sort((a, b) => b[1].visits - a[1].visits);
    el.innerHTML = entries.map(([zone, info]) => `
        <div class="dwell-row">
            <span class="dwell-zone">${zone}</span>
            <div class="dwell-stats">
                <span class="dwell-avg">${info.avg}s avg</span>
                <span class="dwell-meta">${info.visits}v · max ${info.max}s</span>
            </div>
        </div>`
    ).join("");
}

function renderZoneFlow(transitions) {
    const el      = document.getElementById("zone-flow");
    const entries = Object.entries(transitions);
    if (!entries.length) {
        el.innerHTML = '<div class="empty">No transitions yet</div>';
        return;
    }
    const maxCount = Math.max(...entries.map(([, c]) => c), 1);
    el.innerHTML   = entries.map(([label, count]) => {
        const pct = Math.round(count / maxCount * 100);
        return `
            <div class="flow-row">
                <span class="flow-label">${label}</span>
                <div class="flow-bar-bg">
                    <div class="flow-bar-fill" style="width:${pct}%"></div>
                </div>
                <span class="flow-count">${count}</span>
            </div>`;
    }).join("");
}

// ── UI helpers ────────────────────────────────────────────────────────

function setRunning(on) {
    document.getElementById("b-start").disabled = on;
    document.getElementById("b-stop").disabled  = !on;
    document.getElementById("dot").classList.toggle("live", on);
}

function toast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2800);
}

// ── Init ──────────────────────────────────────────────────────────────

loadSources();