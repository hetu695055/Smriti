const LABEL_COLORS = {
  fire_explosion: "#ef4444",
  fight: "#f97316",
  weapon_shooting: "#dc2626",
  robbery_theft: "#eab308",
  accident: "#8b5cf6",
  stampede_crowd: "#ec4899",
  vandalism_arrest: "#06b6d4",
  normal: "#22c55e",
};

const PRIO_COLORS = {
  P0: "#ef4444",
  P1: "#f59e0b",
  P2: "#38bdf8",
  P3: "#475569",
};

let currentVideoId = null;
let currentReport = null;
let currentEvents = [];

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `HTTP ${res.status}`);
  }
  return res.json();
}

function fmtMB(bytes) {
  return (Number(bytes || 0) / (1024 * 1024)).toFixed(2) + " MB";
}

function fmtHMS(sec) {
  const s = Math.max(0, Math.round(Number(sec || 0)));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function switchTab(tabId) {
  document.querySelectorAll(".tab").forEach((b) => {
    const isActive = b.dataset.tab === tabId;
    b.classList.toggle("active", isActive);
    b.setAttribute("aria-selected", String(isActive));
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
}

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// Dropzone UX
const fileInput = document.getElementById("videoFile");
const dropzone = document.getElementById("dropzone");
const dropzoneLabel = document.getElementById("dropzoneLabel");

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) {
    const f = fileInput.files[0];
    dropzoneLabel.textContent = `${f.name} (${fmtMB(f.size)})`;
  } else {
    dropzoneLabel.textContent = "Choose or drop video file";
  }
});

["dragenter", "dragover"].forEach((evtName) => {
  dropzone.addEventListener(evtName, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((evtName) => {
  dropzone.addEventListener(evtName, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});

dropzone.addEventListener("drop", (e) => {
  if (e.dataTransfer?.files?.length) {
    fileInput.files = e.dataTransfer.files;
    fileInput.dispatchEvent(new Event("change"));
  }
});

// Upload with progress + polling
document.getElementById("uploadForm").addEventListener("submit", (e) => {
  e.preventDefault();
  if (!fileInput.files.length) return;

  const wrap = document.getElementById("uploadProgressWrap");
  const stageEl = document.getElementById("progressStage");
  const pctEl = document.getElementById("progressPct");
  const fillEl = document.getElementById("progressFill");
  const etaEl = document.getElementById("progressEta");
  wrap.classList.remove("hidden");
  etaEl.textContent = "";

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/videos");
  xhr.upload.onprogress = (ev) => {
    if (ev.lengthComputable) {
      const pct = Math.round((ev.loaded / ev.total) * 100);
      stageEl.textContent = "Uploading video...";
      pctEl.textContent = pct + "%";
      fillEl.style.width = pct + "%";
    }
  };
  xhr.onload = () => {
    if (xhr.status >= 200 && xhr.status < 300) {
      const data = JSON.parse(xhr.responseText);
      pollJob(data.job_id, data.video_id);
    } else {
      stageEl.textContent = "Upload failed: " + xhr.responseText;
    }
  };
  xhr.send(formData);
});

async function pollJob(jobId, videoId, onComplete = null) {
  const wrap = document.getElementById("uploadProgressWrap");
  const stageEl = document.getElementById("progressStage");
  const pctEl = document.getElementById("progressPct");
  const fillEl = document.getElementById("progressFill");
  const etaEl = document.getElementById("progressEta");
  wrap.classList.remove("hidden");

  const timer = setInterval(async () => {
    try {
      const job = await api(`/jobs/${jobId}`);
      stageEl.textContent = `Stage: ${job.stage}`;
      pctEl.textContent = `${Math.round(job.progress)}%`;
      fillEl.style.width = `${job.progress}%`;
      etaEl.textContent = job.eta_seconds != null ? `ETA: ${job.eta_seconds.toFixed(1)}s` : "";

      if (job.status === "completed") {
        clearInterval(timer);
        await refreshVideos();
        if (onComplete) await onComplete();
        else await selectVideo(videoId);
      } else if (job.status === "failed") {
        clearInterval(timer);
        stageEl.textContent = `Failed: ${job.error}`;
      }
    } catch (_) {
      clearInterval(timer);
    }
  }, 1000);
}

async function refreshVideos() {
  const videos = await api("/videos");
  const listEl = document.getElementById("videoList");
  const countBadge = document.getElementById("videoCountBadge");
  countBadge.textContent = String(videos.length);
  listEl.innerHTML = "";

  if (!videos.length) {
    listEl.innerHTML = '<p class="muted empty-hint">No videos processed yet.</p>';
    return;
  }

  videos.forEach((v) => {
    const div = document.createElement("div");
    div.className = "video-item" + (v.id === currentVideoId ? " active" : "");
    div.innerHTML = `
      <div class="video-item-top">
        <span class="video-filename" title="${escapeHtml(v.filename)}">${escapeHtml(v.filename)}</span>
        <span class="tier-badge tier-${escapeHtml(v.tier)}">${escapeHtml(v.tier)}</span>
      </div>
      <div class="meta mono">${fmtHMS(v.duration)} &bull; ${v.num_events} events &bull; ${fmtMB(v.size_bytes)}</div>
    `;
    div.onclick = () => selectVideo(v.id);
    listEl.appendChild(div);
  });
}

function renderSummaryStrip() {
  const summaryEl = document.getElementById("summaryCard");
  if (!currentReport) {
    summaryEl.innerHTML = `
      <div class="summary-empty">
        <span>Select a processed video from the left panel or upload new CCTV footage to begin review.</span>
      </div>
    `;
    return;
  }

  const r = currentReport;
  const rep = r.compression_report;
  const resInfo = r.width && r.height ? `${r.width}×${r.height}` : "Original";
  const fpsInfo = r.fps ? `${Number(r.fps).toFixed(1)} fps` : "";
  const codecInfo = r.codec ? r.codec.toUpperCase() : "";
  const techSub = [resInfo, fpsInfo, codecInfo].filter(Boolean).join(" • ");

  const compHeadline = rep ? `${rep.pct_saved}% saved` : fmtMB(r.size_bytes);
  const compSub = rep
    ? `${fmtMB(rep.original_size_bytes)} → ${fmtMB(rep.compressed_size_bytes)}`
    : "Not yet compressed";

  summaryEl.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Active Feed</div>
      <div class="kpi-value" title="${escapeHtml(r.filename)}">${escapeHtml(r.filename)}</div>
      <div class="kpi-sub">${escapeHtml(techSub)} &bull; <span class="tier-badge tier-${escapeHtml(r.tier)}">${escapeHtml(r.tier)}</span></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Detected Incidents</div>
      <div class="kpi-value mono">${r.num_events}</div>
      <div class="kpi-sub">Abnormal time: <span class="mono">${r.abnormal_pct}%</span></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Footage Duration</div>
      <div class="kpi-value mono">${fmtHMS(r.duration)}</div>
      <div class="kpi-sub">Abnormal: <span class="mono">${Number(r.abnormal_duration_sec || 0).toFixed(1)}s</span></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Storage &amp; Compression</div>
      <div class="kpi-value mono" style="${rep ? "color:#22c55e" : ""}">${compHeadline}</div>
      <div class="kpi-sub mono">${compSub}</div>
    </div>
  `;
}

async function selectVideo(videoId) {
  currentVideoId = videoId;
  await refreshVideos();
  currentReport = await api(`/videos/${videoId}/report`);
  const evtResp = await api(`/videos/${videoId}/events`);
  currentEvents = evtResp.events || [];

  renderSummaryStrip();

  const player = document.getElementById("videoPlayer");
  player.src = `/videos/${videoId}/stream`;

  renderEventTimeline();
  renderEventsList();
  renderCompressionPanel();
}

function renderEventTimeline() {
  const bar = document.getElementById("eventTimeline");
  const legendEl = document.getElementById("timelineLegend");
  bar.innerHTML = "";
  legendEl.innerHTML = "";

  const dur = Math.max(0.1, Number(currentReport?.duration || 1));
  const seenLabels = new Set();

  currentEvents.forEach((evt) => {
    seenLabels.add(evt.label);
    const seg = document.createElement("div");
    seg.className = "timeline-seg";
    const leftPct = (evt.start / dur) * 100;
    const widthPct = Math.max(1.2, ((evt.end - evt.start) / dur) * 100);
    seg.style.left = leftPct + "%";
    seg.style.width = widthPct + "%";
    seg.style.background = LABEL_COLORS[evt.label] || "#f97316";
    seg.title = `${evt.label} (${evt.start_hms} -> ${evt.end_hms}, conf ${(evt.confidence * 100).toFixed(0)}%)`;
    seg.onclick = () => seekVideo(evt.start);
    bar.appendChild(seg);
  });

  if (seenLabels.size === 0) {
    legendEl.innerHTML = '<span class="muted">No abnormal segments detected</span>';
  } else {
    seenLabels.forEach((label) => {
      const color = LABEL_COLORS[label] || "#f97316";
      const item = document.createElement("span");
      item.className = "legend-item";
      item.innerHTML = `<i class="swatch" style="background:${color}"></i>${escapeHtml(label)}`;
      legendEl.appendChild(item);
    });
  }
}

function renderEventsList() {
  const labelQ = document.getElementById("labelFilter").value.trim().toLowerCase();
  const minConf = parseFloat(document.getElementById("confSlider").value);
  const list = document.getElementById("eventsList");
  const countBadge = document.getElementById("eventsCountLabel");
  list.innerHTML = "";

  const filtered = currentEvents.filter((e) => {
    if (e.confidence < minConf) return false;
    if (labelQ) {
      const hay = [e.label, ...(e.keywords || [])].join(" ").toLowerCase();
      if (!hay.includes(labelQ)) return false;
    }
    return true;
  });

  countBadge.textContent =
    filtered.length === currentEvents.length
      ? String(currentEvents.length)
      : `${filtered.length} / ${currentEvents.length}`;

  if (!filtered.length) {
    list.innerHTML = '<p class="muted empty-hint">No matching events for the current filter.</p>';
    return;
  }

  filtered.forEach((evt) => {
    const card = document.createElement("div");
    card.className = "event-card";
    const color = LABEL_COLORS[evt.label] || "#f97316";
    const confPct = (evt.confidence * 100).toFixed(1);
    card.innerHTML = `
      <img src="/events/${evt.uid}/thumbnail" alt="${escapeHtml(evt.label)}" onerror="this.style.visibility='hidden'" />
      <div>
        <div class="event-top">
          <span class="chip" style="background:${color}">${escapeHtml(evt.label)}</span>
          <strong class="mono">${escapeHtml(evt.start_hms)} &rarr; ${escapeHtml(evt.end_hms)}</strong>
          <span class="conf-pill mono">${confPct}% conf</span>
        </div>
        <div class="meta">Keywords: ${escapeHtml((evt.keywords || []).join(", ") || "none")}</div>
      </div>
      <div class="event-actions">
        <a class="btn sm" href="/events/${evt.uid}/clip" target="_blank" onclick="event.stopPropagation()">Clip</a>
      </div>
    `;
    card.onclick = () => seekVideo(evt.start);
    list.appendChild(card);
  });
}

function seekVideo(sec) {
  const player = document.getElementById("videoPlayer");
  player.currentTime = Math.max(0, Number(sec));
  player.play().catch(() => {});
}

document.getElementById("labelFilter").addEventListener("input", renderEventsList);
document.getElementById("confSlider").addEventListener("input", (e) => {
  document.getElementById("confVal").textContent = Number(e.target.value).toFixed(2);
  renderEventsList();
});

// Global search across all tiers
async function runGlobalSearch() {
  const q = document.getElementById("globalSearchInput").value.trim();
  const data = await api(`/search?q=${encodeURIComponent(q)}`);
  const box = document.getElementById("globalSearchResults");
  box.innerHTML = "";

  if (!data.results.length) {
    box.innerHTML = '<p class="muted empty-hint">No matching events found.</p>';
    return;
  }

  data.results.forEach((r) => {
    const div = document.createElement("div");
    div.className = "search-item";
    div.innerHTML = `
      <div class="video-item-top">
        <strong>${escapeHtml(r.label)}</strong>
        <span class="tier-badge tier-${escapeHtml(r.tier)}">${escapeHtml(r.tier)}</span>
      </div>
      <div class="meta mono">${escapeHtml(r.start_hms)} &rarr; ${escapeHtml(r.end_hms)} &bull; conf ${(r.confidence * 100).toFixed(0)}%</div>
      <div class="meta">${escapeHtml(r.filename)}</div>
      ${r.retrieval_note ? `<div class="meta" style="color:#93c5fd">${escapeHtml(r.retrieval_note)}</div>` : ""}
    `;
    div.onclick = async () => {
      switchTab("playerTab");
      await selectVideo(r.video_id);
      seekVideo(r.start);
    };
    box.appendChild(div);
  });
}

document.getElementById("globalSearchBtn").addEventListener("click", runGlobalSearch);
document.getElementById("globalSearchInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    runGlobalSearch();
  }
});
document.querySelectorAll(".quick-tag").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("globalSearchInput").value = btn.dataset.query;
    runGlobalSearch();
  });
});

// Compression
document.getElementById("runCompressBtn").addEventListener("click", async () => {
  if (!currentVideoId) return;
  const profile = document.getElementById("compressProfile").value;
  const encoder = document.getElementById("compressEncoder").value;
  const res = await api(`/videos/${currentVideoId}/compress?profile=${profile}&encoder=${encoder}`, {
    method: "POST",
  });
  pollJob(res.job_id, currentVideoId, async () => {
    await selectVideo(currentVideoId);
  });
});

async function renderCompressionPanel() {
  const metricsEl = document.getElementById("compressMetrics");
  const sizeWrap = document.getElementById("sizeComparisonWrap");
  const alertEl = document.getElementById("compressAlert");
  const prioBar = document.getElementById("priorityTimeline");
  const prioTable = document.getElementById("priorityTableWrap");
  const dlBtn = document.getElementById("downloadCompressedBtn");
  const cmpGrid = document.getElementById("frameCompareGrid");

  metricsEl.innerHTML = "";
  sizeWrap.innerHTML = "";
  sizeWrap.classList.add("hidden");
  prioBar.innerHTML = "";
  prioTable.innerHTML = "";
  cmpGrid.innerHTML = '<p class="muted empty-hint">Run Smart Compression to generate side-by-side frame comparisons.</p>';
  alertEl.classList.add("hidden");
  dlBtn.classList.add("hidden");

  const rep = currentReport?.compression_report;
  if (!rep) {
    metricsEl.innerHTML = '<p class="muted empty-hint" style="grid-column:1/-1">Run Smart Compression on the selected video to inspect size savings, priority breakdown, VMAF/SSIM/PSNR, and re-detection proof.</p>';
    return;
  }

  dlBtn.href = `/videos/${currentVideoId}/compressed`;
  dlBtn.classList.remove("hidden");

  alertEl.classList.remove("hidden", "danger", "ok");
  if (rep.too_aggressive) {
    alertEl.classList.add("danger");
    alertEl.textContent = rep.warning || "WARNING: Compression profile too aggressive!";
  } else {
    alertEl.classList.add("ok");
    alertEl.textContent = `Verified safe: Incident quality preserved and re-detection recall = ${((rep.redetection?.recall ?? 1) * 100).toFixed(1)}%`;
  }

  metricsEl.innerHTML = `
    <div class="metric-box"><div class="muted">Original Size</div><div class="val mono">${fmtMB(rep.original_size_bytes)}</div></div>
    <div class="metric-box"><div class="muted">Compressed Size</div><div class="val mono">${fmtMB(rep.compressed_size_bytes)}</div></div>
    <div class="metric-box"><div class="muted">Storage Saved</div><div class="val mono" style="color:#22c55e">${rep.pct_saved}%</div></div>
    <div class="metric-box"><div class="muted">Re-detection Recall</div><div class="val mono">${rep.redetection?.recall != null ? (rep.redetection.recall * 100).toFixed(1) + "%" : "N/A"}</div></div>
  `;

  // Visual size bars
  const origBytes = Math.max(1, Number(rep.original_size_bytes || 1));
  const compPct = Math.min(100, Math.max(2, (Number(rep.compressed_size_bytes || 0) / origBytes) * 100));
  sizeWrap.classList.remove("hidden");
  sizeWrap.innerHTML = `
    <div class="size-bar-row">
      <div class="size-bar-head"><span>Original Footage</span><span class="mono">${fmtMB(rep.original_size_bytes)} (100%)</span></div>
      <div class="size-bar-track"><div class="size-bar-fill" style="width:100%;background:#64748b"></div></div>
    </div>
    <div class="size-bar-row">
      <div class="size-bar-head"><span>Smart Compressed (H.265)</span><span class="mono">${fmtMB(rep.compressed_size_bytes)} (${compPct.toFixed(1)}%)</span></div>
      <div class="size-bar-track"><div class="size-bar-fill" style="width:${compPct.toFixed(1)}%;background:#22c55e"></div></div>
    </div>
  `;

  // Priority timeline
  const prioMap = currentReport.priority_map || [];
  const dur = Math.max(0.1, Number(currentReport.duration || 1));
  prioMap.forEach((seg) => {
    const el = document.createElement("div");
    el.className = "timeline-seg";
    el.style.left = ((seg.start / dur) * 100) + "%";
    el.style.width = Math.max(0.5, ((seg.end - seg.start) / dur) * 100) + "%";
    el.style.background = PRIO_COLORS[seg.priority] || "#64748b";
    el.title = `${seg.priority}: ${seg.start}s - ${seg.end}s (${seg.reason})`;
    prioBar.appendChild(el);
  });

  // Per-priority breakdown table
  const rows = Object.entries(rep.per_priority_breakdown || {}).map(([p, info]) => {
    const q = rep.quality_by_priority?.[p] || {};
    return `<tr>
      <td><span class="prio-pill prio-${escapeHtml(p)}">${escapeHtml(p)}</span></td>
      <td class="mono">${info.duration_sec}s</td>
      <td class="mono">${fmtMB(info.size_bytes)}</td>
      <td class="mono">${info.bitrate_kbps} kbps</td>
      <td class="mono">${q.vmaf ?? "-"}</td>
      <td class="mono">${q.ssim ?? "-"}</td>
      <td class="mono">${q.psnr ?? "-"}</td>
    </tr>`;
  }).join("");
  prioTable.innerHTML = `
    <table>
      <thead><tr><th>Priority</th><th>Duration</th><th>Size</th><th>Bitrate</th><th>VMAF</th><th>SSIM</th><th>PSNR</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;

  // Side-by-side frame viewer
  try {
    const cmp = await api(`/videos/${currentVideoId}/compare-frames`);
    const pairs = [cmp.incident_pair, cmp.routine_pair].filter(Boolean);
    if (pairs.length) {
      cmpGrid.innerHTML = "";
      pairs.forEach((pair) => {
        const card = document.createElement("div");
        card.className = "compare-card";
        card.innerHTML = `
          <div><strong>${escapeHtml(pair.label)}</strong> <span class="muted mono">@ ${pair.timestamp}s</span></div>
          <div class="compare-pair">
            <div><div class="muted">Original</div><img src="${pair.original}" alt="Original frame" /></div>
            <div><div class="muted">Compressed</div><img src="${pair.compressed}" alt="Compressed frame" /></div>
          </div>
        `;
        cmpGrid.appendChild(card);
      });
    }
  } catch (_) {}
}

// Storage tiers
async function refreshTiers() {
  const data = await api("/storage/tiers");
  const grid = document.getElementById("tiersGrid");
  grid.innerHTML = "";
  Object.entries(data.tiers || {}).forEach(([name, info]) => {
    const card = document.createElement("div");
    card.className = "tier-card";
    card.innerHTML = `
      <div class="video-item-top">
        <span class="tier-badge tier-${escapeHtml(name)}">${escapeHtml(name)}</span>
        <strong class="mono">${info.video_count} videos</strong>
      </div>
      <div class="val mono" style="font-size:20px;font-weight:700;margin:10px 0 4px">${info.size_mb} MB</div>
      <div class="muted">${escapeHtml(info.retrieval_note || "Instant search & playback")}</div>
    `;
    grid.appendChild(card);
  });
}

document.getElementById("runTieringBtn").addEventListener("click", async () => {
  const sim = document.getElementById("simAgeDays").value;
  const q = sim !== "" ? `?simulated_age_days=${encodeURIComponent(sim)}` : "";
  await api(`/storage/run-tiering${q}`, { method: "POST" });
  await refreshTiers();
  await refreshVideos();
  if (currentVideoId) await selectVideo(currentVideoId);
});

refreshVideos();
refreshTiers();
