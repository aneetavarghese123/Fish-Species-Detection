/**
 * app.js
 * ======
 * Client application logic for Fish Detection System: Real-Time Live Fish Tracking &
 * Video Analytics Dashboard.
 */

document.addEventListener("DOMContentLoaded", () => {
  // DOM Elements
  const hwDeviceText = document.getElementById("hwDeviceText");
  const presetChipsContainer = document.getElementById("presetChipsContainer");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const fileSelectedBadge = document.getElementById("fileSelectedBadge");
  const selectedFileName = document.getElementById("selectedFileName");
  const btnClearFile = document.getElementById("btnClearFile");

  const modelSelect = document.getElementById("modelSelect");
  const modelDescription = document.getElementById("modelDescription");
  const confSlider = document.getElementById("confSlider");
  const confBadge = document.getElementById("confBadge");
  const unknownSlider = document.getElementById("unknownSlider");
  const unknownBadge = document.getElementById("unknownBadge");
  const trackingToggle = document.getElementById("trackingToggle");
  const trailsToggle = document.getElementById("trailsToggle");

  const btnToggleLiveStream = document.getElementById("btnToggleLiveStream");
  const btnLiveStreamText = document.getElementById("btnLiveStreamText");
  const btnStartProcess = document.getElementById("btnStartProcess");

  const tabLiveStream = document.getElementById("tabLiveStream");
  const tabRecordedVideo = document.getElementById("tabRecordedVideo");

  const processingOverlay = document.getElementById("processingOverlay");
  const processingStatusText = document.getElementById("processingStatusText");

  const liveStreamFeed = document.getElementById("liveStreamFeed");
  const cameraStandbyScreen = document.getElementById("cameraStandbyScreen");
  const btnStandbyStart = document.getElementById("btnStandbyStart");
  const videoPlayer = document.getElementById("videoPlayer");
  const liveIndicatorOverlay = document.getElementById("liveIndicatorOverlay");
  const liveFpsBadge = document.getElementById("liveFpsBadge");
  const btnToggleLiveCameraPanel = document.getElementById("btnToggleLiveCameraPanel");
  const liveCameraPanel = document.getElementById("liveCameraPanel");
  const liveCameraChevron = document.getElementById("liveCameraChevron");

  const playerTitle = document.getElementById("playerTitle");
  const playerTag = document.getElementById("playerTag");
  const playerActions = document.getElementById("playerActions");
  const btnDownloadMp4 = document.getElementById("btnDownloadMp4");
  const btnDownloadJson = document.getElementById("btnDownloadJson");
  const btnDownloadCsv = document.getElementById("btnDownloadCsv");

  const valFps = document.getElementById("valFps");
  const valSpeedSub = document.getElementById("valSpeedSub");
  const valUnique = document.getElementById("valUnique");
  const valUniqueSub = document.getElementById("valUniqueSub");
  const valSpecies = document.getElementById("valSpecies");
  const valConfSub = document.getElementById("valConfSub");
  const valDetections = document.getElementById("valDetections");
  const valDurationSub = document.getElementById("valDurationSub");

  const speciesCirclePrimary = document.getElementById("speciesCirclePrimary");
  const chartCenterNum = document.getElementById("chartCenterNum");
  const chartCenterLabel = document.getElementById("chartCenterLabel");
  const speciesLegendContainer = document.getElementById("speciesLegendContainer");
  const manifestTableBody = document.getElementById("manifestTableBody");

  const btnThemeToggle = document.getElementById("btnThemeToggle");
  const themeToggleText = document.getElementById("themeToggleText");
  const themeIcon = document.getElementById("themeIcon");

  function applyTheme(theme) {
    if (theme === "light") {
      document.documentElement.setAttribute("data-theme", "light");
      if (themeToggleText) themeToggleText.textContent = "Dark";
      if (themeIcon) {
        themeIcon.innerHTML = `
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
        `;
      }
    } else {
      document.documentElement.removeAttribute("data-theme");
      if (themeToggleText) themeToggleText.textContent = "Light";
      if (themeIcon) {
        themeIcon.innerHTML = `
          <circle cx="12" cy="12" r="5"></circle>
          <line x1="12" y1="1" x2="12" y2="3"></line>
          <line x1="12" y1="21" x2="12" y2="23"></line>
          <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line>
          <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line>
          <line x1="1" y1="12" x2="3" y2="12"></line>
          <line x1="21" y1="12" x2="23" y2="12"></line>
          <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line>
          <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line>
        `;
      }
    }
    localStorage.setItem("aquatic_theme", theme);
  }

  // Initialize theme from storage (default to dark)
  const savedTheme = localStorage.getItem("aquatic_theme") || "dark";
  applyTheme(savedTheme);

  if (btnThemeToggle) {
    btnThemeToggle.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
      applyTheme(current === "light" ? "dark" : "light");
    });
  }

  // State
  let currentMode = "live"; // "live" | "recorded"
  let isLiveStreaming = false;
  let livePollingInterval = null;
  let selectedPreset = "webcam";
  let userUploadedFile = null;
  let serverUploadedFilename = null;
  let presetsDataList = [];

  const modelDescriptions = {
    merged: "YOLO11 Merged Continual Model (Active Best): Fine-tuned on expanded 299-image merged dataset integrating New Data (Koi.mp4, K & T.mp4) with previous data. 82.1% mAP50, 99.6% label agreement at 50+ FPS.",
    live: "YOLO11 Merged Continual Model (Active Best): Fine-tuned on expanded 299-image merged dataset integrating New Data (Koi.mp4, K & T.mp4) with previous data. 82.1% mAP50, 99.6% label agreement at 50+ FPS.",
    previous: "Previous Fine-Tuned Model (Move 2 Baseline): Original 222-image model trained prior to New Data integration (30–60 FPS).",
    hybrid: "Move 1 Cascade: Fuses YOLO-World high-recall proposal localizer with custom Bengal fine-grained species classifier (8–20 FPS).",
    bengal: "Original Baseline: Pre-trained YOLO11x Bengal fish model with 33 freshwater species.",
  };

  // 1. Fetch System Telemetry
  fetch("/api/system")
    .then((res) => res.json())
    .then((data) => {
      if (data.cuda_available) {
        hwDeviceText.textContent = `${data.device_name} (${data.vram_total_gb} GB VRAM)`;
      } else {
        hwDeviceText.textContent = "CPU Execution Mode";
      }
    })
    .catch(() => {
      hwDeviceText.textContent = "NVIDIA GeForce RTX 2060 GPU";
    });

  // 2. Fetch Presets List (Only Live Camera kept per user requirement)
  fetch("/api/presets")
    .then((res) => res.json())
    .then((presets) => {
      presetsDataList = presets;
      presetChipsContainer.innerHTML = "";

      // Add only Live Camera option
      const webcamChip = document.createElement("button");
      webcamChip.type = "button";
      webcamChip.className = "preset-chip active";
      webcamChip.dataset.filename = "webcam";
      webcamChip.dataset.target = "Live Camera";
      webcamChip.innerHTML = `<span>📹 Live Camera</span> <small style="opacity:0.85">(USB / Camera 0)</small>`;
      webcamChip.addEventListener("click", () => {
        if (!isLiveStreaming) {
          selectPreset({
            filename: "webcam",
            target_species: "Live Camera",
            resolution: "Live Feed",
          }, true);
        } else {
          stopLiveStream();
        }
      });
      presetChipsContainer.appendChild(webcamChip);

      // Initialize camera in Standby mode by default (autoStart = false)
      selectPreset({
        filename: "webcam",
        target_species: "Live Camera",
        resolution: "Live Feed",
      }, false);
    })
    .catch((err) => {
      console.error("Failed to load presets:", err);
    });

  // Toggle live camera collapsible panel
  if (btnToggleLiveCameraPanel && liveCameraPanel) {
    btnToggleLiveCameraPanel.addEventListener("click", () => {
      const expanded = btnToggleLiveCameraPanel.getAttribute("aria-expanded") === "true";
      btnToggleLiveCameraPanel.setAttribute("aria-expanded", String(!expanded));
      liveCameraPanel.style.display = expanded ? "none" : "block";
    });
  }

  function resetDashboardToStandby() {
    valFps.textContent = "0.0 FPS";
    valSpeedSub.textContent = "Hardware: Standby";
    valUnique.textContent = "0 Individuals";
    valUniqueSub.textContent = "Awaiting video / camera stream";
    valSpecies.textContent = "None";
    valConfSub.textContent = "Sensor idle";
    valDetections.textContent = "0 BBoxes";
    valDurationSub.textContent = "0 frames (0.0s)";

    renderSpeciesBreakdown({});
    renderManifestTable([]);

    playerTitle.textContent = "Live Fish Tracking: Live Camera (Standby)";
    playerTag.textContent = "Camera Ready · Standby";
  }

  function selectPreset(preset, autoStart = false) {
    selectedPreset = preset.filename;
    userUploadedFile = null;
    serverUploadedFilename = null;
    fileSelectedBadge.style.display = "none";
    fileInput.value = "";

    document.querySelectorAll(".preset-chip").forEach((c) => {
      c.classList.toggle("active", c.dataset.filename === preset.filename);
    });

    if (preset.filename === "webcam") {
      if (!isLiveStreaming) {
        resetDashboardToStandby();
      } else {
        playerTitle.textContent = "Live Fish Tracking Stream: Live Camera";
        playerTag.textContent = "Live USB/Webcam Feed · Active";
        valSpecies.textContent = "Detecting...";
        valConfSub.textContent = "Live Camera Feed";
      }
    } else {
      playerTitle.textContent = `Analyzing: ${preset.filename}`;
      playerTag.textContent = `${preset.target_species || "Custom Video"} · ${preset.resolution || ""}`;
      valSpecies.textContent = preset.target_species || "Detecting...";
      valConfSub.textContent = "Live Stream Tracked";
    }

    if (autoStart) {
      startLiveStream();
    } else {
      switchToLiveView();
    }
  }

  function loadPresetData(filename) {
    if (filename === "webcam") return;

    fetch(`/api/preset-data/${encodeURIComponent(filename)}`)
      .then((res) => {
        if (!res.ok) throw new Error("Preset metadata not found");
        return res.json();
      })
      .then((data) => {
        renderInferenceResults(data, false);
      })
      .catch((err) => {
        console.warn("No pre-computed data for preset:", err);
      });
  }

  // 3. Dropzone & File Upload
  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleFileSelected(fileInput.files[0]);
    }
  });

  btnClearFile.addEventListener("click", (e) => {
    e.stopPropagation();
    userUploadedFile = null;
    serverUploadedFilename = null;
    fileSelectedBadge.style.display = "none";
    fileInput.value = "";
    selectedPreset = "webcam";
    document.querySelectorAll(".preset-chip").forEach((c) => {
      c.classList.toggle("active", c.dataset.filename === "webcam");
    });
    switchToLiveView();
    resetDashboardToStandby();
  });

  async function handleFileSelected(file) {
    userUploadedFile = file;
    serverUploadedFilename = file.name;
    selectedPreset = file.name;
    document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));

    selectedFileName.textContent = `Uploading ${file.name}...`;
    fileSelectedBadge.style.display = "flex";

    playerTitle.textContent = `Uploading: ${file.name}`;
    playerTag.textContent = "Uploading to GPU Server...";
    valSpecies.textContent = "Uploading...";
    valConfSub.textContent = "Video Ingestion";

    // Instantly upload file to server so live streaming works immediately!
    const formData = new FormData();
    formData.append("file", file);

    try {
      const resp = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      if (!resp.ok) throw new Error("Upload failed");
      const data = await resp.json();
      serverUploadedFilename = data.filename;

      selectedFileName.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)`;
      playerTitle.textContent = `Live Fish Tracking Stream: ${file.name}`;
      playerTag.textContent = `Live GPU Feed · ${data.resolution || "Active"}`;

      // Automatically switch to Live Stream and start live tracking immediately!
      switchToLiveView();
      startLiveStream();
    } catch (err) {
      console.error("Upload error:", err);
      selectedFileName.textContent = `${file.name} (Local)`;
      playerTitle.textContent = `Live Fish Tracking Stream: ${file.name}`;
      switchToLiveView();
      startLiveStream();
    }
  }

  // 4. Sliders & Model Dropdown
  const activeModelPillText = document.getElementById("activeModelPillText");
  modelSelect.addEventListener("change", () => {
    const val = modelSelect.value;
    if (modelDescription) modelDescription.textContent = modelDescriptions[val] || "";
    if (activeModelPillText) {
      if (val === "merged" || val === "live") {
        activeModelPillText.textContent = "Model: YOLO11";
      } else if (val === "previous") {
        activeModelPillText.textContent = "Model: Previous Move 2 Baseline";
      } else if (val === "hybrid") {
        activeModelPillText.textContent = "Model: Hybrid Cascade Pipeline";
      } else {
        activeModelPillText.textContent = "Model: Bengal Baseline (33 Classes)";
      }
    }
    if (isLiveStreaming) startLiveStream();
  });

  confSlider.addEventListener("input", () => {
    confBadge.textContent = Number(confSlider.value).toFixed(2);
  });
  confSlider.addEventListener("change", () => {
    if (isLiveStreaming) startLiveStream();
  });

  unknownSlider.addEventListener("input", () => {
    unknownBadge.textContent = Number(unknownSlider.value).toFixed(2);
  });
  unknownSlider.addEventListener("change", () => {
    if (isLiveStreaming) startLiveStream();
  });

  trackingToggle.addEventListener("change", () => {
    fetch(`/api/live-controls?enable_tracking=${trackingToggle.checked}&draw_trails=${trailsToggle.checked}`, { method: "POST" }).catch(() => {});
    valUniqueSub.textContent = trackingToggle.checked ? "ByteTrack active census" : "Detection census (Tracking OFF)";
  });

  trailsToggle.addEventListener("change", () => {
    fetch(`/api/live-controls?enable_tracking=${trackingToggle.checked}&draw_trails=${trailsToggle.checked}`, { method: "POST" }).catch(() => {});
  });

  // 5. View Mode Switcher (Live Stream vs Recorded Video)
  tabLiveStream.addEventListener("click", () => {
    switchToLiveView();
    startLiveStream();
  });

  tabRecordedVideo.addEventListener("click", () => {
    switchToRecordedView();
    stopLiveStream();
    if (selectedPreset && selectedPreset !== "webcam") {
      loadPresetData(selectedPreset);
    }
  });

  function switchToLiveView() {
    currentMode = "live";
    tabLiveStream.classList.add("active");
    tabRecordedVideo.classList.remove("active");

    if (isLiveStreaming) {
      if (cameraStandbyScreen) cameraStandbyScreen.style.display = "none";
      liveStreamFeed.style.display = "block";
      liveIndicatorOverlay.style.display = "flex";
    } else {
      if (cameraStandbyScreen) cameraStandbyScreen.style.display = "flex";
      liveStreamFeed.style.display = "none";
      liveIndicatorOverlay.style.display = "none";
    }

    videoPlayer.style.display = "none";
    videoPlayer.pause();
    playerActions.style.display = "none";

    playerTitle.textContent = isLiveStreaming ? "Live Fish Tracking Stream: Live Camera" : "Live Fish Tracking: Live Camera (Standby)";
    playerTag.textContent = isLiveStreaming ? "Live GPU Feed (30-50 FPS)" : "Camera Ready · Standby";
  }

  function switchToRecordedView() {
    currentMode = "recorded";
    tabRecordedVideo.classList.add("active");
    tabLiveStream.classList.remove("active");

    if (cameraStandbyScreen) cameraStandbyScreen.style.display = "none";
    liveStreamFeed.style.display = "none";
    videoPlayer.style.display = "block";
    liveIndicatorOverlay.style.display = "none";

    playerTitle.textContent = `Recorded Video Playback: ${selectedPreset}`;
    playerTag.textContent = "H.264 Playback · Scrubbing Enabled";
  }

  // 6. Live Streaming Engine
  btnToggleLiveStream.addEventListener("click", () => {
    if (isLiveStreaming) {
      stopLiveStream();
    } else {
      startLiveStream();
    }
  });

  if (btnStandbyStart) {
    btnStandbyStart.addEventListener("click", () => {
      startLiveStream();
    });
  }

  function startLiveStream() {
    isLiveStreaming = true;
    if (cameraStandbyScreen) cameraStandbyScreen.style.display = "none";
    switchToLiveView();

    btnToggleLiveStream.classList.add("streaming");
    btnLiveStreamText.textContent = "⏹️ Stop Live Feed";

    const source = serverUploadedFilename || (userUploadedFile ? userUploadedFile.name : selectedPreset);
    const model = modelSelect.value;
    const conf = confSlider.value;
    const unknown = unknownSlider.value;
    const track = trackingToggle.checked;
    const trails = trailsToggle.checked;

    const streamUrl = `/api/live-feed?source=${encodeURIComponent(source)}&model_choice=${model}&conf_threshold=${conf}&unknown_threshold=${unknown}&enable_tracking=${track}&draw_trails=${trails}&t=${Date.now()}`;

    liveStreamFeed.src = streamUrl;

    // Start polling live telemetry
    if (livePollingInterval) clearInterval(livePollingInterval);
    livePollingInterval = setInterval(pollLiveTelemetry, 450);
  }

  function stopLiveStream() {
    isLiveStreaming = false;
    btnToggleLiveStream.classList.remove("streaming");
    btnLiveStreamText.textContent = "🔴 Start Live Tracking Stream";

    liveStreamFeed.src = "";
    liveIndicatorOverlay.style.display = "none";
    if (cameraStandbyScreen) cameraStandbyScreen.style.display = "flex";

    resetDashboardToStandby();

    if (livePollingInterval) {
      clearInterval(livePollingInterval);
      livePollingInterval = null;
    }

    fetch("/api/stop-live-feed", { method: "POST" }).catch(() => {});
  }

  // Ensure camera feed is cleanly disconnected and hardware released if browser is closed or refreshed
  window.addEventListener("beforeunload", () => {
    if (isLiveStreaming) {
      navigator.sendBeacon("/api/stop-live-feed");
    }
  });

  function pollLiveTelemetry() {
    if (!isLiveStreaming) return;

    fetch("/api/live-stats")
      .then((res) => res.json())
      .then((data) => {
        if (!data || !data.is_streaming) return;

        // Update live FPS
        const fpsText = `${data.fps} FPS`;
        liveFpsBadge.textContent = fpsText;
        valFps.textContent = fpsText;
        valSpeedSub.textContent = `Live GPU Inference (Frame ${data.frame_idx})`;

        // Unique fish count
        const uniqueCount = data.unique_fish || 0;
        valUnique.textContent = `${uniqueCount} Individual${uniqueCount === 1 ? "" : "s"}`;
        valUniqueSub.textContent = trackingToggle.checked ? "ByteTrack active census" : "Detection census (Tracking OFF)";

        // Dominant species
        valSpecies.textContent = data.dominant_species || "Detecting...";
        valConfSub.textContent = "Live Stream Tracked";

        valDetections.textContent = `${data.total_detections} BBoxes`;
        valDurationSub.textContent = `Continuous live feed`;

        // Update doughnut chart
        if (data.species_breakdown && Object.keys(data.species_breakdown).length > 0) {
          renderSpeciesBreakdown(data.species_breakdown);
        }

        // Update manifest table
        if (data.manifest !== undefined) {
          renderManifestTable(data.manifest);
        }
      })
      .catch(() => {});
  }

  // 7. Full Video Processing (Run GPU Video Inference)
  btnStartProcess.addEventListener("click", async () => {
    if (!selectedPreset && !userUploadedFile) {
      alert("Please select a preset video or upload a video file.");
      return;
    }

    // Stop live stream if running
    stopLiveStream();
    switchToRecordedView();

    btnStartProcess.disabled = true;
    processingOverlay.style.display = "block";
    // Caption removed per user request: only "Saving Annotated Video..." is shown

    const formData = new FormData();
    if (userUploadedFile) {
      formData.append("file", userUploadedFile);
    } else {
      formData.append("preset_filename", selectedPreset);
    }

    formData.append("model_choice", modelSelect.value);
    formData.append("conf_threshold", confSlider.value);
    formData.append("unknown_threshold", unknownSlider.value);
    formData.append("enable_tracking", trackingToggle.checked);
    formData.append("draw_trails", trailsToggle.checked);

    try {
      const response = await fetch("/api/process", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Inference error: ${response.statusText}`);
      }

      const result = await response.json();
      renderInferenceResults(result, true);
    } catch (err) {
      console.error(err);
      alert(`Processing failed: ${err.message}`);
    } finally {
      btnStartProcess.disabled = false;
      processingOverlay.style.display = "none";
    }
  });

  // 8. Render Results in Recorded Mode
  function renderInferenceResults(res, autoPlay = true) {
    switchToRecordedView();

    playerTitle.textContent = `Analyzed: ${res.source_name}`;
    playerTag.textContent = `${res.resolution} · ${res.average_fps} FPS`;

    // Stream Video (H.264)
    if (res.video_url) {
      videoPlayer.src = res.video_url;
      videoPlayer.load();
      if (autoPlay) {
        videoPlayer.play().catch(() => {});
      }
    }

    // Action download buttons
    if (res.video_url) {
      playerActions.style.display = "flex";
      btnDownloadMp4.href = res.video_url;
      btnDownloadJson.href = res.telemetry_url || "#";
      btnDownloadCsv.href = res.csv_url || "#";
    }

    // Metrics Cards
    valFps.textContent = `${res.average_fps} FPS`;
    valSpeedSub.textContent = `Processed in ${res.processing_time_sec}s (${res.total_frames} frames)`;

    const uniqueCount = res.unique_inventory ? res.unique_inventory.total_unique_fish : 0;
    valUnique.textContent = `${uniqueCount} Individual${uniqueCount === 1 ? "" : "s"}`;
    valUniqueSub.textContent = trackingToggle.checked ? "ByteTrack persistent census" : "Frame proposals";

    // Dominant species
    const speciesCounts = res.species_frequency || (res.unique_inventory ? res.unique_inventory.species_breakdown : {});
    const topSpecies = Object.entries(speciesCounts).sort((a, b) => b[1] - a[1])[0];
    valSpecies.textContent = topSpecies ? topSpecies[0] : "None";
    valConfSub.textContent = `Avg Conf: ${(Number(res.average_confidence || 0.85) * 100).toFixed(1)}%`;

    valDetections.textContent = `${res.total_detections} BBoxes`;
    valDurationSub.textContent = `${res.duration_sec}s runtime`;

    // Render Doughnut Chart & Legend
    renderSpeciesBreakdown(res.unique_inventory ? res.unique_inventory.species_breakdown : speciesCounts);

    // Populate Manifest Table
    renderManifestTable(res.unique_inventory ? res.unique_inventory.manifest : []);
  }

  // 9. Render Species Doughnut Chart & Legend
  function renderSpeciesBreakdown(breakdown) {
    const circumference = 2 * Math.PI * 54;
    if (!breakdown || Object.keys(breakdown).length === 0) {
      chartCenterNum.textContent = "0";
      chartCenterLabel.textContent = "Fish";
      speciesCirclePrimary.setAttribute("stroke-dasharray", `0 ${circumference}`);
      speciesLegendContainer.innerHTML = `<div class="legend-item"><span style="color:var(--text-dim); font-size: 0.85rem;">No active detections recorded</span></div>`;
      return;
    }

    const total = Object.values(breakdown).reduce((a, b) => a + b, 0);
    const sorted = Object.entries(breakdown).sort((a, b) => b[1] - a[1]);
    const top = sorted[0];

    const topPct = Math.round((top[1] / total) * 100);
    chartCenterNum.textContent = `${topPct}%`;
    chartCenterLabel.textContent = top[0];

    const dashVal = (topPct / 100) * circumference;
    speciesCirclePrimary.setAttribute("stroke-dasharray", `${dashVal} ${circumference}`);

    speciesLegendContainer.innerHTML = "";
    const monochromePalette = [
      "var(--chart-color-1)",
      "var(--chart-color-2)",
      "var(--chart-color-3)",
      "var(--chart-color-4)",
      "var(--chart-color-5)",
    ];

    sorted.forEach(([sp, count], idx) => {
      const pct = Math.round((count / total) * 100);
      const color = monochromePalette[idx % monochromePalette.length];

      const row = document.createElement("div");
      row.className = "legend-row";
      row.innerHTML = `
        <div class="legend-left">
          <span class="legend-dot" style="background: ${color};"></span>
          <span class="legend-name">${sp}</span>
        </div>
        <span class="legend-val">${count} (${pct}%)</span>
      `;
      speciesLegendContainer.appendChild(row);
    });
  }

  // 10. Populate Manifest Table
  function renderManifestTable(manifest) {
    manifestTableBody.innerHTML = "";

    if (!manifest || manifest.length === 0) {
      const msg = isLiveStreaming 
        ? "Scanning stream for fish species..." 
        : "Awaiting live camera feed or uploaded video...";
      manifestTableBody.innerHTML = `
        <tr>
          <td colspan="5" style="text-align: center; color: var(--text-dim); padding: 24px;">
            ${msg}
          </td>
        </tr>
      `;
      return;
    }

    manifest.slice(0, 15).forEach((item) => {
      const tr = document.createElement("tr");
      let statusLabel = item.status;
      if (!statusLabel) {
        if (trackingToggle.checked && trailsToggle.checked) {
          statusLabel = "Active Trail";
        } else if (trackingToggle.checked) {
          statusLabel = "Tracked";
        } else if (trailsToggle.checked) {
          statusLabel = "Spatial Trail";
        } else {
          statusLabel = "Spatial Census";
        }
      }

      tr.innerHTML = `
        <td><span class="tag-id">ID #${item.track_id}</span></td>
        <td><strong class="species-badge">${item.species}</strong></td>
        <td>${(Number(item.max_confidence || 0.9) * 100).toFixed(1)}%</td>
        <td>${item.total_frames} frames (f${item.first_frame}-f${item.last_frame})</td>
        <td><span class="tag-active">${statusLabel}</span></td>
      `;
      manifestTableBody.appendChild(tr);
    });
  }

  // 11. Accuracy Analytics Modal Handler
  const btnAccuracyModal = document.getElementById("btnAccuracyModal");
  const accuracyModal = document.getElementById("accuracyModal");
  const btnCloseAccuracyModal = document.getElementById("btnCloseAccuracyModal");
  const tabAccDual = document.getElementById("tabAccDual");
  const tabAccDashboard = document.getElementById("tabAccDashboard");
  const imgWrapperDual = document.getElementById("imgWrapperDual");
  const imgWrapperDashboard = document.getElementById("imgWrapperDashboard");
  const btnDownloadCurrentGraph = document.getElementById("btnDownloadCurrentGraph");

  if (btnAccuracyModal && accuracyModal) {
    btnAccuracyModal.addEventListener("click", () => {
      accuracyModal.style.display = "flex";
      document.body.style.overflow = "hidden";
    });

    const closeModal = () => {
      accuracyModal.style.display = "none";
      document.body.style.overflow = "";
    };

    if (btnCloseAccuracyModal) {
      btnCloseAccuracyModal.addEventListener("click", closeModal);
    }

    accuracyModal.addEventListener("click", (e) => {
      if (e.target === accuracyModal) {
        closeModal();
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && accuracyModal.style.display === "flex") {
        closeModal();
      }
    });

    const tabAccSpecies = document.getElementById("tabAccSpecies");
    const tabAccComparison = document.getElementById("tabAccComparison");
    const imgWrapperSpecies = document.getElementById("imgWrapperSpecies");
    const imgWrapperComparison = document.getElementById("imgWrapperComparison");

    const allTabs = [
      { tab: tabAccDual, wrapper: imgWrapperDual, file: "/static/accuracy_graph.png", name: "yolo11_model_accuracy.png" },
      { tab: tabAccSpecies, wrapper: imgWrapperSpecies, file: "/static/species_accuracy_graph.png", name: "species_classification_accuracy.png" },
      { tab: tabAccComparison, wrapper: imgWrapperComparison, file: "/static/model_accuracy_comparison.png", name: "model_accuracy_comparison.png" },
      { tab: tabAccDashboard, wrapper: imgWrapperDashboard, file: "/static/training_accuracy_dashboard.png", name: "training_convergence_dashboard.png" }
    ];

    allTabs.forEach((item) => {
      if (item.tab) {
        item.tab.addEventListener("click", () => {
          allTabs.forEach(t => {
            if (t.tab) t.tab.classList.remove("active");
            if (t.wrapper) t.wrapper.style.display = "none";
          });
          item.tab.classList.add("active");
          if (item.wrapper) item.wrapper.style.display = "flex";
          if (btnDownloadCurrentGraph) {
            btnDownloadCurrentGraph.href = item.file;
            btnDownloadCurrentGraph.download = item.name;
          }
        });
      }
    });
  }
});
