(() => {
  'use strict';

  const CLASS_TR_MAP = {
    camouflage_soldier: 'Kamuflajlı Asker',
    weapon: 'Silah / Teçhizat',
    military_tank: 'Askeri Tank',
    military_truck: 'Askeri Kamyon',
    military_vehicle: 'Zırhlı Araç',
    civilian: 'Sivil',
    soldier: 'Askeri Personel',
    civilian_vehicle: 'Sivil Araç',
    military_artillery: 'Topçu Bataryası',
    trench: 'Siper / Mevzi',
    military_aircraft: 'Askeri Hava Aracı',
    military_warship: 'Savaş Gemisi',
  };

  const CATEGORY_COLORS = {
    heavy_armor_artillery: '#F87171',
    air_naval: '#F87171',
    personnel_weapons: '#60A5FA',
    civilian: '#A3B1C2',
  };

  const GRAPH_TITLES_TR = {
    'confusion_matrix_normalized.png': 'Normalize Karmaşıklık Matrisi',
    'confusion_matrix.png': 'Karmaşıklık Matrisi',
    'BoxPR_curve.png': 'Kesinlik-Duyarlılık (PR) Eğrisi',
    'BoxF1_curve.png': 'F1 Güven Eşiği Eğrisi',
    'BoxP_curve.png': 'Kesinlik (Precision) Eğrisi',
    'BoxR_curve.png': 'Duyarlılık (Recall) Eğrisi',
    'results.png': 'Eğitim & Doğrulama Özet Panosu',
    'labels.jpg': 'Sınıf Dağılımı & Kutu Geometri Analizi',
    'labels_correlogram.jpg': 'Etiket Korelogramı',
  };

  const PREFERRED_GRAPH_ORDER = [
    'confusion_matrix_normalized.png',
    'BoxPR_curve.png',
    'BoxF1_curve.png',
    'results.png',
    'labels.jpg',
    'BoxP_curve.png',
    'BoxR_curve.png',
    'confusion_matrix.png',
    'labels_correlogram.jpg',
  ];

  const SERIES_CONFIG = [
    { key: 'map50', label: 'mAP@50', color: '#D4A853', axis: 'metric', dashed: false },
    { key: 'map50_95', label: 'mAP@50-95', color: '#34D399', axis: 'metric', dashed: false },
    { key: 'precision', label: 'Kesinlik', color: '#60A5FA', axis: 'metric', dashed: false },
    { key: 'recall', label: 'Duyarlılık', color: '#EDEBE6', axis: 'metric', dashed: false },
    { key: 'train_box_loss', label: 'Eğitim Box Loss', color: '#F87171', axis: 'loss', dashed: true },
    { key: 'val_box_loss', label: 'Doğrulama Box Loss', color: '#FB923C', axis: 'loss', dashed: true },
  ];

  const state = {
    activeTab: 'recon',
    viewMode: 'hud',
    samples: [],
    currentSampleName: null,
    currentFile: null,
    objectUrl: null,
    sourceDataUrl: null,
    sourceLabel: '',
    lastResult: null,
    selectedClassFilter: 'all',
    selectedThreatFilter: null,
    highlightedDetId: null,
    lockedDetId: null,
    isDetecting: false,
    abortController: null,
    requestSeq: 0,
    metricsData: null,
    activeSeries: new Set(['map50', 'map50_95', 'precision', 'recall', 'train_box_loss', 'val_box_loss']),
    pulseRafId: null,
    pulsePhase: 0,
  };

  const dom = {};

  function cacheDom() {
    dom.tabBtnRecon = document.getElementById('tabBtnRecon');
    dom.tabBtnTelemetry = document.getElementById('tabBtnTelemetry');
    dom.panelRecon = document.getElementById('panelRecon');
    dom.panelTelemetry = document.getElementById('panelTelemetry');

    dom.hardwareDot = document.getElementById('hardwareDot');
    dom.hardwareLabel = document.getElementById('hardwareLabel');
    dom.modelSelect = document.getElementById('modelSelect');
    dom.latencyValue = document.getElementById('latencyValue');

    dom.statusBanner = document.getElementById('statusBanner');
    dom.statusBannerText = document.getElementById('statusBannerText');

    dom.dropZone = document.getElementById('dropZone');
    dom.fileInput = document.getElementById('fileInput');
    dom.sampleStrip = document.getElementById('sampleStrip');
    dom.sampleCountBadge = document.getElementById('sampleCountBadge');

    dom.modeButtons = Array.from(document.querySelectorAll('.mode-btn'));
    dom.activeSourceLabel = document.getElementById('activeSourceLabel');
    dom.activeResolutionLabel = document.getElementById('activeResolutionLabel');
    dom.viewportStage = document.getElementById('viewportStage');
    dom.viewportLoading = document.getElementById('viewportLoading');
    dom.viewportEmpty = document.getElementById('viewportEmpty');
    dom.canvasFrame = document.getElementById('canvasFrame');
    dom.viewportImage = document.getElementById('viewportImage');
    dom.hudCanvas = document.getElementById('hudCanvas');

    dom.confSlider = document.getElementById('confSlider');
    dom.confValue = document.getElementById('confValue');
    dom.iouSlider = document.getElementById('iouSlider');
    dom.iouValue = document.getElementById('iouValue');
    dom.imgszSelect = document.getElementById('imgszSelect');
    dom.reanalyzeBtn = document.getElementById('reanalyzeBtn');
    dom.downloadImgBtn = document.getElementById('downloadImgBtn');
    dom.downloadJsonBtn = document.getElementById('downloadJsonBtn');
    dom.classFilterChips = document.getElementById('classFilterChips');

    dom.totalDetectionsBadge = document.getElementById('totalDetectionsBadge');
    dom.threatTiles = Array.from(document.querySelectorAll('.threat-tile'));
    dom.threatHeavyCount = document.getElementById('threatHeavyCount');
    dom.threatAirNavalCount = document.getElementById('threatAirNavalCount');
    dom.threatPersonnelCount = document.getElementById('threatPersonnelCount');
    dom.threatCivilianCount = document.getElementById('threatCivilianCount');
    dom.filteredTargetsMeta = document.getElementById('filteredTargetsMeta');
    dom.targetList = document.getElementById('targetList');

    dom.kpiBestMap50 = document.getElementById('kpiBestMap50');
    dom.kpiBestEpochBadge = document.getElementById('kpiBestEpochBadge');
    dom.kpiBestMap5095 = document.getElementById('kpiBestMap5095');
    dom.kpiPrecision = document.getElementById('kpiPrecision');
    dom.kpiRecall = document.getElementById('kpiRecall');
    dom.kpiTotalEpochs = document.getElementById('kpiTotalEpochs');
    dom.chartSeriesToggles = document.getElementById('chartSeriesToggles');
    dom.chartStage = document.getElementById('chartStage');
    dom.telemetrySvg = document.getElementById('telemetrySvg');
    dom.chartTooltip = document.getElementById('chartTooltip');
    dom.graphsGallery = document.getElementById('graphsGallery');
    dom.graphCountBadge = document.getElementById('graphCountBadge');

    dom.lightboxModal = document.getElementById('lightboxModal');
    dom.lightboxTitle = document.getElementById('lightboxTitle');
    dom.lightboxImage = document.getElementById('lightboxImage');
    dom.lightboxCloseBtn = document.getElementById('lightboxCloseBtn');
  }

  function showBanner(message) {
    if (!message) {
      dom.statusBanner.hidden = true;
      dom.statusBannerText.textContent = '';
      return;
    }
    dom.statusBannerText.textContent = message;
    dom.statusBanner.hidden = false;
  }

  function formatClassTr(rawName) {
    return CLASS_TR_MAP[rawName] || rawName;
  }

  function getCategoryColor(category) {
    return CATEGORY_COLORS[category] || '#D4A853';
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    const isRecon = tabName === 'recon';

    dom.tabBtnRecon.classList.toggle('is-active', isRecon);
    dom.tabBtnRecon.setAttribute('aria-selected', String(isRecon));
    dom.panelRecon.classList.toggle('is-active', isRecon);
    dom.panelRecon.hidden = !isRecon;

    dom.tabBtnTelemetry.classList.toggle('is-active', !isRecon);
    dom.tabBtnTelemetry.setAttribute('aria-selected', String(!isRecon));
    dom.panelTelemetry.classList.toggle('is-active', !isRecon);
    dom.panelTelemetry.hidden = isRecon;

    if (isRecon) {
      requestAnimationFrame(() => syncCanvasSizeAndDraw());
    } else if (state.metricsData) {
      requestAnimationFrame(() => renderTelemetryChart());
    }
  }

  function switchViewMode(mode) {
    state.viewMode = mode;
    dom.modeButtons.forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.mode === mode);
    });
    updateViewportImage();
  }

  function isSameImgSrc(imgEl, nextSrc) {
    if (!nextSrc) return !imgEl.getAttribute('src');
    if (imgEl.getAttribute('src') === nextSrc) return true;
    try {
      return imgEl.src === new URL(nextSrc, window.location.href).href;
    } catch (_err) {
      return imgEl.src === nextSrc;
    }
  }

  function updateViewportImage() {
    const hasSource = Boolean(state.sourceDataUrl || (state.lastResult && state.lastResult.source_image_url));
    if (!hasSource && !(state.lastResult && state.lastResult.annotated_image_b64)) {
      dom.canvasFrame.hidden = true;
      dom.viewportEmpty.hidden = false;
      return;
    }

    dom.viewportEmpty.hidden = true;
    dom.canvasFrame.hidden = false;

    const rawSrc = state.sourceDataUrl || (state.lastResult ? state.lastResult.source_image_url : '');
    const annotatedSrc = state.lastResult
      ? (state.lastResult.annotated_image_b64 || state.lastResult.annotated_image_url || rawSrc)
      : rawSrc;

    if (state.viewMode === 'annotated') {
      dom.hudCanvas.hidden = true;
      stopPulseLoop();
      if (!isSameImgSrc(dom.viewportImage, annotatedSrc)) {
        dom.viewportImage.src = annotatedSrc;
      }
    } else if (state.viewMode === 'raw') {
      dom.hudCanvas.hidden = true;
      stopPulseLoop();
      if (!isSameImgSrc(dom.viewportImage, rawSrc)) {
        dom.viewportImage.src = rawSrc;
      }
    } else {
      dom.hudCanvas.hidden = false;
      if (!isSameImgSrc(dom.viewportImage, rawSrc)) {
        dom.viewportImage.src = rawSrc;
      } else {
        syncCanvasSizeAndDraw();
      }
    }
  }

  function getFilteredDetections() {
    if (!state.lastResult || !Array.isArray(state.lastResult.detections)) {
      return [];
    }
    return state.lastResult.detections.filter((det) => {
      if (state.selectedThreatFilter && det.category !== state.selectedThreatFilter) {
        return false;
      }
      if (state.selectedClassFilter !== 'all' && String(det.class_id) !== String(state.selectedClassFilter)) {
        return false;
      }
      return true;
    });
  }

  function syncCanvasSizeAndDraw() {
    if (state.viewMode !== 'hud' || dom.canvasFrame.hidden) {
      return;
    }
    const img = dom.viewportImage;
    const canvas = dom.hudCanvas;
    const width = img.clientWidth;
    const height = img.clientHeight;
    if (!width || !height) {
      return;
    }

    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const detections = getFilteredDetections();
    const imgW = (state.lastResult && state.lastResult.image_width) || img.naturalWidth || width;
    const imgH = (state.lastResult && state.lastResult.image_height) || img.naturalHeight || height;
    const hasSpotlight = state.highlightedDetId !== null;
    const pulseWave = hasSpotlight ? 0.5 + 0.5 * Math.sin(state.pulsePhase) : 0;

    detections.forEach((det) => {
      let x1;
      let y1;
      let x2;
      let y2;

      if (Array.isArray(det.bbox_norm) && det.bbox_norm.length === 4) {
        x1 = det.bbox_norm[0] * width;
        y1 = det.bbox_norm[1] * height;
        x2 = det.bbox_norm[2] * width;
        y2 = det.bbox_norm[3] * height;
      } else if (Array.isArray(det.bbox_xyxy) && det.bbox_xyxy.length === 4 && imgW > 0 && imgH > 0) {
        x1 = (det.bbox_xyxy[0] / imgW) * width;
        y1 = (det.bbox_xyxy[1] / imgH) * height;
        x2 = (det.bbox_xyxy[2] / imgW) * width;
        y2 = (det.bbox_xyxy[3] / imgH) * height;
      } else {
        return;
      }

      const bw = Math.max(4, x2 - x1);
      const bh = Math.max(4, y2 - y1);
      const isSpotlight = state.highlightedDetId === det.id;
      const baseColor = getCategoryColor(det.category);

      ctx.save();
      ctx.globalAlpha = hasSpotlight && !isSpotlight ? 0.34 : 1.0;

      // Subtle translucent fill
      ctx.fillStyle = isSpotlight
        ? `rgba(212, 168, 83, ${0.14 + pulseWave * 0.10})`
        : hexToRgba(baseColor, 0.08);
      ctx.fillRect(x1, y1, bw, bh);

      // Thin perimeter stroke
      ctx.strokeStyle = isSpotlight ? '#D4A853' : hexToRgba(baseColor, 0.65);
      ctx.lineWidth = isSpotlight ? 2 : 1.25;
      ctx.strokeRect(x1, y1, bw, bh);

      // Tactical corner brackets
      const bracketLen = Math.max(8, Math.min(18, bw * 0.25, bh * 0.25));
      ctx.strokeStyle = isSpotlight ? '#EDEBE6' : baseColor;
      ctx.lineWidth = isSpotlight ? 2.5 : 2;
      ctx.beginPath();
      // Top-left
      ctx.moveTo(x1, y1 + bracketLen);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x1 + bracketLen, y1);
      // Top-right
      ctx.moveTo(x2 - bracketLen, y1);
      ctx.lineTo(x2, y1);
      ctx.lineTo(x2, y1 + bracketLen);
      // Bottom-right
      ctx.moveTo(x2, y2 - bracketLen);
      ctx.lineTo(x2, y2);
      ctx.lineTo(x2 - bracketLen, y2);
      // Bottom-left
      ctx.moveTo(x1 + bracketLen, y2);
      ctx.lineTo(x1, y2);
      ctx.lineTo(x1, y2 - bracketLen);
      ctx.stroke();

      // Spotlight center reticle
      if (isSpotlight) {
        const cx = x1 + bw / 2;
        const cy = y1 + bh / 2;
        const r = 6 + pulseWave * 3;
        ctx.strokeStyle = '#D4A853';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.moveTo(cx - r - 4, cy);
        ctx.lineTo(cx - r + 2, cy);
        ctx.moveTo(cx + r - 2, cy);
        ctx.lineTo(cx + r + 4, cy);
        ctx.moveTo(cx, cy - r - 4);
        ctx.lineTo(cx, cy - r + 2);
        ctx.moveTo(cx, cy + r - 2);
        ctx.lineTo(cx, cy + r + 4);
        ctx.stroke();
      }

      // Class + Confidence badge
      const labelText = `${formatClassTr(det.class_name)} %${(det.confidence * 100).toFixed(1)}`;
      ctx.font = '600 11px "JetBrains Mono", monospace';
      const textMetrics = ctx.measureText(labelText);
      const pillW = Math.ceil(textMetrics.width + 14);
      const pillH = 20;
      const pillX = Math.max(2, Math.min(x1, width - pillW - 2));
      const pillY = y1 - pillH - 3 >= 2 ? y1 - pillH - 3 : Math.min(y1 + 3, height - pillH - 2);

      ctx.fillStyle = isSpotlight ? '#D4A853' : 'rgba(11, 16, 20, 0.90)';
      ctx.strokeStyle = isSpotlight ? '#EDEBE6' : baseColor;
      ctx.lineWidth = 1;
      roundRectPath(ctx, pillX, pillY, pillW, pillH, 4);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isSpotlight ? '#0B1014' : '#EDEBE6';
      ctx.textBaseline = 'middle';
      ctx.fillText(labelText, pillX + 7, pillY + pillH / 2 + 0.5);

      ctx.restore();
    });
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function hexToRgba(hex, alpha) {
    const clean = hex.replace('#', '');
    const r = parseInt(clean.slice(0, 2), 16);
    const g = parseInt(clean.slice(2, 4), 16);
    const b = parseInt(clean.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function startPulseLoop() {
    if (state.pulseRafId !== null || state.viewMode !== 'hud') return;
    const step = () => {
      if (state.highlightedDetId === null || state.viewMode !== 'hud') {
        state.pulseRafId = null;
        return;
      }
      state.pulsePhase += 0.12;
      syncCanvasSizeAndDraw();
      state.pulseRafId = requestAnimationFrame(step);
    };
    state.pulseRafId = requestAnimationFrame(step);
  }

  function stopPulseLoop() {
    if (state.pulseRafId !== null) {
      cancelAnimationFrame(state.pulseRafId);
      state.pulseRafId = null;
    }
  }

  function setHighlightedTarget(detId, locked = false) {
    if (locked) {
      state.lockedDetId = state.lockedDetId === detId ? null : detId;
      state.highlightedDetId = state.lockedDetId;
    } else if (state.lockedDetId === null) {
      state.highlightedDetId = detId;
    }

    const cards = dom.targetList.querySelectorAll('.target-card');
    cards.forEach((card) => {
      const id = Number(card.dataset.detId);
      card.classList.toggle('is-highlighted', state.highlightedDetId === id);
    });

    if (state.highlightedDetId !== null && state.viewMode === 'hud') {
      startPulseLoop();
    } else {
      stopPulseLoop();
      syncCanvasSizeAndDraw();
    }
  }

  function renderSampleStrip() {
    if (!state.samples.length) {
      dom.sampleStrip.innerHTML = '<div class="sample-skeleton">Örnek saha görüntüsü bulunamadı.</div>';
      dom.sampleCountBadge.textContent = '0 Kayıt';
      return;
    }

    dom.sampleCountBadge.textContent = `${state.samples.length} Kayıt`;
    dom.sampleStrip.innerHTML = '';

    state.samples.forEach((sample) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-item';
      btn.setAttribute('role', 'listitem');
      btn.dataset.filename = sample.filename;
      if (state.currentSampleName === sample.filename && !state.currentFile) {
        btn.classList.add('is-active');
      }

      const img = document.createElement('img');
      img.className = 'sample-thumb';
      img.src = sample.url;
      img.alt = sample.label || sample.filename;
      img.loading = 'lazy';

      const label = document.createElement('span');
      label.className = 'sample-label';
      label.textContent = sample.label || sample.filename;

      btn.appendChild(img);
      btn.appendChild(label);
      btn.addEventListener('click', () => selectSample(sample));
      dom.sampleStrip.appendChild(btn);
    });
  }

  function revokeObjectUrl() {
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = null;
    }
  }

  function selectSample(sample) {
    revokeObjectUrl();
    state.currentSampleName = sample.filename;
    state.currentFile = null;
    state.sourceDataUrl = sample.url;
    state.sourceLabel = sample.filename;
    state.lastResult = null;
    state.selectedClassFilter = 'all';
    state.selectedThreatFilter = null;
    state.lockedDetId = null;
    state.highlightedDetId = null;

    dom.activeSourceLabel.textContent = sample.filename;
    dom.activeResolutionLabel.textContent = '-- × --';
    dom.downloadImgBtn.disabled = true;
    dom.downloadJsonBtn.disabled = true;

    renderSampleStrip();
    renderClassFilterChips();
    renderIntelligenceDossier();
    updateViewportImage();
    runDetection();
  }

  function handleSelectedFile(file) {
    if (!file) return;
    if (dom.fileInput) {
      dom.fileInput.value = '';
    }

    const allowedExts = ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.jfif'];
    const lowerName = (file.name || '').toLowerCase();
    const hasAllowedExt = allowedExts.some((ext) => lowerName.endsWith(ext));
    const isImageMime = Boolean(file.type && file.type.startsWith('image/'));
    if (!isImageMime && !hasAllowedExt) {
      showBanner('Geçersiz dosya biçimi. Lütfen JPG, PNG, WEBP, BMP veya JFIF formatında görüntü yükleyin.');
      return;
    }

    showBanner('');
    revokeObjectUrl();
    const objectUrl = URL.createObjectURL(file);
    state.objectUrl = objectUrl;
    state.currentFile = file;
    state.currentSampleName = null;
    state.sourceDataUrl = objectUrl;
    state.sourceLabel = file.name;
    state.lastResult = null;
    state.selectedClassFilter = 'all';
    state.selectedThreatFilter = null;
    state.lockedDetId = null;
    state.highlightedDetId = null;

    dom.activeSourceLabel.textContent = file.name;
    dom.activeResolutionLabel.textContent = '-- × --';
    dom.downloadImgBtn.disabled = true;
    dom.downloadJsonBtn.disabled = true;

    renderSampleStrip();
    renderClassFilterChips();
    renderIntelligenceDossier();
    updateViewportImage();
    runDetection();
  }

  async function prepareUploadBlob(file) {
    if (!file) return file;
    const MAX_BYTES = 1200 * 1024;
    const MAX_DIM = 1600;
    let tempUrl = null;
    try {
      tempUrl = URL.createObjectURL(file);
      const img = await new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error('Image decode failed'));
        image.src = tempUrl;
      });

      const natW = img.naturalWidth || 0;
      const natH = img.naturalHeight || 0;
      if (!natW || !natH) {
        return file;
      }

      const maxDim = Math.max(natW, natH);
      if (file.size <= MAX_BYTES && maxDim <= MAX_DIM) {
        return file;
      }

      const scale = maxDim > MAX_DIM ? MAX_DIM / maxDim : 1;
      const targetW = Math.max(1, Math.round(natW * scale));
      const targetH = Math.max(1, Math.round(natH * scale));

      const canvas = document.createElement('canvas');
      canvas.width = targetW;
      canvas.height = targetH;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        return file;
      }
      ctx.drawImage(img, 0, 0, targetW, targetH);

      const blob = await new Promise((resolve) => {
        canvas.toBlob((result) => resolve(result), 'image/jpeg', 0.90);
      });
      return blob || file;
    } catch (_err) {
      return file;
    } finally {
      if (tempUrl) {
        URL.revokeObjectURL(tempUrl);
      }
    }
  }

  async function runDetection() {
    if (!state.currentFile && !state.currentSampleName) return;

    if (state.abortController) {
      state.abortController.abort();
    }
    const controller = new AbortController();
    state.abortController = controller;
    state.requestSeq = (state.requestSeq || 0) + 1;
    const reqId = state.requestSeq;

    state.isDetecting = true;
    dom.viewportLoading.hidden = false;
    dom.reanalyzeBtn.disabled = true;
    showBanner('');

    try {
      const formData = new FormData();
      if (state.currentFile) {
        const uploadPayload = await prepareUploadBlob(state.currentFile);
        if (controller.signal.aborted || reqId !== state.requestSeq) {
          return;
        }
        const uploadName =
          uploadPayload instanceof File
            ? uploadPayload.name
            : `${(state.currentFile.name || 'upload').replace(/\.[^/.]+$/, '') || 'upload'}.jpg`;
        formData.append('file', uploadPayload, uploadName);
      } else if (state.currentSampleName) {
        formData.append('sample_name', state.currentSampleName);
      }
      formData.append('conf', dom.confSlider.value);
      formData.append('iou', dom.iouSlider.value);
      formData.append('imgsz', dom.imgszSelect.value);
      formData.append('model_name', dom.modelSelect.value || 'best.pt');

      const response = await fetch('/api/detect', {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });

      if (!response.ok) {
        const errPayload = await response.json().catch(() => ({}));
        throw new Error(errPayload.detail || `Tespit isteği başarısız oldu (HTTP ${response.status})`);
      }

      const data = await response.json();
      if (reqId !== state.requestSeq) {
        return;
      }

      state.lastResult = data;
      state.selectedClassFilter = 'all';
      state.selectedThreatFilter = null;
      state.lockedDetId = null;
      state.highlightedDetId = null;

      dom.latencyValue.textContent = `${Number(data.inference_ms).toFixed(1)} ms`;
      dom.activeResolutionLabel.textContent = `${data.image_width} × ${data.image_height}`;
      dom.downloadImgBtn.disabled = !(data.annotated_image_b64 || data.annotated_image_url);
      dom.downloadJsonBtn.disabled = false;

      renderClassFilterChips();
      renderIntelligenceDossier();
      updateViewportImage();
      syncCanvasSizeAndDraw();
    } catch (err) {
      if (err && err.name === 'AbortError') {
        return;
      }
      if (reqId === state.requestSeq) {
        showBanner(err.message || 'Hedef çıkarımı sırasında beklenmeyen bir hata oluştu.');
      }
    } finally {
      if (reqId === state.requestSeq) {
        state.isDetecting = false;
        dom.viewportLoading.hidden = true;
        dom.reanalyzeBtn.disabled = false;
        if (state.abortController === controller) {
          state.abortController = null;
        }
      }
    }
  }

  function renderClassFilterChips() {
    dom.classFilterChips.innerHTML = '';
    const detections = (state.lastResult && state.lastResult.detections) || [];

    const allBtn = document.createElement('button');
    allBtn.type = 'button';
    allBtn.className = 'filter-chip';
    if (state.selectedClassFilter === 'all') allBtn.classList.add('is-active');
    allBtn.dataset.classId = 'all';
    allBtn.innerHTML = `<span>Tümü</span><span class="chip-count">${detections.length}</span>`;
    allBtn.addEventListener('click', () => {
      state.selectedClassFilter = 'all';
      renderClassFilterChips();
      renderTargetList();
      syncCanvasSizeAndDraw();
    });
    dom.classFilterChips.appendChild(allBtn);

    const byClass = new Map();
    detections.forEach((det) => {
      const existing = byClass.get(det.class_id);
      if (existing) {
        existing.count += 1;
      } else {
        byClass.set(det.class_id, {
          class_id: det.class_id,
          class_name: det.class_name,
          count: 1,
        });
      }
    });

    Array.from(byClass.values())
      .sort((a, b) => b.count - a.count)
      .forEach((item) => {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'filter-chip';
        if (String(state.selectedClassFilter) === String(item.class_id)) {
          chip.classList.add('is-active');
        }
        chip.dataset.classId = String(item.class_id);

        const nameSpan = document.createElement('span');
        nameSpan.textContent = formatClassTr(item.class_name);

        const countSpan = document.createElement('span');
        countSpan.className = 'chip-count';
        countSpan.textContent = String(item.count);

        chip.appendChild(nameSpan);
        chip.appendChild(countSpan);
        chip.addEventListener('click', () => {
          state.selectedClassFilter =
            String(state.selectedClassFilter) === String(item.class_id) ? 'all' : String(item.class_id);
          renderClassFilterChips();
          renderTargetList();
          syncCanvasSizeAndDraw();
        });
        dom.classFilterChips.appendChild(chip);
      });
  }

  function renderIntelligenceDossier() {
    const result = state.lastResult;
    const total = result ? result.total_detections : 0;
    const threat = (result && result.threat_summary) || {};

    dom.totalDetectionsBadge.textContent = `${total} Hedef`;
    dom.threatHeavyCount.textContent = String(threat.heavy_armor_artillery || 0);
    dom.threatAirNavalCount.textContent = String(threat.air_naval || 0);
    dom.threatPersonnelCount.textContent = String(threat.personnel_weapons || 0);
    dom.threatCivilianCount.textContent = String(threat.civilian || 0);

    dom.threatTiles.forEach((tile) => {
      tile.classList.toggle('is-selected', state.selectedThreatFilter === tile.dataset.threat);
    });

    renderTargetList();
  }

  function renderTargetList() {
    const filtered = getFilteredDetections();
    dom.filteredTargetsMeta.textContent = `${filtered.length} kayıt`;
    dom.targetList.innerHTML = '';

    if (!state.lastResult) {
      dom.targetList.innerHTML = '<div class="target-empty-state">Tespit verisi bekleniyor...</div>';
      return;
    }

    if (!filtered.length) {
      dom.targetList.innerHTML =
        '<div class="target-empty-state">Seçili eşik veya filtre altında eşleşen hedef bulunamadı.</div>';
      return;
    }

    filtered.forEach((det) => {
      const card = document.createElement('div');
      card.className = `target-card cat-${det.category}`;
      card.setAttribute('role', 'listitem');
      card.tabIndex = 0;
      card.dataset.detId = String(det.id);
      if (state.highlightedDetId === det.id) {
        card.classList.add('is-highlighted');
      }

      const top = document.createElement('div');
      top.className = 'target-card-top';

      const names = document.createElement('div');
      names.className = 'target-names';
      const trName = document.createElement('span');
      trName.className = 'target-tr';
      trName.textContent = formatClassTr(det.class_name);
      const rawName = document.createElement('span');
      rawName.className = 'target-raw';
      rawName.textContent = det.class_name;
      names.appendChild(trName);
      names.appendChild(rawName);

      const conf = document.createElement('span');
      conf.className = 'target-conf';
      conf.textContent = `%${(det.confidence * 100).toFixed(1)}`;

      top.appendChild(names);
      top.appendChild(conf);

      const track = document.createElement('div');
      track.className = 'conf-track';
      const fill = document.createElement('div');
      fill.className = `conf-fill cat-${det.category}`;
      fill.style.width = `${Math.max(4, Math.min(100, det.confidence * 100)).toFixed(1)}%`;
      track.appendChild(fill);

      const meta = document.createElement('div');
      meta.className = 'target-meta-row';
      const xy = Array.isArray(det.bbox_xyxy)
        ? `[${det.bbox_xyxy.map((v) => Math.round(v)).join(', ')}]`
        : '[-]';
      const coordsSpan = document.createElement('span');
      coordsSpan.textContent = xy;
      const areaSpan = document.createElement('span');
      areaSpan.textContent = `Alan: %${Number(det.area_pct || 0).toFixed(2)}`;
      meta.appendChild(coordsSpan);
      meta.appendChild(areaSpan);

      card.appendChild(top);
      card.appendChild(track);
      card.appendChild(meta);

      card.addEventListener('mouseenter', () => setHighlightedTarget(det.id, false));
      card.addEventListener('mouseleave', () => setHighlightedTarget(null, false));
      card.addEventListener('focus', () => setHighlightedTarget(det.id, false));
      card.addEventListener('blur', () => setHighlightedTarget(null, false));
      card.addEventListener('click', () => {
        if (state.viewMode !== 'hud') {
          switchViewMode('hud');
        }
        setHighlightedTarget(det.id, true);
      });

      dom.targetList.appendChild(card);
    });
  }

  function handleCanvasHover(ev) {
    if (state.viewMode !== 'hud' || state.lockedDetId !== null) return;
    const rect = dom.hudCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const nx = (ev.clientX - rect.left) / rect.width;
    const ny = (ev.clientY - rect.top) / rect.height;
    const detections = getFilteredDetections();

    let bestMatch = null;
    let smallestArea = Infinity;
    detections.forEach((det) => {
      if (!Array.isArray(det.bbox_norm) || det.bbox_norm.length !== 4) return;
      const [x1, y1, x2, y2] = det.bbox_norm;
      if (nx >= x1 && nx <= x2 && ny >= y1 && ny <= y2) {
        const area = (x2 - x1) * (y2 - y1);
        if (area < smallestArea) {
          smallestArea = area;
          bestMatch = det;
        }
      }
    });

    const nextId = bestMatch ? bestMatch.id : null;
    if (nextId !== state.highlightedDetId) {
      setHighlightedTarget(nextId, false);
    }
  }

  function downloadAnnotatedImage() {
    if (!state.lastResult) return;
    const src = state.lastResult.annotated_image_b64 || state.lastResult.annotated_image_url;
    if (!src) return;

    const baseName = (state.sourceLabel || 'sentinel_cikti').replace(/\.[^/.]+$/, '');
    const link = document.createElement('a');
    link.href = src;
    link.download = `${baseName}_sentinel_tespit.jpg`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function downloadJsonReport() {
    if (!state.lastResult) return;
    const baseName = (state.sourceLabel || 'sentinel_rapor').replace(/\.[^/.]+$/, '');
    const payload = {
      platform: 'SENTINEL Taktik Hava & Uydu Hedef Tespit Konsolu',
      generated_at: new Date().toISOString(),
      source: state.sourceLabel,
      model_used: state.lastResult.model_used,
      device_used: state.lastResult.device_used,
      inference_ms: state.lastResult.inference_ms,
      parameters: {
        conf: Number(dom.confSlider.value),
        iou: Number(dom.iouSlider.value),
        imgsz: Number(dom.imgszSelect.value),
      },
      image_dimensions: {
        width: state.lastResult.image_width,
        height: state.lastResult.image_height,
      },
      total_detections: state.lastResult.total_detections,
      threat_summary: state.lastResult.threat_summary,
      class_counts: state.lastResult.class_counts,
      detections: (state.lastResult.detections || []).map((d) => ({
        ...d,
        class_name_tr: formatClassTr(d.class_name),
      })),
    };

    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${baseName}_taktik_rapor.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  /* =========================================================
     TAB 2: TELEMETRY KPI, INTERACTIVE 100-EPOCH SVG & GALLERY
     ========================================================= */
  function renderMetricsSection() {
    const data = state.metricsData;
    if (!data) return;

    const summary = data.summary || {};
    dom.kpiBestMap50.textContent = summary.best_map50 != null ? `%${(summary.best_map50 * 100).toFixed(2)}` : '--';
    dom.kpiBestEpochBadge.textContent = summary.best_epoch != null ? `Epoch ${summary.best_epoch}` : 'Epoch --';
    dom.kpiBestMap5095.textContent = summary.best_map50_95 != null ? `%${(summary.best_map50_95 * 100).toFixed(2)}` : '--';
    dom.kpiPrecision.textContent = summary.best_precision != null ? `%${(summary.best_precision * 100).toFixed(2)}` : '--';
    dom.kpiRecall.textContent = summary.best_recall != null ? `%${(summary.best_recall * 100).toFixed(2)}` : '--';
    dom.kpiTotalEpochs.textContent = summary.total_epochs != null ? String(summary.total_epochs) : '--';

    renderTelemetryChart();
    renderGraphsGallery();
  }

  function renderTelemetryChart() {
    const svg = dom.telemetrySvg;
    const history = (state.metricsData && state.metricsData.history) || [];
    if (!history.length) {
      svg.innerHTML = '';
      return;
    }

    const W = 960;
    const H = 360;
    const pad = { top: 24, right: 56, bottom: 38, left: 56 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const epochs = history.map((d) => Number(d.epoch));
    const minEp = Math.min(...epochs);
    const maxEp = Math.max(...epochs);
    const epSpan = Math.max(1, maxEp - minEp);

    let maxLoss = 1.0;
    history.forEach((row) => {
      if (state.activeSeries.has('train_box_loss') && row.train_box_loss != null) {
        maxLoss = Math.max(maxLoss, Number(row.train_box_loss));
      }
      if (state.activeSeries.has('val_box_loss') && row.val_box_loss != null) {
        maxLoss = Math.max(maxLoss, Number(row.val_box_loss));
      }
    });
    maxLoss = Math.ceil(maxLoss * 10) / 10;

    const xForIndex = (idx) => pad.left + ((epochs[idx] - minEp) / epSpan) * plotW;
    const yForMetric = (val) => pad.top + (1 - Math.max(0, Math.min(1, val))) * plotH;
    const yForLoss = (val) => pad.top + (1 - Math.max(0, Math.min(1, val / maxLoss))) * plotH;

    const parts = [];

    // Gridlines & dual Y-axis labels
    const ticks = [0, 0.25, 0.5, 0.75, 1.0];
    ticks.forEach((t) => {
      const y = pad.top + (1 - t) * plotH;
      parts.push(`<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(237,235,230,0.08)" stroke-width="1" />`);
      parts.push(
        `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" fill="#8E9EB0" font-family="JetBrains Mono, monospace" font-size="11">${(t * 100).toFixed(0)}%</text>`
      );
      parts.push(
        `<text x="${W - pad.right + 10}" y="${y + 4}" text-anchor="start" fill="#8E9EB0" font-family="JetBrains Mono, monospace" font-size="11">${(t * maxLoss).toFixed(2)}</text>`
      );
    });

    // Axis captions
    parts.push(`<text x="${pad.left}" y="14" fill="#D4A853" font-family="JetBrains Mono, monospace" font-size="10">METRİK (%)</text>`);
    parts.push(`<text x="${W - pad.right}" y="14" text-anchor="end" fill="#F87171" font-family="JetBrains Mono, monospace" font-size="10">BOX KAYBI</text>`);

    // X-axis epoch ticks
    const xTicks = [minEp, 20, 40, 60, 80, maxEp].filter((v, idx, arr) => v >= minEp && v <= maxEp && arr.indexOf(v) === idx);
    xTicks.forEach((ep) => {
      const x = pad.left + ((ep - minEp) / epSpan) * plotW;
      parts.push(`<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${H - pad.bottom}" stroke="rgba(237,235,230,0.05)" stroke-width="1" />`);
      parts.push(
        `<text x="${x}" y="${H - 12}" text-anchor="middle" fill="#8E9EB0" font-family="JetBrains Mono, monospace" font-size="11">Ep ${ep}</text>`
      );
    });

    // Series polylines
    SERIES_CONFIG.forEach((s) => {
      if (!state.activeSeries.has(s.key)) return;
      const pts = [];
      history.forEach((row, idx) => {
        const val = Number(row[s.key]);
        if (Number.isNaN(val)) return;
        const x = xForIndex(idx).toFixed(2);
        const y = (s.axis === 'metric' ? yForMetric(val) : yForLoss(val)).toFixed(2);
        pts.push(`${x},${y}`);
      });
      if (!pts.length) return;
      const dashAttr = s.dashed ? ' stroke-dasharray="6 4"' : '';
      parts.push(
        `<polyline fill="none" stroke="${s.color}" stroke-width="2"${dashAttr} stroke-linejoin="round" stroke-linecap="round" points="${pts.join(' ')}" />`
      );
    });

    // Interactive crosshair group
    parts.push('<g id="chartCrosshair" visibility="hidden">');
    parts.push(`<line id="crosshairLine" x1="0" y1="${pad.top}" x2="0" y2="${H - pad.bottom}" stroke="rgba(212,168,83,0.7)" stroke-width="1" stroke-dasharray="4 3" />`);
    SERIES_CONFIG.forEach((s) => {
      parts.push(`<circle id="dot-${s.key}" cx="0" cy="0" r="4" fill="${s.color}" stroke="#0B1014" stroke-width="1.5" visibility="hidden" />`);
    });
    parts.push('</g>');

    // Invisible hover capture layer
    parts.push(`<rect id="chartHitRect" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent" />`);

    svg.innerHTML = parts.join('');

    const hitRect = svg.getElementById('chartHitRect');
    const crosshair = svg.getElementById('chartCrosshair');
    const crosshairLine = svg.getElementById('crosshairLine');

    if (!hitRect || !crosshair) return;

    hitRect.addEventListener('mousemove', (ev) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / rect.width) * W;
      const ratio = Math.max(0, Math.min(1, (relX - pad.left) / plotW));
      const idx = Math.min(history.length - 1, Math.max(0, Math.round(ratio * (history.length - 1))));
      const row = history[idx];
      const cx = xForIndex(idx);

      crosshair.setAttribute('visibility', 'visible');
      crosshairLine.setAttribute('x1', cx.toFixed(2));
      crosshairLine.setAttribute('x2', cx.toFixed(2));

      const tooltipLines = [
        `<div class="tooltip-row"><span style="color:#D4A853;font-weight:700">Epoch ${row.epoch} / ${maxEp}</span></div>`,
      ];

      SERIES_CONFIG.forEach((s) => {
        const dot = svg.getElementById(`dot-${s.key}`);
        if (!state.activeSeries.has(s.key)) {
          if (dot) dot.setAttribute('visibility', 'hidden');
          return;
        }
        const val = Number(row[s.key]);
        const cy = s.axis === 'metric' ? yForMetric(val) : yForLoss(val);
        if (dot) {
          dot.setAttribute('cx', cx.toFixed(2));
          dot.setAttribute('cy', cy.toFixed(2));
          dot.setAttribute('visibility', 'visible');
        }
        const formatted = s.axis === 'metric' ? `%${(val * 100).toFixed(2)}` : val.toFixed(4);
        tooltipLines.push(
          `<div class="tooltip-row"><span style="color:${s.color}">${s.label}</span><span>${formatted}</span></div>`
        );
      });

      dom.chartTooltip.innerHTML = tooltipLines.join('');
      dom.chartTooltip.hidden = false;

      const stageRect = dom.chartStage.getBoundingClientRect();
      const pointerLeft = ev.clientX - stageRect.left;
      const placeLeft = pointerLeft > stageRect.width * 0.62;
      dom.chartTooltip.style.left = placeLeft ? `${Math.max(12, pointerLeft - 216)}px` : `${Math.min(stageRect.width - 212, pointerLeft + 16)}px`;
    });

    hitRect.addEventListener('mouseleave', () => {
      crosshair.setAttribute('visibility', 'hidden');
      dom.chartTooltip.hidden = true;
    });
  }

  function renderGraphsGallery() {
    const graphs = (state.metricsData && state.metricsData.graphs) || [];
    if (!graphs.length) {
      dom.graphCountBadge.textContent = '0 Görsel';
      dom.graphsGallery.innerHTML = '<div class="target-empty-state">Değerlendirme grafiği bulunamadı.</div>';
      return;
    }

    const sorted = [...graphs].sort((a, b) => {
      const ia = PREFERRED_GRAPH_ORDER.indexOf(a.filename);
      const ib = PREFERRED_GRAPH_ORDER.indexOf(b.filename);
      const ra = ia === -1 ? 999 : ia;
      const rb = ib === -1 ? 999 : ib;
      return ra - rb || a.filename.localeCompare(b.filename);
    });

    dom.graphCountBadge.textContent = `${sorted.length} Görsel`;
    dom.graphsGallery.innerHTML = '';

    sorted.forEach((g) => {
      const title = GRAPH_TITLES_TR[g.filename] || g.name || g.filename;
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'graph-card';

      const thumbWrap = document.createElement('div');
      thumbWrap.className = 'graph-thumb-wrap';
      const img = document.createElement('img');
      img.className = 'graph-thumb';
      img.src = g.url;
      img.alt = title;
      img.loading = 'lazy';
      thumbWrap.appendChild(img);

      const caption = document.createElement('div');
      caption.className = 'graph-caption';
      const nameSpan = document.createElement('span');
      nameSpan.className = 'graph-name';
      nameSpan.textContent = title;
      const fileSpan = document.createElement('span');
      fileSpan.className = 'graph-file';
      fileSpan.textContent = g.filename;

      caption.appendChild(nameSpan);
      caption.appendChild(fileSpan);

      card.appendChild(thumbWrap);
      card.appendChild(caption);
      card.addEventListener('click', () => openLightbox(title, g.url));
      dom.graphsGallery.appendChild(card);
    });
  }

  function openLightbox(title, url) {
    dom.lightboxTitle.textContent = title;
    dom.lightboxImage.src = url;
    dom.lightboxImage.alt = title;
    dom.lightboxModal.hidden = false;
  }

  function closeLightbox() {
    dom.lightboxModal.hidden = true;
    dom.lightboxImage.src = '';
  }

  /* =========================================================
     INITIAL DATA FETCHING
     ========================================================= */
  async function loadHealth() {
    try {
      const res = await fetch('/api/health');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      dom.hardwareDot.classList.toggle('is-cuda', Boolean(data.cuda_available));
      dom.hardwareDot.classList.remove('is-error');
      dom.hardwareLabel.textContent = data.cuda_available ? `CUDA · ${data.device}` : `CPU · ${data.device}`;

      if (Array.isArray(data.available_models) && data.available_models.length) {
        dom.modelSelect.innerHTML = '';
        data.available_models.forEach((m) => {
          const opt = document.createElement('option');
          opt.value = m.name;
          opt.textContent = m.size_mb ? `${m.name} (${m.size_mb} MB)` : m.name;
          if (m.name === data.default_model) {
            opt.selected = true;
          }
          dom.modelSelect.appendChild(opt);
        });
      }
    } catch (err) {
      dom.hardwareDot.classList.remove('is-cuda');
      dom.hardwareDot.classList.add('is-error');
      dom.hardwareLabel.textContent = 'Bağlantı Hatası';
      showBanner('Sunucu sağlık kontrolüne (/api/health) erişilemedi.');
    }
  }

  async function loadSamplesAndAutoDetect() {
    try {
      const res = await fetch('/api/samples');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.samples = Array.isArray(data.samples) ? data.samples : [];
      renderSampleStrip();

      if (state.samples.length > 0) {
        selectSample(state.samples[0]);
      }
    } catch (err) {
      dom.sampleStrip.innerHTML = '<div class="sample-skeleton">Örnek görüntüler yüklenemedi.</div>';
    }
  }

  async function loadMetrics() {
    try {
      const res = await fetch('/api/metrics');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.metricsData = await res.json();
      renderMetricsSection();
    } catch (err) {
      dom.graphsGallery.innerHTML = '<div class="target-empty-state">Eğitim telemetrisi yüklenemedi.</div>';
    }
  }

  function bindEvents() {
    dom.tabBtnRecon.addEventListener('click', () => switchTab('recon'));
    dom.tabBtnTelemetry.addEventListener('click', () => switchTab('telemetry'));

    dom.modeButtons.forEach((btn) => {
      btn.addEventListener('click', () => switchViewMode(btn.dataset.mode));
    });

    dom.confSlider.addEventListener('input', () => {
      dom.confValue.textContent = Number(dom.confSlider.value).toFixed(2);
    });

    dom.iouSlider.addEventListener('input', () => {
      dom.iouValue.textContent = Number(dom.iouSlider.value).toFixed(2);
    });

    dom.reanalyzeBtn.addEventListener('click', () => runDetection());
    dom.modelSelect.addEventListener('change', () => runDetection());
    dom.imgszSelect.addEventListener('change', () => runDetection());

    dom.downloadImgBtn.addEventListener('click', downloadAnnotatedImage);
    dom.downloadJsonBtn.addEventListener('click', downloadJsonReport);

    // Upload click & keyboard
    dom.dropZone.addEventListener('click', () => dom.fileInput.click());
    dom.dropZone.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' || ev.key === ' ') {
        ev.preventDefault();
        dom.fileInput.click();
      }
    });
    dom.fileInput.addEventListener('change', (ev) => {
      const file = ev.target.files && ev.target.files[0];
      dom.fileInput.value = '';
      if (file) handleSelectedFile(file);
    });

    // Drag-and-drop on both dropZone and viewportStage
    [dom.dropZone, dom.viewportStage].forEach((zone) => {
      zone.addEventListener('dragover', (ev) => {
        ev.preventDefault();
        zone.classList.add('is-dragover');
      });
      zone.addEventListener('dragleave', () => {
        zone.classList.remove('is-dragover');
      });
      zone.addEventListener('drop', (ev) => {
        ev.preventDefault();
        zone.classList.remove('is-dragover');
        const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
        if (file) handleSelectedFile(file);
      });
    });

    // Threat tiles filter toggle
    dom.threatTiles.forEach((tile) => {
      tile.addEventListener('click', () => {
        const threatKey = tile.dataset.threat;
        state.selectedThreatFilter = state.selectedThreatFilter === threatKey ? null : threatKey;
        renderIntelligenceDossier();
        syncCanvasSizeAndDraw();
      });
    });

    // Canvas redraw on image load & resize
    dom.viewportImage.onload = () => {
      syncCanvasSizeAndDraw();
      requestAnimationFrame(() => syncCanvasSizeAndDraw());
    };
    if (typeof ResizeObserver !== 'undefined') {
      const observer = new ResizeObserver(() => syncCanvasSizeAndDraw());
      observer.observe(dom.viewportImage);
    }
    window.addEventListener('resize', () => syncCanvasSizeAndDraw());

    // Canvas hover interaction
    dom.hudCanvas.addEventListener('mousemove', handleCanvasHover);
    dom.hudCanvas.addEventListener('mouseleave', () => {
      if (state.lockedDetId === null) {
        setHighlightedTarget(null, false);
      }
    });

    // Telemetry series toggles
    dom.chartSeriesToggles.querySelectorAll('.series-toggle').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.series;
        if (state.activeSeries.has(key)) {
          if (state.activeSeries.size === 1) return;
          state.activeSeries.delete(key);
          btn.classList.remove('is-active');
        } else {
          state.activeSeries.add(key);
          btn.classList.add('is-active');
        }
        renderTelemetryChart();
      });
    });

    // Lightbox modal close
    dom.lightboxCloseBtn.addEventListener('click', closeLightbox);
    dom.lightboxModal.addEventListener('click', (ev) => {
      if (ev.target && ev.target.dataset && ev.target.dataset.closeLightbox === 'true') {
        closeLightbox();
      }
    });
    document.addEventListener('keydown', (ev) => {
      if (ev.key === 'Escape' && !dom.lightboxModal.hidden) {
        closeLightbox();
      }
    });
  }

  function init() {
    cacheDom();
    bindEvents();
    loadHealth();
    loadSamplesAndAutoDetect();
    loadMetrics();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
