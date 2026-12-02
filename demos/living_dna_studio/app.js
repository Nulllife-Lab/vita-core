/**
 * VITA Living DNA Studio — Ultra-Minimalist Morphogenesis & Chimera Controller
 */
(async function () {
  "use strict";

  const { mountTopbar, sharedSurface, removeWhiteMatte, demoPng, reportActivity } = window.VitaDemosRegistry;
  const DNAEngine = window.VitaDNAEngine;
  const Studio = window.LivingDNAStudioEngine;

  mountTopbar({ activeDemoId: "living_dna_studio", basePath: "../" });

  // ---------------------------------------------------------------------------
  // DOM References
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById("studio-canvas");
  const ctx = canvas.getContext("2d");
  const canvasFrame = document.getElementById("canvas-frame");
  const splitHandle = document.getElementById("split-handle");
  const splitKnob = document.getElementById("split-knob");
  const dropHint = document.getElementById("drop-hint");

  const btnPlayPause = document.getElementById("btn-play-pause");
  const iconPause = document.getElementById("icon-pause");
  const iconPlay = document.getElementById("icon-play");
  const btnStepOnce = document.getElementById("btn-step-once");
  const btnLazarus = document.getElementById("btn-lazarus");
  const elSparseStat = document.getElementById("sparse-stat");

  const elPresetGrid = document.getElementById("preset-grid");
  const elChimeraTray = document.getElementById("chimera-tray");
  const elSpeciesBGrid = document.getElementById("species-b-grid");
  const btnSwapAB = document.getElementById("btn-swap-ab");

  const elPaintTray = document.getElementById("paint-tray");
  const elPaintSwatches = document.getElementById("paint-swatches");
  const btnPaintEraser = document.getElementById("btn-paint-eraser");
  const btnPaintClear = document.getElementById("btn-paint-clear");
  const btnUploadImage = document.getElementById("btn-upload-image");
  const elInputImageFile = document.getElementById("input-image-file");
  const btnCompileDna = document.getElementById("btn-compile-dna");
  const elPaintError = document.getElementById("paint-error");

  const elSliderBrush = document.getElementById("slider-brush");
  const elValBrush = document.getElementById("val-brush");

  const elMCompileMs = document.getElementById("m-compile-ms");
  const elSliderFireRate = document.getElementById("slider-fire-rate");
  const elValFireRate = document.getElementById("val-fire-rate");
  const elSliderSpeed = document.getElementById("slider-speed");
  const elValSpeed = document.getElementById("val-speed");
  const elSliderAngle = document.getElementById("slider-angle");
  const elValAngle = document.getElementById("val-angle");
  const elSliderScale = document.getElementById("slider-scale");
  const elValScale = document.getElementById("val-scale");

  const btnH10 = document.getElementById("btn-h10");
  const btnSparse = document.getElementById("btn-sparse");
  const btnExportDna = document.getElementById("btn-export-dna");
  const btnExportPng = document.getElementById("btn-export-png");
  const btnResetPhysics = document.getElementById("btn-reset-physics");

  // ---------------------------------------------------------------------------
  // Built-In Presets + Custom DNA Catalog
  // ---------------------------------------------------------------------------
  const FIELD_SIZE = Studio.FIELD_SIZE;
  const presets = Studio.buildAllPresets(DNAEngine);
  const dnaCatalog = Object.assign({}, presets.byId);
  const fieldCatalog = Object.assign({}, presets.fields);

  async function loadOrganism({ id, name, src }) {
    const image = new Image();
    image.alt = "";
    image.decoding = "async";
    image.src = src;
    await image.decode();
    image.width = image.height = FIELD_SIZE;

    const source = document.createElement("canvas");
    source.width = image.naturalWidth;
    source.height = image.naturalHeight;
    const sourceCtx = source.getContext("2d", { willReadFrequently: true });
    sourceCtx.drawImage(image, 0, 0, source.width, source.height);
    const pixels = sourceCtx.getImageData(0, 0, source.width, source.height).data;
    const { rgba, supportMask, left, top, width, height } = Studio.sampleArtworkField(pixels, source.width, source.height);
    const dna = Studio.compileCustomRGBAToDNA(rgba, FIELD_SIZE, FIELD_SIZE, DNAEngine, {
      name: "vita_" + id, alphaThreshold: 0, supportMask,
    });
    return { id, name, image, dna, left, top, width, height };
  }

  const organisms = new Map();
  const loads = await Promise.allSettled((window.VitaOrganismImages || []).map(loadOrganism));
  for (const load of loads) {
    if (load.status === "fulfilled") {
      const item = load.value;
      organisms.set(item.id, item);
      dnaCatalog[item.id] = item.dna;
    } else {
      console.warn("Studio could not load an organism illustration", load.reason);
    }
  }
  const catalogList = [...organisms.values(), ...presets.defs];

  // Paint drafting buffer (72x72 straight Float32 RGBA in [0, 1])
  const paintBuffer = new Float32Array(FIELD_SIZE * FIELD_SIZE * 4);

  // Offscreen pixel buffers
  const offCanvas = document.createElement("canvas");
  const offCtx = offCanvas.getContext("2d");
  let offImgData = null;

  const paintOffCanvas = document.createElement("canvas");
  paintOffCanvas.width = FIELD_SIZE;
  paintOffCanvas.height = FIELD_SIZE;
  const paintOffCtx = paintOffCanvas.getContext("2d");
  const paintOffImgData = paintOffCtx.createImageData(FIELD_SIZE, FIELD_SIZE);

  // ---------------------------------------------------------------------------
  // Application State
  // ---------------------------------------------------------------------------
  const state = {
    running: true,
    viewMode: "tissue", // "tissue" | "split" | "wound" | "uv"
    tool: "scalpel",    // "scalpel" | "seed" | "chimera" | "paint"
    speciesAId: organisms.has("zebrafish") ? "zebrafish" : "heart",
    speciesBId: organisms.has("tardigrade") ? "tardigrade" : "smiley",
    splitRatio: 0.5,
    brushRadius: 6,
    fireRate: 0.5,
    stepsPerFrame: 2,
    angleDeg: 0,
    scale: 1.0,
    h10Brake: true,
    sparseMode: true,
    // Paint state
    paintColorIdx: 0,
    paintEraser: false,
    // Pointer state
    pointerDown: false,
    draggingSplit: false,
    lastPointerPos: null,
    chimeraStrokeAnchor: null, // null -> body-aligned; { y, x } -> ectopic graft
    dragCounter: 0,
  };

  // Multi-Species Cellular Engine
  const engine = new Studio.MultiSpeciesDNAEngine(
    dnaCatalog[state.speciesAId],
    dnaCatalog[state.speciesBId],
    { margin: Studio.DEFAULT_MARGIN, colorDamping: 0.52 }
  );
  offCanvas.width = engine.gridW;
  offCanvas.height = engine.gridH;
  offImgData = offCtx.createImageData(engine.gridW, engine.gridH);

  // ---------------------------------------------------------------------------
  // Preset thumbnails
  // ---------------------------------------------------------------------------
  function drawFieldToMiniCanvas(miniCanvas, fieldObj) {
    const W = fieldObj.width;
    const H = fieldObj.height;
    miniCanvas.width = W;
    miniCanvas.height = H;
    const mCtx = miniCanvas.getContext("2d");
    const img = mCtx.createImageData(W, H);
    const px = img.data;
    const rgba = fieldObj.rgba;
    for (let i = 0; i < W * H; i++) {
      const o = i * 4;
      const a = rgba[o + 3];
      px[o + 0] = Math.round((rgba[o + 0] * a + (1 - a)) * 255);
      px[o + 1] = Math.round((rgba[o + 1] * a + (1 - a)) * 255);
      px[o + 2] = Math.round((rgba[o + 2] * a + (1 - a)) * 255);
      px[o + 3] = 255;
    }
    mCtx.putImageData(img, 0, 0);
  }

  function rebuildPresetButtons() {
    elPresetGrid.innerHTML = "";
    elSpeciesBGrid.innerHTML = "";

    for (const item of catalogList) {
      // Main Species A preset button
      const btnA = document.createElement("button");
      btnA.className = "preset-btn" + (item.id === state.speciesAId ? " active" : "");
      btnA.dataset.id = item.id;
      btnA.title = item.name;
      btnA.setAttribute("aria-label", `Select ${item.name} DNA`);
      const thumbnail = item.image ? item.image.cloneNode() : document.createElement("canvas");
      if (!item.image) drawFieldToMiniCanvas(thumbnail, fieldCatalog[item.id]);
      btnA.setAttribute("aria-pressed", String(item.id === state.speciesAId));
      btnA.appendChild(thumbnail);
      btnA.addEventListener("click", () => selectSpeciesA(item.id));
      elPresetGrid.appendChild(btnA);

      // Chimera Species B button
      const btnB = document.createElement("button");
      btnB.className = "species-b-btn" + (item.id === state.speciesBId ? " active" : "");
      btnB.dataset.id = item.id;
      btnB.title = `Species B: ${item.name}`;
      btnB.setAttribute("aria-label", `Select Chimera Species B: ${item.name}`);
      const donorThumbnail = thumbnail.cloneNode();
      if (!item.image) donorThumbnail.getContext("2d").drawImage(thumbnail, 0, 0);
      btnB.setAttribute("aria-pressed", String(item.id === state.speciesBId));
      btnB.appendChild(donorThumbnail);
      btnB.addEventListener("click", () => selectSpeciesB(item.id));
      elSpeciesBGrid.appendChild(btnB);
    }
  }

  function syncPresetHighlights() {
    elPresetGrid.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.id === state.speciesAId);
      b.setAttribute("aria-pressed", String(b.dataset.id === state.speciesAId));
    });
    elSpeciesBGrid.querySelectorAll(".species-b-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.id === state.speciesBId);
      b.setAttribute("aria-pressed", String(b.dataset.id === state.speciesBId));
    });
  }

  function updateCompileBadge(dna) {
    if (!dna) return;
    const kb = (dna.payloadBytes / 1024).toFixed(1);
    elMCompileMs.textContent = `${dna.compileMs.toFixed(1)} ms · ${kb} KB`;
  }

  function selectSpeciesA(id) {
    if (!dnaCatalog[id]) return;
    state.speciesAId = id;
    const preserveChimera = state.tool === "chimera" && engine.lastSpecies1Alive > 0;
    if (state.tool === "paint") {
      setTool("scalpel");
    }
    const nextDna = dnaCatalog[id];
    if (engine.lastAliveCells === 0) {
      engine.hotSwapDNA(nextDna, 0, true);
      engine.seedSingleCell();
    } else {
      engine.hotSwapDNA(nextDna, 0, !preserveChimera);
    }
    state.running = true;
    syncPlayIcons();
    syncPresetHighlights();
    updateCompileBadge(nextDna);
  }

  function selectSpeciesB(id) {
    if (!dnaCatalog[id]) return;
    state.speciesBId = id;
    engine.setSpeciesB(dnaCatalog[id]);
    syncPresetHighlights();
  }

  // ---------------------------------------------------------------------------
  // Paint 4-Color Swatches
  // ---------------------------------------------------------------------------
  function buildPaintSwatches() {
    elPaintSwatches.innerHTML = "";
    Studio.PAINT_PALETTE.forEach((sw, idx) => {
      const btn = document.createElement("button");
      btn.className = "swatch-btn" + (idx === state.paintColorIdx && !state.paintEraser ? " active" : "");
      btn.style.background = sw.hex;
      btn.title = sw.name;
      btn.setAttribute("aria-label", sw.name);
      btn.addEventListener("click", () => {
        state.paintColorIdx = idx;
        state.paintEraser = false;
        syncPaintControls();
      });
      elPaintSwatches.appendChild(btn);
    });
  }

  function syncPaintControls() {
    elPaintSwatches.querySelectorAll(".swatch-btn").forEach((b, idx) => {
      b.classList.toggle("active", !state.paintEraser && idx === state.paintColorIdx);
    });
    btnPaintEraser.classList.toggle("active", state.paintEraser);
  }

  // ---------------------------------------------------------------------------
  // Tool & View Mode Management
  // ---------------------------------------------------------------------------
  function syncPlayIcons() {
    iconPause.style.display = state.running ? "block" : "none";
    iconPlay.style.display = state.running ? "none" : "block";
  }

  function updateSplitUI() {
    if (state.viewMode === "split" && state.tool !== "paint") {
      splitHandle.classList.add("visible");
      splitHandle.style.left = `${state.splitRatio * 100}%`;
    } else {
      splitHandle.classList.remove("visible");
    }
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    document.querySelectorAll("#view-mode-tabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === mode);
    });
    updateSplitUI();
  }

  function setTool(tool) {
    state.tool = tool;
    document.querySelectorAll("#tool-tabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.tool === tool);
    });
    elChimeraTray.hidden = tool !== "chimera";
    elPaintTray.hidden = tool !== "paint";
    canvasFrame.classList.toggle("is-paint-mode", tool === "paint");
    elPaintError.style.display = "none";

    if (tool === "scalpel") {
      canvasFrame.title = "Drag to slice organisms & watch exact local 3x3 regeneration";
    } else if (tool === "seed") {
      canvasFrame.title = "Click anywhere to drop a 1-pixel ectopic seed";
    } else if (tool === "chimera") {
      canvasFrame.title = "Brush living Species B cells into Species A";
    } else if (tool === "paint") {
      canvasFrame.title = "Draw freehand or drop a PNG/JPG/SVG image, then click Compile DNA";
    }
    updateSplitUI();
  }

  // ---------------------------------------------------------------------------
  // Paint Buffer Drawing + Custom DNA Compilation & Image Drop/Upload
  // ---------------------------------------------------------------------------
  function paintCircle(cy, cx, radius, rgb, erase) {
    const N = FIELD_SIZE;
    const y0 = Math.max(0, Math.floor(cy - radius - 1));
    const y1 = Math.min(N - 1, Math.ceil(cy + radius + 1));
    const x0 = Math.max(0, Math.floor(cx - radius - 1));
    const x1 = Math.min(N - 1, Math.ceil(cx + radius + 1));

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const d = Math.hypot(x - cx, y - cy);
        const cov = Math.max(0, Math.min(1, radius + 0.55 - d));
        if (cov <= 0) continue;
        const o = (y * N + x) * 4;
        if (erase) {
          const nextA = paintBuffer[o + 3] * (1 - cov);
          paintBuffer[o + 3] = nextA < 0.02 ? 0 : nextA;
          if (paintBuffer[o + 3] === 0) {
            paintBuffer[o + 0] = 0;
            paintBuffer[o + 1] = 0;
            paintBuffer[o + 2] = 0;
          }
        } else {
          const sa = cov;
          const da = paintBuffer[o + 3];
          const outA = sa + da * (1 - sa);
          if (outA > 1e-6) {
            paintBuffer[o + 0] = (rgb[0] * sa + paintBuffer[o + 0] * da * (1 - sa)) / outA;
            paintBuffer[o + 1] = (rgb[1] * sa + paintBuffer[o + 1] * da * (1 - sa)) / outA;
            paintBuffer[o + 2] = (rgb[2] * sa + paintBuffer[o + 2] * da * (1 - sa)) / outA;
            paintBuffer[o + 3] = outA;
          }
        }
      }
    }
  }

  function paintLine(y0, x0, y1, x1, radius, rgb, erase) {
    const dist = Math.hypot(y1 - y0, x1 - x0);
    const steps = Math.max(1, Math.ceil(dist / Math.max(0.6, radius * 0.4)));
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      paintCircle(y0 + (y1 - y0) * t, x0 + (x1 - x0) * t, radius, rgb, erase);
    }
  }

  function compileCustomAndGrow(name = "custom_dna") {
    try {
      const customDna = Studio.compileCustomRGBAToDNA(
        paintBuffer,
        FIELD_SIZE,
        FIELD_SIZE,
        DNAEngine,
        { name }
      );
      elPaintError.style.display = "none";

      // Store in catalog so user can switch back to Custom or even Chimera-graft it!
      dnaCatalog.custom = customDna;
      fieldCatalog.custom = {
        rgba: new Float32Array(paintBuffer),
        width: FIELD_SIZE,
        height: FIELD_SIZE,
      };
      if (!catalogList.some((c) => c.id === "custom")) {
        catalogList.push({ id: "custom", name: "Custom" });
      }
      state.speciesAId = "custom";
      rebuildPresetButtons();

      // Switch to live dish and grow from 1 single cell!
      engine.hotSwapDNA(customDna, 0, true);
      engine.seedSingleCell();
      state.running = true;
      syncPlayIcons();
      setTool("scalpel");
      updateCompileBadge(customDna);
    } catch (err) {
      elPaintError.textContent = err.message;
      elPaintError.style.display = "block";
    }
  }

  function handleImageFile(file, autoCompileIfLive = true) {
    if (!file) return;
    const isImg =
      (file.type && file.type.startsWith("image/")) ||
      /\.(png|jpe?g|svg|webp|gif)$/i.test(file.name || "");
    if (!isImg) {
      elPaintError.textContent = "Unsupported file (use PNG, JPG, or SVG).";
      elPaintError.style.display = "block";
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const natW = img.naturalWidth || 128;
        const natH = img.naturalHeight || 128;
        const maxDim = 256;
        const scale = Math.min(1, maxDim / Math.max(natW, natH));
        const srcW = Math.max(4, Math.round(natW * scale));
        const srcH = Math.max(4, Math.round(natH * scale));

        const tmpCanvas = document.createElement("canvas");
        tmpCanvas.width = srcW;
        tmpCanvas.height = srcH;
        const tmpCtx = tmpCanvas.getContext("2d");
        tmpCtx.clearRect(0, 0, srcW, srcH);
        tmpCtx.drawImage(img, 0, 0, srcW, srcH);

        const raw = tmpCtx.getImageData(0, 0, srcW, srcH).data;
        const field = Studio.prepareImageDataToField(raw, srcW, srcH, FIELD_SIZE);
        paintBuffer.set(field);
        elPaintError.style.display = "none";

        const baseName = (file.name || "custom_image")
          .replace(/\.[^.]+$/, "")
          .replace(/[^a-zA-Z0-9_-]+/g, "_")
          .slice(0, 28) || "custom_image";

        if (autoCompileIfLive && state.tool !== "paint") {
          compileCustomAndGrow(`vita_${baseName}`);
        }
      };
      img.onerror = () => {
        elPaintError.textContent = "Could not decode image file.";
        elPaintError.style.display = "block";
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  }

  // ---------------------------------------------------------------------------
  // Minimal Ink-on-Paper Renderer (Living Tissue / Split / Wound+Scaffold / UV)
  // ---------------------------------------------------------------------------
  function renderCellPixel(mode, i, pxOut, pIdx, transparent) {
    const alive = engine.m[i] > 0.5;
    const w = engine.w[i];
    const sp = engine.species[i];

    if (mode === "wound") {
      const isActive = engine.activeMask[i] === 1;
      const t = Math.min(1.0, w * 0.9);
      if (t > 0.025) {
        let r, g, b;
        if (t < 0.45) {
          const u = t / 0.45;
          r = 219 + (15 - 219) * u;
          g = 234 + (95 - 234) * u;
          b = 254 + (140 - 254) * u;
        } else {
          const u = (t - 0.45) / 0.55;
          r = 15 + (205 - 15) * u;
          g = 95 + (62 - 95) * u;
          b = 140 + (48 - 140) * u;
        }
        pxOut[pIdx] = r; pxOut[pIdx + 1] = g; pxOut[pIdx + 2] = b;
      } else if (isActive) {
        pxOut[pIdx] = 228; pxOut[pIdx + 1] = 239; pxOut[pIdx + 2] = 248;
      } else if (alive) {
        const a = engine.a[i];
        if (a < 0.08) {
          // Invisible morphogen scaffold bridge exposed in soft cyan / mint!
          if (sp === 1) {
            pxOut[pIdx] = 198; pxOut[pIdx + 1] = 240; pxOut[pIdx + 2] = 224;
          } else {
            pxOut[pIdx] = 198; pxOut[pIdx + 1] = 233; pxOut[pIdx + 2] = 246;
          }
        } else {
          // Quiet frozen visible tissue silhouette
          const v = Math.round(244 - a * 34);
          if (sp === 1) {
            pxOut[pIdx] = v - 6; pxOut[pIdx + 1] = v + 3; pxOut[pIdx + 2] = v - 2;
          } else {
            pxOut[pIdx] = v; pxOut[pIdx + 1] = v + 2; pxOut[pIdx + 2] = v + 6;
          }
        }
      } else {
        pxOut[pIdx] = 255; pxOut[pIdx + 1] = 255; pxOut[pIdx + 2] = 255;
      }
      pxOut[pIdx + 3] = transparent && !alive && !isActive && t <= 0.025 ? 0 : 255;
      return;
    }

    if (mode === "uv") {
      if (alive) {
        const uNorm = Math.max(0, Math.min(1, engine.u[i] * 0.52 + 0.5));
        const vNorm = Math.max(0, Math.min(1, engine.v[i] * 0.52 + 0.5));
        const a = engine.a[i];
        let r = 64 + uNorm * 176;
        let g = 110 + (1 - uNorm) * 65 + vNorm * 65;
        let b = 102 + vNorm * 138;
        if (a < 0.08) {
          // Invisible scaffold carries continuous morphogen GPS (shown softly over paper)
          r = 255 * 0.72 + r * 0.28;
          g = 255 * 0.72 + g * 0.28;
          b = 255 * 0.72 + b * 0.28;
        }
        pxOut[pIdx] = r; pxOut[pIdx + 1] = g; pxOut[pIdx + 2] = b;
      } else if (w > 0.04) {
        const a = Math.min(0.6, w * 0.55);
        pxOut[pIdx] = 255 * (1 - a) + 15 * a;
        pxOut[pIdx + 1] = 255 * (1 - a) + 95 * a;
        pxOut[pIdx + 2] = 255 * (1 - a) + 140 * a;
      } else {
        pxOut[pIdx] = 255; pxOut[pIdx + 1] = 255; pxOut[pIdx + 2] = 255;
      }
      pxOut[pIdx + 3] = 255;
      if (transparent && !alive) {
        removeWhiteMatte(pxOut, pIdx, w > 0.04 ? Math.min(0.6, w * 0.55) : 0);
      }
      return;
    }

    // Living Tissue (Premultiplied RGBA composited cleanly onto white paper)
    if (alive) {
      const a = engine.a[i];
      let coverage = a;
      let r = (engine.r[i] + (1 - a)) * 255;
      let g = (engine.g[i] + (1 - a)) * 255;
      let b = (engine.b[i] + (1 - a)) * 255;

      // Subtle wavefront glint strictly on actively growing/healing frontier cells
      if (w > 0.09) {
        const glow = Math.min(0.58, (w - 0.09) * 0.48);
        coverage += (1 - coverage) * glow;
        if (sp === 1) {
          // Chimera Species B wavefront glint in emerald
          r = r * (1 - glow) + 25 * glow;
          g = g * (1 - glow) + 132 * glow;
          b = b * (1 - glow) + 92 * glow;
        } else {
          // Species A wavefront glint in academic teal
          r = r * (1 - glow) + 15 * glow;
          g = g * (1 - glow) + 118 * glow;
          b = b * (1 - glow) + 168 * glow;
        }
      }
      pxOut[pIdx] = r; pxOut[pIdx + 1] = g; pxOut[pIdx + 2] = b; pxOut[pIdx + 3] = 255;
      if (transparent) removeWhiteMatte(pxOut, pIdx, coverage);
    } else {
      if (w > 0.05) {
        const glow = Math.min(0.75, w * 0.65);
        pxOut[pIdx] = 255 * (1 - glow) + 212 * glow;
        pxOut[pIdx + 1] = 255 * (1 - glow) + 74 * glow;
        pxOut[pIdx + 2] = 255 * (1 - glow) + 58 * glow;
      } else {
        pxOut[pIdx] = 255; pxOut[pIdx + 1] = 255; pxOut[pIdx + 2] = 255;
      }
      pxOut[pIdx + 3] = 255;
      if (transparent) removeWhiteMatte(pxOut, pIdx, w > 0.05 ? Math.min(0.75, w * 0.65) : 0);
    }
  }

  function renderPaintCanvas(transparent) {
    const N = FIELD_SIZE;
    const px = paintOffImgData.data;
    for (let i = 0; i < N * N; i++) {
      const o = i * 4;
      const a = paintBuffer[o + 3];
      px[o + 0] = Math.round((paintBuffer[o + 0] * a + (1 - a)) * 255);
      px[o + 1] = Math.round((paintBuffer[o + 1] * a + (1 - a)) * 255);
      px[o + 2] = Math.round((paintBuffer[o + 2] * a + (1 - a)) * 255);
      px[o + 3] = 255;
      if (transparent) removeWhiteMatte(px, o, a);
    }
    paintOffCtx.putImageData(paintOffImgData, 0, 0);

    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(paintOffCanvas, 0, 0, canvas.width, canvas.height);

    // Subtle paper drafting corner marks (zero clutter)
    const pad = Math.round((4 / N) * canvas.width);
    const len = 10;
    const cw = canvas.width;
    const ch = canvas.height;
    ctx.save();
    ctx.strokeStyle = "rgba(0, 0, 0, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad, pad + len); ctx.lineTo(pad, pad); ctx.lineTo(pad + len, pad);
    ctx.moveTo(cw - pad - len, pad); ctx.lineTo(cw - pad, pad); ctx.lineTo(cw - pad, pad + len);
    ctx.moveTo(pad, ch - pad - len); ctx.lineTo(pad, ch - pad); ctx.lineTo(pad + len, ch - pad);
    ctx.moveTo(cw - pad - len, ch - pad); ctx.lineTo(cw - pad, ch - pad); ctx.lineTo(cw - pad, ch - pad - len);
    ctx.stroke();

    // Paint brush cursor preview
    if (state.lastPointerPos) {
      const { x, y } = state.lastPointerPos;
      const sx = ((x + 0.5) / N) * cw;
      const sy = ((y + 0.5) / N) * ch;
      const paintRad = Math.max(1.2, state.brushRadius * 0.45);
      const sr = (paintRad / N) * cw;
      ctx.strokeStyle = state.paintEraser
        ? "rgba(192, 57, 43, 0.8)"
        : Studio.PAINT_PALETTE[state.paintColorIdx].hex;
      ctx.lineWidth = 1.3;
      if (state.paintEraser) ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(sx, sy, sr, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Cells sharing a body origin can reveal one continuous original image.
  // Their local coordinates also distinguish displaced seeds and donor tissue.
  function addArtCell(groups, art, i, x, y, cosScale, sinScale) {
    const bodyX = art.dna.seedX + engine.u[i] * art.dna.coordScale + 0.5;
    const bodyY = art.dna.seedY + engine.v[i] * art.dna.coordScale + 0.5;
    const originX = x + 0.5 - cosScale * bodyX - sinScale * bodyY;
    const originY = y + 0.5 + sinScale * bodyX - cosScale * bodyY;
    // Round only the grouping key. Keep the texture aligned with the actual cells.
    const key = art.id + "/" + Math.round(originX * 16) + "/" + Math.round(originY * 16);
    let group = groups.get(key);
    if (!group) {
      group = { art, originX, originY, mask: new Path2D() };
      groups.set(key, group);
    }
    group.mask.rect(x, y, 1, 1);
  }

  function renderMainCanvas(transparent = sharedSurface) {
    if (state.tool === "paint") {
      renderPaintCanvas(transparent);
      return;
    }

    const W = engine.gridW;
    const H = engine.gridH;
    const px = offImgData.data;
    const splitCol = Math.round(W * state.splitRatio);
    const artA = organisms.get(state.speciesAId);
    const artB = organisms.get(state.speciesBId);
    const groups = new Map();
    const angle = state.angleDeg * Math.PI / 180;
    const cosScale = Math.cos(angle) * state.scale;
    const sinScale = Math.sin(angle) * state.scale;

    for (let y = 0; y < H; y++) {
      const rowOff = y * W;
      for (let x = 0; x < W; x++) {
        const i = rowOff + x;
        const mode = state.viewMode === "split" ? (x < splitCol ? "tissue" : "wound") : state.viewMode;
        const art = engine.species[i] === 1 ? artB : artA;
        if (mode === "tissue" && art && engine.m[i] > 0.5 && engine.w[i] <= 0.09) {
          addArtCell(groups, art, i, x, y, cosScale, sinScale);
          px.fill(transparent ? 0 : 255, i * 4, i * 4 + 4);
        } else {
          renderCellPixel(mode, i, px, i * 4, transparent);
        }
      }
    }

    offCtx.putImageData(offImgData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(offCanvas, 0, 0, canvas.width, canvas.height);

    for (const { art, mask, originX, originY } of groups.values()) {
      ctx.save();
      ctx.scale(canvas.width / W, canvas.height / H);
      ctx.clip(mask);
      ctx.transform(cosScale, -sinScale, sinScale, cosScale, originX, originY);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(art.image, art.left, art.top, art.width, art.height);
      ctx.restore();
    }

    // Subtle pulsing reticle around 1 surviving cell / freshly dropped ectopic seed
    if (engine.lazarusMarker && engine.lazarusMarker.ttl > 0) {
      const mk = engine.lazarusMarker;
      const sx = ((mk.x + 0.5) / W) * canvas.width;
      const sy = ((mk.y + 0.5) / H) * canvas.height;
      const alpha = Math.min(1, mk.ttl / 32);
      const pulse = 10 + 4.5 * Math.sin(mk.ttl * 0.25);

      ctx.save();
      ctx.strokeStyle = `rgba(192, 57, 43, ${alpha})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(sx, sy, pulse, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = `rgba(15, 95, 140, ${alpha})`;
      ctx.beginPath();
      ctx.moveTo(sx - pulse - 5, sy); ctx.lineTo(sx - 4, sy);
      ctx.moveTo(sx + 4, sy); ctx.lineTo(sx + pulse + 5, sy);
      ctx.moveTo(sx, sy - pulse - 5); ctx.lineTo(sx, sy - 4);
      ctx.moveTo(sx, sy + 4); ctx.lineTo(sx, sy + pulse + 5);
      ctx.stroke();
      ctx.restore();
    }

    // Tool hover preview
    if (state.lastPointerPos && !state.draggingSplit) {
      const { x, y } = state.lastPointerPos;
      const sx = ((x + 0.5) / W) * canvas.width;
      const sy = ((y + 0.5) / H) * canvas.height;

      ctx.save();
      if (state.tool === "seed") {
        ctx.strokeStyle = "rgba(25, 122, 86, 0.85)";
        ctx.fillStyle = "rgba(25, 122, 86, 0.85)";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.arc(sx, sy, 2.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(sx, sy, 8, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        const sr = (state.brushRadius / W) * canvas.width;
        if (state.tool === "chimera") {
          ctx.strokeStyle = state.pointerDown ? "rgba(25, 122, 86, 0.9)" : "rgba(25, 122, 86, 0.55)";
        } else {
          ctx.strokeStyle = state.pointerDown ? "rgba(192, 57, 43, 0.85)" : "rgba(15, 95, 140, 0.45)";
        }
        ctx.lineWidth = 1.3;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(sx, sy, sr, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  function updateTelemetryUI() {
    const tel = engine.getTelemetry();
    reportActivity(100 - tel.sparseSavedPct);
    elSparseStat.textContent = `${tel.sparseSavedPct.toFixed(0)}% sparse`;
    const spNote = tel.species1Alive > 0
      ? ` · A:${tel.species0Alive} B:${tel.species1Alive}`
      : ` · Alive ${tel.aliveCells}`;
    elSparseStat.title = `Step ${tel.stepCount}${spNote} · Sparse saved ${tel.sparseSavedPct.toFixed(1)}%`;
  }

  // ---------------------------------------------------------------------------
  // Pointer Interaction (Scalpel / Ectopic Seed / Chimera Graft / Paint)
  // ---------------------------------------------------------------------------
  function clientToPos(clientX, clientY) {
    const rect = canvasFrame.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    const dim = state.tool === "paint" ? FIELD_SIZE : engine.gridW;
    const dimH = state.tool === "paint" ? FIELD_SIZE : engine.gridH;
    return {
      nx,
      ny,
      x: Math.min(dim - 1, Math.floor(nx * dim)),
      y: Math.min(dimH - 1, Math.floor(ny * dimH)),
    };
  }

  splitKnob.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    state.draggingSplit = true;
    splitKnob.setPointerCapture(e.pointerId);
  });

  canvasFrame.addEventListener("pointerdown", (e) => {
    if (state.draggingSplit) return;
    const pos = clientToPos(e.clientX, e.clientY);
    state.lastPointerPos = pos;
    state.pointerDown = true;
    canvasFrame.setPointerCapture(e.pointerId);

    if (state.tool === "paint") {
      const paintRad = Math.max(1.2, state.brushRadius * 0.45);
      const rgb = Studio.PAINT_PALETTE[state.paintColorIdx].rgb;
      paintCircle(pos.y, pos.x, paintRad, rgb, state.paintEraser);
      elPaintError.style.display = "none";
      return;
    }

    if (state.tool === "scalpel") {
      engine.eraseCircle(pos.y, pos.x, state.brushRadius);
    } else if (state.tool === "seed") {
      engine.plantEctopicSeed(pos.y, pos.x, 0, Math.min(4, Math.max(2.5, state.brushRadius * 0.45)));
      state.running = true;
      syncPlayIcons();
    } else if (state.tool === "chimera") {
      const overlap = engine.hasSpeciesBOverlap(pos.y, pos.x, state.brushRadius);
      state.chimeraStrokeAnchor = overlap ? null : { y: pos.y, x: pos.x };
      engine.graftSpeciesCircle(pos.y, pos.x, state.brushRadius, 1, state.chimeraStrokeAnchor);
    }
  });

  canvasFrame.addEventListener("pointermove", (e) => {
    const prev = state.lastPointerPos;
    const pos = clientToPos(e.clientX, e.clientY);
    state.lastPointerPos = pos;

    if (state.draggingSplit) {
      state.splitRatio = Math.max(0.08, Math.min(0.92, pos.nx));
      updateSplitUI();
      return;
    }

    if (!state.pointerDown) return;

    const py = prev ? prev.y : pos.y;
    const px = prev ? prev.x : pos.x;

    if (state.tool === "paint") {
      const paintRad = Math.max(1.2, state.brushRadius * 0.45);
      const rgb = Studio.PAINT_PALETTE[state.paintColorIdx].rgb;
      paintLine(py, px, pos.y, pos.x, paintRad, rgb, state.paintEraser);
    } else if (state.tool === "scalpel") {
      engine.eraseLine(py, px, pos.y, pos.x, state.brushRadius);
    } else if (state.tool === "chimera") {
      engine.graftSpeciesLine(py, px, pos.y, pos.x, state.brushRadius, 1, state.chimeraStrokeAnchor);
    }
  });

  window.addEventListener("pointerup", () => {
    state.pointerDown = false;
    state.draggingSplit = false;
    state.chimeraStrokeAnchor = null;
  });

  canvasFrame.addEventListener("pointerleave", () => {
    state.lastPointerPos = null;
  });

  // Drag-and-Drop Local Image Support (PNG / JPG / SVG)
  canvasFrame.addEventListener("dragenter", (e) => {
    e.preventDefault();
    state.dragCounter++;
    canvasFrame.classList.add("is-dragover");
    dropHint.setAttribute("aria-hidden", "false");
  });

  canvasFrame.addEventListener("dragover", (e) => {
    e.preventDefault();
  });

  canvasFrame.addEventListener("dragleave", (e) => {
    e.preventDefault();
    state.dragCounter = Math.max(0, state.dragCounter - 1);
    if (state.dragCounter === 0) {
      canvasFrame.classList.remove("is-dragover");
      dropHint.setAttribute("aria-hidden", "true");
    }
  });

  canvasFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    state.dragCounter = 0;
    canvasFrame.classList.remove("is-dragover");
    dropHint.setAttribute("aria-hidden", "true");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleImageFile(file, true);
  });

  // ---------------------------------------------------------------------------
  // Control Wiring
  // ---------------------------------------------------------------------------
  document.querySelectorAll("#view-mode-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.tool === "paint") setTool("scalpel");
      setViewMode(btn.dataset.view);
    });
  });

  document.querySelectorAll("#tool-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => setTool(btn.dataset.tool));
  });

  btnPlayPause.addEventListener("click", () => {
    state.running = !state.running;
    syncPlayIcons();
  });

  btnStepOnce.addEventListener("click", () => {
    if (state.tool === "paint") setTool("scalpel");
    state.running = false;
    syncPlayIcons();
    engine.step({
      fireRate: state.fireRate,
      angleDeg: state.angleDeg,
      scale: state.scale,
      h10BrakeEnabled: state.h10Brake,
      sparseMode: state.sparseMode,
    });
    updateTelemetryUI();
    renderMainCanvas();
  });

  btnLazarus.addEventListener("click", () => {
    if (state.tool === "paint") setTool("scalpel");
    engine.catastrophicWipe(0.999, true);
    state.running = true;
    syncPlayIcons();
  });

  btnSwapAB.addEventListener("click", () => {
    const tmp = state.speciesAId;
    state.speciesAId = state.speciesBId;
    state.speciesBId = tmp;
    engine.hotSwapDNA(dnaCatalog[state.speciesAId], 0, false);
    engine.setSpeciesB(dnaCatalog[state.speciesBId]);
    syncPresetHighlights();
    updateCompileBadge(dnaCatalog[state.speciesAId]);
  });

  btnPaintEraser.addEventListener("click", () => {
    state.paintEraser = !state.paintEraser;
    syncPaintControls();
  });

  btnPaintClear.addEventListener("click", () => {
    paintBuffer.fill(0);
    elPaintError.style.display = "none";
  });

  btnUploadImage.addEventListener("click", () => {
    elInputImageFile.value = "";
    elInputImageFile.click();
  });

  elInputImageFile.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) handleImageFile(file, false);
  });

  btnCompileDna.addEventListener("click", () => {
    compileCustomAndGrow("vita_custom_dna");
  });

  elSliderBrush.addEventListener("input", () => {
    state.brushRadius = Number(elSliderBrush.value);
    elValBrush.textContent = `${state.brushRadius}`;
  });

  elSliderFireRate.addEventListener("input", () => {
    state.fireRate = Number(elSliderFireRate.value);
    elValFireRate.textContent = state.fireRate.toFixed(2);
  });

  elSliderSpeed.addEventListener("input", () => {
    state.stepsPerFrame = Number(elSliderSpeed.value);
    elValSpeed.textContent = `${state.stepsPerFrame}×`;
  });

  elSliderAngle.addEventListener("input", () => {
    state.angleDeg = Number(elSliderAngle.value);
    elValAngle.textContent = `${state.angleDeg}°`;
  });

  elSliderAngle.addEventListener("change", () => {
    state.angleDeg = Number(elSliderAngle.value);
    elValAngle.textContent = `${state.angleDeg}°`;
    engine.seedSingleCell();
    state.running = true;
    syncPlayIcons();
  });

  elSliderScale.addEventListener("input", () => {
    state.scale = Number(elSliderScale.value);
    elValScale.textContent = `${state.scale.toFixed(2)}×`;
  });

  elSliderScale.addEventListener("change", () => {
    state.scale = Number(elSliderScale.value);
    elValScale.textContent = `${state.scale.toFixed(2)}×`;
    engine.seedSingleCell();
    state.running = true;
    syncPlayIcons();
  });

  btnH10.addEventListener("click", () => {
    state.h10Brake = !state.h10Brake;
    btnH10.classList.toggle("active", state.h10Brake);
    btnH10.classList.toggle("danger", !state.h10Brake);
    engine.wakeAll();
  });

  btnSparse.addEventListener("click", () => {
    state.sparseMode = !state.sparseMode;
    btnSparse.classList.toggle("active", state.sparseMode);
    if (!state.sparseMode) engine.wakeAll();
  });

  btnExportDna.addEventListener("click", () => {
    const activeDna = engine.dna;
    if (!activeDna) return;
    const blob = new Blob([activeDna.toVitaJson()], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${activeDna.name}.dna.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  btnExportPng.addEventListener("click", () => {
    const url = demoPng(canvas, renderMainCanvas);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${engine.dna ? engine.dna.name : "living_dna"}.png`;
    a.click();
  });

  btnResetPhysics.addEventListener("click", () => {
    state.fireRate = 0.5;
    state.stepsPerFrame = 2;
    state.angleDeg = 0;
    state.scale = 1.0;
    state.h10Brake = true;
    state.sparseMode = true;

    elSliderFireRate.value = "0.50";
    elValFireRate.textContent = "0.50";
    elSliderSpeed.value = "2";
    elValSpeed.textContent = "2×";
    elSliderAngle.value = "0";
    elValAngle.textContent = "0°";
    elSliderScale.value = "1.00";
    elValScale.textContent = "1.00×";

    btnH10.classList.add("active");
    btnH10.classList.remove("danger");
    btnSparse.classList.add("active");

    if (state.tool === "paint") setTool("scalpel");
    engine.initializeHealthy(0);
    state.running = true;
    syncPlayIcons();
    updateTelemetryUI();
  });

  // ---------------------------------------------------------------------------
  // Main 60 FPS Animation Loop
  // ---------------------------------------------------------------------------
  function loop() {
    if (state.running && state.tool !== "paint") {
      for (let s = 0; s < state.stepsPerFrame; s++) {
        engine.step({
          fireRate: state.fireRate,
          angleDeg: state.angleDeg,
          scale: state.scale,
          h10BrakeEnabled: state.h10Brake,
          sparseMode: state.sparseMode,
        });
      }
      updateTelemetryUI();
    }

    renderMainCanvas();
    requestAnimationFrame(loop);
  }

  // ---------------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------------
  rebuildPresetButtons();
  buildPaintSwatches();
  syncPaintControls();
  syncPlayIcons();
  updateSplitUI();
  updateCompileBadge(engine.dna);

  // Match the illustrated tissue to the display resolution; cell updates still
  // use the same small grid as the procedural presets.
  new ResizeObserver(() => {
    const size = Math.round(canvas.clientWidth * window.devicePixelRatio);
    const pixels = Math.min(1050, size);
    if (pixels > 0 && pixels !== canvas.width) canvas.width = canvas.height = pixels;
  }).observe(canvas);

  // Grow the starting organism from one cell.
  engine.seedSingleCell();
  updateTelemetryUI();
  requestAnimationFrame(loop);
})();
