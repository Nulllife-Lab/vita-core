/**
 * VITA Living DNA Studio — Multi-Species Morphogenesis Engine,
 * Procedural Presets & Custom Image/Sketch DNA Compiler
 *
 * Strictly 3x3 local perception, zero global coordinates, zero global clock,
 * zero SGD. Dual Browser/Node UMD wrapper (`window.LivingDNAStudioEngine` & `module.exports`).
 */
(function (root) {
  "use strict";

  const FIELD_SIZE = 72;
  const DEFAULT_MARGIN = 14; // 72 + 2*14 = 100x100 dish (headroom for 1.35x scale & +/-35 deg rotation)

  // 8-neighbor Sobel-harmonic weights: W = [[1,2,1],[2,0,2],[1,2,1]]
  // Note: w * ox == SOBEL_X_8, w * oy == SOBEL_Y_8
  const NBR_OFFSETS = [
    [-1, -1, 1], [0, -1, 2], [1, -1, 1],
    [-1,  0, 2],             [1,  0, 2],
    [-1,  1, 1], [0,  1, 2], [1,  1, 1],
  ];

  // Restrained Distill ink palette (straight RGB in [0, 1])
  const COLORS = {
    INK:       [0.094, 0.110, 0.133], // #181c22
    INK_SOFT:  [0.361, 0.392, 0.439], // #5c6470
    TEAL:      [0.059, 0.373, 0.549], // #0f5f8c
    TEAL_SOFT: [0.196, 0.545, 0.710], // lighter academic teal
    EMERALD:   [0.098, 0.478, 0.337], // #197a56
    EMERALD_DK:[0.065, 0.340, 0.240], // deeper foliage emerald
    VERMILION: [0.753, 0.224, 0.169], // #c0392b
    CRIMSON_DK:[0.560, 0.145, 0.115], // subtle heart contour
    OCHRE:     [0.925, 0.735, 0.245], // warm editorial gold for Smiley
    PAPER:     [0.985, 0.990, 0.995], // crisp highlight
  };

  // Paint brush 4-color ink palette
  const PAINT_PALETTE = [
    { id: "ink",       hex: "#181c22", name: "Charcoal Ink", rgb: COLORS.INK },
    { id: "teal",      hex: "#0f5f8c", name: "Academic Teal", rgb: COLORS.TEAL },
    { id: "emerald",   hex: "#197a56", name: "Emerald", rgb: COLORS.EMERALD },
    { id: "vermilion", hex: "#c0392b", name: "Vermilion", rgb: COLORS.VERMILION },
  ];

  const PRESET_DEFS = [
    { id: "heart",     name: "Heart" },
    { id: "smiley",    name: "Smiley" },
    { id: "vita",      name: "VITA" },
  ];

  // ---------------------------------------------------------------------------
  // Anti-Aliased SDF Drawing Surface (H x W x 4 straight RGBA in [0, 1])
  // ---------------------------------------------------------------------------
  class Surface {
    constructor(H, W) {
      this.H = H;
      this.W = W;
      this.rgba = new Float32Array(H * W * 4);
    }

    blendPixel(y, x, rgb, alpha) {
      if (y < 0 || y >= this.H || x < 0 || x >= this.W || alpha <= 0.001) return;
      const o = (y * this.W + x) * 4;
      const sa = alpha > 1 ? 1 : alpha;
      const da = this.rgba[o + 3];
      const outA = sa + da * (1 - sa);
      if (outA <= 1e-6) return;
      this.rgba[o + 0] = (rgb[0] * sa + this.rgba[o + 0] * da * (1 - sa)) / outA;
      this.rgba[o + 1] = (rgb[1] * sa + this.rgba[o + 1] * da * (1 - sa)) / outA;
      this.rgba[o + 2] = (rgb[2] * sa + this.rgba[o + 2] * da * (1 - sa)) / outA;
      this.rgba[o + 3] = outA;
    }

    fillCircle(cx, cy, r, rgb, alpha = 1.0) {
      const y0 = Math.max(0, Math.floor(cy - r - 1));
      const y1 = Math.min(this.H - 1, Math.ceil(cy + r + 1));
      const x0 = Math.max(0, Math.floor(cx - r - 1));
      const x1 = Math.min(this.W - 1, Math.ceil(cx + r + 1));
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const d = Math.hypot(x - cx, y - cy);
          const cov = Math.max(0, Math.min(1, r + 0.55 - d));
          if (cov > 0) this.blendPixel(y, x, rgb, cov * alpha);
        }
      }
    }

    strokeCircle(cx, cy, r, thickness, rgb, alpha = 1.0) {
      const half = thickness * 0.5;
      const outer = r + half + 1;
      const y0 = Math.max(0, Math.floor(cy - outer));
      const y1 = Math.min(this.H - 1, Math.ceil(cy + outer));
      const x0 = Math.max(0, Math.floor(cx - outer));
      const x1 = Math.min(this.W - 1, Math.ceil(cx + outer));
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const d = Math.abs(Math.hypot(x - cx, y - cy) - r);
          const cov = Math.max(0, Math.min(1, half + 0.55 - d));
          if (cov > 0) this.blendPixel(y, x, rgb, cov * alpha);
        }
      }
    }

    drawArc(cx, cy, r, startRad, endRad, thickness, rgb, alpha = 1.0) {
      const steps = Math.max(12, Math.ceil(Math.abs(endRad - startRad) * r * 1.5));
      let px = cx + Math.cos(startRad) * r;
      let py = cy + Math.sin(startRad) * r;
      for (let i = 1; i <= steps; i++) {
        const a = startRad + ((endRad - startRad) * i) / steps;
        const nx = cx + Math.cos(a) * r;
        const ny = cy + Math.sin(a) * r;
        this.drawSegment(px, py, nx, ny, thickness, rgb, alpha);
        px = nx;
        py = ny;
      }
    }

    drawSegment(x0, y0, x1, y1, thickness, rgb, alpha = 1.0) {
      const half = thickness * 0.5;
      const pad = half + 1.5;
      const minX = Math.max(0, Math.floor(Math.min(x0, x1) - pad));
      const maxX = Math.min(this.W - 1, Math.ceil(Math.max(x0, x1) + pad));
      const minY = Math.max(0, Math.floor(Math.min(y0, y1) - pad));
      const maxY = Math.min(this.H - 1, Math.ceil(Math.max(y0, y1) + pad));
      const dx = x1 - x0;
      const dy = y1 - y0;
      const len2 = dx * dx + dy * dy || 1e-6;
      for (let y = minY; y <= maxY; y++) {
        for (let x = minX; x <= maxX; x++) {
          let t = ((x - x0) * dx + (y - y0) * dy) / len2;
          if (t < 0) t = 0;
          else if (t > 1) t = 1;
          const px = x0 + t * dx;
          const py = y0 + t * dy;
          const d = Math.hypot(x - px, y - py);
          const cov = Math.max(0, Math.min(1, half + 0.5 - d));
          if (cov > 0) this.blendPixel(y, x, rgb, cov * alpha);
        }
      }
    }

    drawEllipse(cx, cy, rx, ry, rotRad, rgb, alpha = 1.0) {
      const maxR = Math.max(rx, ry) + 2;
      const x0 = Math.max(0, Math.floor(cx - maxR));
      const x1 = Math.min(this.W - 1, Math.ceil(cx + maxR));
      const y0 = Math.max(0, Math.floor(cy - maxR));
      const y1 = Math.min(this.H - 1, Math.ceil(cy + maxR));
      const ca = Math.cos(rotRad);
      const sa = Math.sin(rotRad);
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const dx = x - cx;
          const dy = y - cy;
          const lx = (dx * ca + dy * sa) / rx;
          const ly = (-dx * sa + dy * ca) / ry;
          const d = Math.hypot(lx, ly);
          const cov = Math.max(0, Math.min(1, (1.0 - d) * Math.min(rx, ry) + 0.5));
          if (cov > 0) this.blendPixel(y, x, rgb, cov * alpha);
        }
      }
    }

  }

  // ---------------------------------------------------------------------------
  // Procedural symbol presets (72x72 straight RGBA)
  // ---------------------------------------------------------------------------
  function buildPresetField(id) {
    const N = FIELD_SIZE;
    const s = new Surface(N, N);
    const C = COLORS;

    switch (id) {
      case "heart": {
        // Crisp implicit algebraic heart: (x^2 + y^2 - 1)^3 - x^2 * y^3 <= 0
        const scale = 20.5;
        const cx = 35.5;
        const cy = 38.5;
        for (let y = 0; y < N; y++) {
          const ny = -(y - cy) / scale;
          for (let x = 0; x < N; x++) {
            const nx = (x - cx) / scale;
            const r2 = nx * nx + ny * ny;
            const a = r2 - 1.0;
            const f = a * a * a - nx * nx * ny * ny * ny;
            // Approximate Euclidean distance via gradient magnitude
            const dfdx = 6 * a * a * nx - 2 * nx * ny * ny * ny;
            const dfdy = 6 * a * a * ny - 3 * nx * nx * ny * ny;
            const grad = Math.hypot(dfdx, dfdy) + 1e-4;
            const distPx = (f / grad) * scale;
            const cov = Math.max(0, Math.min(1, 0.65 - distPx));
            if (cov > 0) {
              const col = distPx > -2.4 ? C.CRIMSON_DK : C.VERMILION;
              s.blendPixel(y, x, col, cov);
            }
          }
        }
        // Crisp editorial specular highlight arc on upper-left lobe
        s.drawArc(26.5, 28.5, 6.2, Math.PI * 1.05, Math.PI * 1.48, 2.3, C.PAPER, 0.92);
        break;
      }

      case "smiley": {
        // Editorial Distill smiley emblem: warm ochre disc, crisp ink ring, eyes & smile
        s.fillCircle(35.5, 35.5, 23.2, C.OCHRE, 1.0);
        s.strokeCircle(35.5, 35.5, 23.2, 2.7, C.INK, 1.0);
        // Rosy blush accents
        s.fillCircle(21.2, 38.2, 3.0, C.VERMILION, 0.45);
        s.fillCircle(49.8, 38.2, 3.0, C.VERMILION, 0.45);
        // Eyes with crisp catchlights
        s.drawEllipse(27.5, 29.2, 2.6, 3.7, 0, C.INK, 1.0);
        s.drawEllipse(43.5, 29.2, 2.6, 3.7, 0, C.INK, 1.0);
        s.fillCircle(26.7, 27.8, 1.0, C.PAPER, 1.0);
        s.fillCircle(42.7, 27.8, 1.0, C.PAPER, 1.0);
        // Crisp curved smile
        s.drawArc(35.5, 35.5, 13.0, Math.PI * 0.19, Math.PI * 0.81, 2.9, C.INK, 1.0);
        break;
      }

      case "vita":
      default: {
        // Disconnected "V I T A" wordmark bridged strictly by VITA's invisible morphogen scaffold!
        const stroke = 3.5;
        const top = 23.5;
        const bot = 48.5;

        // V (x: 8..20)
        s.drawSegment(8.5, top, 14.2, bot, stroke, C.INK, 1.0);
        s.drawSegment(19.9, top, 14.2, bot, stroke, C.INK, 1.0);

        // I (x: 26.8) with subtle academic teal tone
        s.drawSegment(26.8, top, 26.8, bot, stroke, C.TEAL, 1.0);

        // T (x: 34..47)
        s.drawSegment(34.0, top + 0.5, 47.0, top + 0.5, stroke, C.INK, 1.0);
        s.drawSegment(40.5, top + 0.5, 40.5, bot, stroke, C.INK, 1.0);

        // A (x: 51..64)
        s.drawSegment(57.5, top, 51.2, bot, stroke, C.INK, 1.0);
        s.drawSegment(57.5, top, 63.8, bot, stroke, C.INK, 1.0);
        s.drawSegment(53.5, 40.5, 61.5, 40.5, 2.7, C.INK, 1.0);
        break;
      }
    }

    return { rgba: s.rgba, height: N, width: N };
  }

  function buildPresetDNA(id, DNAEngine) {
    const { rgba, height, width } = buildPresetField(id);
    return DNAEngine.compileRGBAFieldToDNA(rgba, height, width, {
      name: `vita_${id}`,
      connectIslands: true,
      anchorCenter: true,
      seedY: Math.floor(height / 2),
      seedX: Math.floor(width / 2),
      coordScale: height / 2.0,
    });
  }

  function buildAllPresets(DNAEngine) {
    const byId = {};
    const fields = {};
    for (const def of PRESET_DEFS) {
      const f = buildPresetField(def.id);
      fields[def.id] = f;
      byId[def.id] = DNAEngine.compileRGBAFieldToDNA(f.rgba, f.height, f.width, {
        name: `vita_${def.id}`,
        connectIslands: true,
        anchorCenter: true,
        seedY: Math.floor(f.height / 2),
        seedX: Math.floor(f.width / 2),
        coordScale: f.height / 2.0,
      });
    }
    return { defs: PRESET_DEFS, byId, fields };
  }

  // ---------------------------------------------------------------------------
  // Original artwork and custom image compilation
  // ---------------------------------------------------------------------------
  // The tissue renderer clips the original PNG to living cells. Include every
  // source pixel that overlaps a cell, even a sliver between sample centers.
  function sampleArtworkField(pixels, srcW, srcH, size = FIELD_SIZE) {
    const scale = (size - 8) / Math.max(srcW, srcH);
    const width = srcW * scale;
    const height = srcH * scale;
    const left = (size - width) / 2;
    const top = (size - height) / 2;
    const rgba = new Float32Array(size * size * 4);
    const supportMask = new Uint8Array(size * size);

    for (let y = Math.floor(top); y < Math.ceil(top + height); y++) {
      const y0 = Math.max(0, (y - top) / scale);
      const y1 = Math.min(srcH, (y + 1 - top) / scale);
      for (let x = Math.floor(left); x < Math.ceil(left + width); x++) {
        const x0 = Math.max(0, (x - left) / scale);
        const x1 = Math.min(srcW, (x + 1 - left) / scale);
        let alpha = 0, red = 0, green = 0, blue = 0;
        for (let sy = Math.floor(y0); sy < y1; sy++) {
          const overlapY = Math.min(sy + 1, y1) - Math.max(sy, y0);
          for (let sx = Math.floor(x0); sx < x1; sx++) {
            const p = (sy * srcW + sx) * 4;
            if (!pixels[p + 3]) continue;
            const overlapX = Math.min(sx + 1, x1) - Math.max(sx, x0);
            const weight = pixels[p + 3] * overlapX * overlapY;
            alpha += weight;
            red += pixels[p] * weight;
            green += pixels[p + 1] * weight;
            blue += pixels[p + 2] * weight;
          }
        }
        if (alpha === 0) continue;
        const i = (y * size + x) * 4;
        rgba[i] = red / (255 * alpha);
        rgba[i + 1] = green / (255 * alpha);
        rgba[i + 2] = blue / (255 * alpha);
        rgba[i + 3] = Math.min(1, alpha * scale * scale / 255);

        // A rotated or scaled dish cell can cover artwork even when its center
        // samples the adjacent field cell. That neighbor needs transparent support.
        for (let row = y - 1; row <= y + 1; row++) {
          supportMask.fill(1, row * size + x - 1, row * size + x + 2);
        }
      }
    }
    return { rgba, supportMask, left, top, width, height };
  }

  /**
   * Convert an uploaded Uint8ClampedArray (srcW x srcH x 4) into a clean
   * targetSize x targetSize straight Float32 RGBA field with smart background
   * keying for opaque white-paper images and a guaranteed outer H10 brake margin.
   */
  function prepareImageDataToField(u8Rgba, srcW, srcH, targetSize = FIELD_SIZE) {
    const out = new Float32Array(targetSize * targetSize * 4);
    if (!u8Rgba || srcW <= 0 || srcH <= 0) return out;

    // Inspect whether image already has genuine transparency
    let hasTransparency = false;
    for (let i = 3; i < u8Rgba.length; i += 4) {
      if (u8Rgba[i] < 235) {
        hasTransparency = true;
        break;
      }
    }

    // Check corners for near-white opaque background keying (JPG / white PNG)
    const corners = [
      0,
      (srcW - 1) * 4,
      (srcH - 1) * srcW * 4,
      ((srcH - 1) * srcW + (srcW - 1)) * 4,
    ];
    let bgR = 0, bgG = 0, bgB = 0;
    let whiteCorners = 0;
    for (const o of corners) {
      const r = u8Rgba[o] / 255;
      const g = u8Rgba[o + 1] / 255;
      const b = u8Rgba[o + 2] / 255;
      bgR += r; bgG += g; bgB += b;
      if (0.299 * r + 0.587 * g + 0.114 * b > 0.90) whiteCorners++;
    }
    bgR /= 4; bgG /= 4; bgB /= 4;
    const keyWhiteBg = !hasTransparency && whiteCorners >= 3;

    // Fit aspect-preserving inside (targetSize - 8) so a crisp 4px H10 border always surrounds it
    const inner = targetSize - 8;
    const scale = Math.min(inner / srcW, inner / srcH);
    const dstW = Math.max(2, Math.round(srcW * scale));
    const dstH = Math.max(2, Math.round(srcH * scale));
    const offX = Math.floor((targetSize - dstW) / 2);
    const offY = Math.floor((targetSize - dstH) / 2);

    // Bilinear box/point sample into targetSize x targetSize
    for (let dy = 0; dy < dstH; dy++) {
      const sy = ((dy + 0.5) / dstH) * srcH - 0.5;
      const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(sy)));
      const y1 = Math.min(srcH - 1, y0 + 1);
      const wy = Math.max(0, Math.min(1, sy - y0));

      for (let dx = 0; dx < dstW; dx++) {
        const sx = ((dx + 0.5) / dstW) * srcW - 0.5;
        const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(sx)));
        const x1 = Math.min(srcW - 1, x0 + 1);
        const wx = Math.max(0, Math.min(1, sx - x0));

        const i00 = (y0 * srcW + x0) * 4;
        const i01 = (y0 * srcW + x1) * 4;
        const i10 = (y1 * srcW + x0) * 4;
        const i11 = (y1 * srcW + x1) * 4;

        const w00 = (1 - wx) * (1 - wy);
        const w01 = wx * (1 - wy);
        const w10 = (1 - wx) * wy;
        const w11 = wx * wy;

        const r = (w00 * u8Rgba[i00] + w01 * u8Rgba[i01] + w10 * u8Rgba[i10] + w11 * u8Rgba[i11]) / 255;
        const g = (w00 * u8Rgba[i00 + 1] + w01 * u8Rgba[i01 + 1] + w10 * u8Rgba[i10 + 1] + w11 * u8Rgba[i11 + 1]) / 255;
        const b = (w00 * u8Rgba[i00 + 2] + w01 * u8Rgba[i01 + 2] + w10 * u8Rgba[i10 + 2] + w11 * u8Rgba[i11 + 2]) / 255;
        let a = (w00 * u8Rgba[i00 + 3] + w01 * u8Rgba[i01 + 3] + w10 * u8Rgba[i10 + 3] + w11 * u8Rgba[i11 + 3]) / 255;

        if (keyWhiteBg) {
          const dist = Math.hypot(r - bgR, g - bgG, b - bgB);
          if (dist < 0.10) a = 0.0;
          else if (dist < 0.22) a = (dist - 0.10) / 0.12;
        }

        const dstIdx = ((offY + dy) * targetSize + (offX + dx)) * 4;
        out[dstIdx + 0] = r;
        out[dstIdx + 1] = g;
        out[dstIdx + 2] = b;
        out[dstIdx + 3] = a;
      }
    }
    return out;
  }

  /**
   * Compile any custom Float32 RGBA field (H * W * 4 straight RGBA in [0, 1]) into MorphogenesisDNA
   * with automatic invisible scaffold bridges and guaranteed center anchor.
   */
  function compileCustomRGBAToDNA(rgba, H, W, DNAEngine, options = {}) {
    let visibleCount = 0;
    const threshold = options.alphaThreshold ?? 0.08;
    for (let i = 0; i < H * W; i++) {
      if (rgba[i * 4 + 3] > threshold) visibleCount++;
    }
    if (visibleCount === 0) {
      throw new Error("Draw a shape or drop an image first.");
    }

    return DNAEngine.compileRGBAFieldToDNA(rgba, H, W, {
      name: options.name || "vita_custom_dna",
      alphaThreshold: threshold,
      supportMask: options.supportMask,
      connectIslands: true,
      anchorCenter: true,
      seedY: options.seedY ?? Math.floor(H / 2),
      seedX: options.seedX ?? Math.floor(W / 2),
      coordScale: options.coordScale ?? Math.max(H, W) / 2.0,
    });
  }

  // ---------------------------------------------------------------------------
  // True Multi-Species Local 3x3 Sobel Cellular Engine (Living Chimeras!)
  // ---------------------------------------------------------------------------
  /**
   * Tracks `species[idx]` per cell (-1 = empty, 0 = Species A, 1 = Species B).
   * Every cell consults ONLY its 3x3 neighbors and its own species' MorphogenesisDNA!
   * Supports:
   *   - Single-cell morphogenesis (Species A or B)
   *   - Ectopic twin/duplicate seeding
   *   - Multi-species Chimera grafting & self-healing chimeric regeneration
   *   - Rotated Sobel perception (theta) & continuous morphogenesis scaling
   *   - H10 boundary brake knockout & S1/S2 wound-triggered sparsity
   */
  class MultiSpeciesDNAEngine {
    constructor(dnaA, dnaB = null, options = {}) {
      this.dnaList = [dnaA, dnaB || dnaA];
      this.colorDamping = options.colorDamping ?? 0.52;
      this.margin = options.margin ?? DEFAULT_MARGIN;
      this.gridH = dnaA.height + 2 * this.margin;
      this.gridW = dnaA.width + 2 * this.margin;
      this.nCells = this.gridH * this.gridW;

      // 8-channel double-buffered state + per-cell speciesId (-1 empty, 0 = A, 1 = B)
      this.r = new Float32Array(this.nCells);
      this.g = new Float32Array(this.nCells);
      this.b = new Float32Array(this.nCells);
      this.a = new Float32Array(this.nCells);
      this.m = new Float32Array(this.nCells);
      this.u = new Float64Array(this.nCells);
      this.v = new Float64Array(this.nCells);
      this.w = new Float32Array(this.nCells); // ch 7 wound sensor
      this.species = new Int8Array(this.nCells);
      this.species.fill(-1);

      this._r = new Float32Array(this.nCells);
      this._g = new Float32Array(this.nCells);
      this._b = new Float32Array(this.nCells);
      this._a = new Float32Array(this.nCells);
      this._m = new Float32Array(this.nCells);
      this._u = new Float64Array(this.nCells);
      this._v = new Float64Array(this.nCells);
      this._w = new Float32Array(this.nCells);
      this._species = new Int8Array(this.nCells);
      this._species.fill(-1);

      this.activeMask = new Uint8Array(this.nCells);
      this._nextActiveMask = new Uint8Array(this.nCells);

      this.stepCount = 0;
      this.lastEvaluatedCells = 0;
      this.lastAliveCells = 0;
      this.lastSpecies0Alive = 0;
      this.lastSpecies1Alive = 0;
      this.lastTotalWound = 0;
      this.expectedAliveCells = this._estimateExpectedAlive(dnaA);

      this._tmp5 = new Float32Array(5);
      this.lazarusMarker = null; // { y, x, ttl }
    }

    get dna() {
      return this.dnaList[0];
    }

    _estimateExpectedAlive(dna) {
      if (dna && dna.meta && dna.meta.aliveCount) return dna.meta.aliveCount;
      if (dna && dna.meta && dna.meta.bodyPx) return dna.meta.bodyPx * dna.meta.bodyPx;
      return dna ? dna.height * dna.width : 1;
    }

    setSpeciesB(dnaB) {
      this.dnaList[1] = dnaB;
      // Wake any existing Species B cells so they immediately express the new Species B genome
      for (let i = 0; i < this.nCells; i++) {
        if (this.species[i] === 1) {
          this.activeMask[i] = 1;
        }
      }
    }

    /**
     * Hot-swap DNA in-place (zero-forgetting metamorphosis!).
     * If `unifyToSpecies0` is true, existing Species B cells convert to Species A as well.
     */
    hotSwapDNA(newDna, speciesIndex = 0, unifyToSpecies0 = false) {
      this.dnaList[speciesIndex] = newDna;
      if (speciesIndex === 0) {
        this.expectedAliveCells = this._estimateExpectedAlive(newDna);
      }
      if (unifyToSpecies0) {
        for (let i = 0; i < this.nCells; i++) {
          if (this.m[i] > 0.5) this.species[i] = 0;
        }
      }
      this.activeMask.fill(1);
    }

    clearGrid() {
      this.r.fill(0); this.g.fill(0); this.b.fill(0); this.a.fill(0);
      this.m.fill(0); this.u.fill(0); this.v.fill(0); this.w.fill(0);
      this.species.fill(-1);
      this.activeMask.fill(0);
      this.stepCount = 0;
      this.lazarusMarker = null;
      this._recountAlive();
    }

    seedSingleCell(cy = null, cx = null, seedU = 0.0, seedV = 0.0, speciesId = 0) {
      this.clearGrid();
      const dna = this.dnaList[speciesId];
      const y = cy !== null ? cy : this.margin + dna.seedY;
      const x = cx !== null ? cx : this.margin + dna.seedX;
      if (y < 0 || y >= this.gridH || x < 0 || x >= this.gridW) return;
      const idx = y * this.gridW + x;
      dna.decodeAt(seedU, seedV, this._tmp5);
      this.r[idx] = this._tmp5[0];
      this.g[idx] = this._tmp5[1];
      this.b[idx] = this._tmp5[2];
      this.a[idx] = this._tmp5[3];
      this.m[idx] = 1.0;
      this.u[idx] = seedU;
      this.v[idx] = seedV;
      this.w[idx] = 1.6;
      this.species[idx] = speciesId;
      this._wakeNeighborhood(y, x, 2);
      this.lazarusMarker = { y, x, ttl: 80 };
      this._recountAlive();
    }

    initializeHealthy(speciesId = 0) {
      this.clearGrid();
      const dna = this.dnaList[speciesId];
      const H = dna.height;
      const W = dna.width;
      for (let dy = 0; dy < H; dy++) {
        const v = (dy - dna.seedY) / dna.coordScale;
        const gy = this.margin + dy;
        if (gy < 0 || gy >= this.gridH) continue;
        for (let dx = 0; dx < W; dx++) {
          const u = (dx - dna.seedX) / dna.coordScale;
          const gx = this.margin + dx;
          if (gx < 0 || gx >= this.gridW) continue;
          dna.decodeAt(u, v, this._tmp5);
          if (this._tmp5[4] > 0.5) {
            const idx = gy * this.gridW + gx;
            this.r[idx] = this._tmp5[0];
            this.g[idx] = this._tmp5[1];
            this.b[idx] = this._tmp5[2];
            this.a[idx] = this._tmp5[3];
            this.m[idx] = 1.0;
            this.u[idx] = u;
            this.v[idx] = v;
            this.w[idx] = 0.0;
            this.species[idx] = speciesId;
          }
        }
      }
      this.activeMask.fill(0);
      this.lastEvaluatedCells = 0;
      this.lastTotalWound = 0;
      this._recountAlive();
    }

    _recountAlive() {
      let alive = 0;
      let s0 = 0;
      let s1 = 0;
      for (let i = 0; i < this.nCells; i++) {
        if (this.m[i] > 0.5) {
          alive++;
          if (this.species[i] === 1) s1++;
          else s0++;
        }
      }
      this.lastAliveCells = alive;
      this.lastSpecies0Alive = s0;
      this.lastSpecies1Alive = s1;
    }

    _wakeNeighborhood(cy, cx, radius = 2) {
      const H = this.gridH;
      const W = this.gridW;
      for (let dy = -radius; dy <= radius; dy++) {
        const y = cy + dy;
        if (y < 0 || y >= H) continue;
        for (let dx = -radius; dx <= radius; dx++) {
          const x = cx + dx;
          if (x < 0 || x >= W) continue;
          this.activeMask[y * W + x] = 1;
        }
      }
    }

    wakeAll() {
      this.activeMask.fill(1);
    }

    // -------------------------------------------------------------------------
    // Surgical Tools: Scalpel, Ectopic Seed, Chimera Graft, Catastrophic Wipe
    // -------------------------------------------------------------------------
    eraseCircle(cy, cx, radius) {
      const H = this.gridH;
      const W = this.gridW;
      const r2 = radius * radius;
      const halo2 = (radius + 2.2) * (radius + 2.2);
      const rInt = Math.ceil(radius) + 2;
      for (let dy = -rInt; dy <= rInt; dy++) {
        const y = Math.round(cy + dy);
        if (y < 0 || y >= H) continue;
        for (let dx = -rInt; dx <= rInt; dx++) {
          const x = Math.round(cx + dx);
          if (x < 0 || x >= W) continue;
          const d2 = dy * dy + dx * dx;
          const idx = y * W + x;
          if (d2 <= r2) {
            this.r[idx] = 0; this.g[idx] = 0; this.b[idx] = 0; this.a[idx] = 0;
            this.m[idx] = 0; this.u[idx] = 0; this.v[idx] = 0; this.w[idx] = 0.9;
            this.species[idx] = -1;
            this.activeMask[idx] = 1;
          } else if (d2 <= halo2) {
            this.activeMask[idx] = 1;
            if (this.m[idx] > 0.5) this.w[idx] = Math.max(this.w[idx], 1.25);
          }
        }
      }
      this._recountAlive();
    }

    eraseLine(y0, x0, y1, x1, radius) {
      const dist = Math.hypot(y1 - y0, x1 - x0);
      const steps = Math.max(1, Math.ceil(dist / Math.max(1, radius * 0.45)));
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        this.eraseCircle(y0 + (y1 - y0) * t, x0 + (x1 - x0) * t, radius);
      }
    }

    /**
     * Plant a 1-pixel ectopic seed carrying (u=0, v=0) anywhere on the plate!
     * - In empty space: grows a full duplicate organism from 1 single pixel.
     * - Inside existing tissue: clears a tiny micro-pocket around the click and plants
     *   a 1-pixel organizer seed so it can bud into a twin / conjoined structure.
     */
    plantEctopicSeed(cy, cx, speciesId = 0, carvePocketRadius = 3.5) {
      const y = Math.round(cy);
      const x = Math.round(cx);
      if (y < 1 || y >= this.gridH - 1 || x < 1 || x >= this.gridW - 1) return;

      const centerIdx = y * this.gridW + x;
      const clickedOnLiving = this.m[centerIdx] > 0.5;
      if (clickedOnLiving && carvePocketRadius > 0) {
        this.eraseCircle(y, x, carvePocketRadius);
      }

      const dna = this.dnaList[speciesId];
      dna.decodeAt(0.0, 0.0, this._tmp5);
      this.r[centerIdx] = this._tmp5[0];
      this.g[centerIdx] = this._tmp5[1];
      this.b[centerIdx] = this._tmp5[2];
      this.a[centerIdx] = this._tmp5[3];
      this.m[centerIdx] = 1.0;
      this.u[centerIdx] = 0.0;
      this.v[centerIdx] = 0.0;
      this.w[centerIdx] = 1.8;
      this.species[centerIdx] = speciesId;
      this._wakeNeighborhood(y, x, Math.ceil(carvePocketRadius) + 2);
      this.lazarusMarker = { y, x, ttl: 65 };
      this._recountAlive();
    }

    /**
     * Check whether a brush circle at (cy, cx) overlaps canonical Species B tissue.
     * Used so brushing over the host organism creates a body-aligned Chimera, while
     * clicking far in empty void anchors a fresh local Species B colony at the cursor!
     */
    hasSpeciesBOverlap(cy, cx, radius) {
      const dnaB = this.dnaList[1];
      const rInt = Math.ceil(radius);
      const r2 = radius * radius;
      for (let dy = -rInt; dy <= rInt; dy++) {
        const y = Math.round(cy + dy);
        if (y < 0 || y >= this.gridH) continue;
        const v = (y - this.margin - dnaB.seedY) / dnaB.coordScale;
        for (let dx = -rInt; dx <= rInt; dx++) {
          if (dx * dx + dy * dy > r2) continue;
          const x = Math.round(cx + dx);
          if (x < 0 || x >= this.gridW) continue;
          const u = (x - this.margin - dnaB.seedX) / dnaB.coordScale;
          dnaB.decodeAt(u, v, this._tmp5);
          if (this._tmp5[4] > 0.5) return true;
        }
      }
      return false;
    }

    /**
     * Brush/transplant living Species B cells directly into the Petri dish!
     * - `anchorYX` = null -> canonical dish body-frame alignment (perfect half-and-half chimeras!)
     * - `anchorYX` = { y, x } -> ectopic graft centered at `anchorYX`
     */
    graftSpeciesCircle(cy, cx, radius, speciesId = 1, anchorYX = null) {
      const H = this.gridH;
      const W = this.gridW;
      const dna = this.dnaList[speciesId];
      const r2 = radius * radius;
      const halo2 = (radius + 2.0) * (radius + 2.0);
      const rInt = Math.ceil(radius) + 2;

      const refY = anchorYX ? anchorYX.y : (this.margin + dna.seedY);
      const refX = anchorYX ? anchorYX.x : (this.margin + dna.seedX);
      let grafted = 0;

      for (let dy = -rInt; dy <= rInt; dy++) {
        const y = Math.round(cy + dy);
        if (y < 0 || y >= H) continue;
        for (let dx = -rInt; dx <= rInt; dx++) {
          const x = Math.round(cx + dx);
          if (x < 0 || x >= W) continue;
          const d2 = dy * dy + dx * dx;
          const idx = y * W + x;
          if (d2 <= r2) {
            // Inherit host coordinate frame if body-aligned on living Species A, else canonical
            let u, v;
            if (!anchorYX && this.m[idx] > 0.5 && this.species[idx] === 0) {
              u = this.u[idx];
              v = this.v[idx];
            } else {
              u = (x - refX) / dna.coordScale;
              v = (y - refY) / dna.coordScale;
            }
            dna.decodeAt(u, v, this._tmp5);
            if (this._tmp5[4] > 0.5) {
              this.r[idx] = this._tmp5[0];
              this.g[idx] = this._tmp5[1];
              this.b[idx] = this._tmp5[2];
              this.a[idx] = this._tmp5[3];
              this.m[idx] = 1.0;
              this.u[idx] = u;
              this.v[idx] = v;
              this.w[idx] = 1.25;
              this.species[idx] = speciesId;
              this.activeMask[idx] = 1;
              grafted++;
            }
          } else if (d2 <= halo2) {
            this.activeMask[idx] = 1;
          }
        }
      }

      // If anchorYX was specified (void click) and brush was tiny, ensure center seed lives
      if (grafted === 0 && anchorYX) {
        const ay = Math.round(cy);
        const ax = Math.round(cx);
        if (ay >= 0 && ay < H && ax >= 0 && ax < W) {
          const idx = ay * W + ax;
          dna.decodeAt(0, 0, this._tmp5);
          this.r[idx] = this._tmp5[0];
          this.g[idx] = this._tmp5[1];
          this.b[idx] = this._tmp5[2];
          this.a[idx] = this._tmp5[3];
          this.m[idx] = 1.0;
          this.u[idx] = 0;
          this.v[idx] = 0;
          this.w[idx] = 1.5;
          this.species[idx] = speciesId;
          this._wakeNeighborhood(ay, ax, 2);
          grafted = 1;
        }
      }

      this._recountAlive();
      return grafted;
    }

    graftSpeciesLine(y0, x0, y1, x1, radius, speciesId = 1, anchorYX = null) {
      const dist = Math.hypot(y1 - y0, x1 - x0);
      const steps = Math.max(1, Math.ceil(dist / Math.max(1, radius * 0.45)));
      let total = 0;
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        total += this.graftSpeciesCircle(
          y0 + (y1 - y0) * t,
          x0 + (x1 - x0) * t,
          radius,
          speciesId,
          anchorYX
        );
      }
      return total;
    }

    slashCut(vertical = false) {
      const H = this.gridH;
      const W = this.gridW;
      const halfThick = Math.max(3, Math.floor(Math.min(H, W) * 0.06));
      const midY = Math.floor(H / 2);
      const midX = Math.floor(W / 2);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const hit = vertical
            ? Math.abs(x - midX) <= halfThick
            : Math.abs(y - midY - Math.round((x - midX) * 0.35)) <= halfThick;
          if (hit) {
            const idx = y * W + x;
            this.r[idx] = 0; this.g[idx] = 0; this.b[idx] = 0; this.a[idx] = 0;
            this.m[idx] = 0; this.u[idx] = 0; this.v[idx] = 0; this.w[idx] = 0.85;
            this.species[idx] = -1;
          }
        }
      }
      this.activeMask.fill(1);
      this._recountAlive();
    }

    /**
     * Wipe 99.9%+ leaving 1 single surviving living cell (preserving its speciesId & local (u,v)!).
     */
    catastrophicWipe(wipeFraction = 0.999, singleCell = true) {
      const aliveIdx = [];
      const H = this.gridH;
      const W = this.gridW;
      for (let y = 1; y < H - 1; y++) {
        for (let x = 1; x < W - 1; x++) {
          const idx = y * W + x;
          if (this.m[idx] > 0.5) aliveIdx.push(idx);
        }
      }
      if (aliveIdx.length === 0) {
        this.seedSingleCell();
        return { survived: 1, wipedPct: 99.99 };
      }

      const chosen = aliveIdx[Math.floor(Math.random() * aliveIdx.length)];
      const keepY = Math.floor(chosen / W);
      const keepX = chosen % W;

      let keepRadius = 0;
      if (!singleCell) {
        const targetAlive = Math.max(4, Math.round(aliveIdx.length * (1 - wipeFraction)));
        keepRadius = Math.sqrt(targetAlive / Math.PI);
      }

      const r2 = keepRadius * keepRadius;
      let survived = 0;

      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          const dy = y - keepY;
          const dx = x - keepX;
          const keep = singleCell
            ? y === keepY && x === keepX
            : this.m[idx] > 0.5 && dy * dy + dx * dx <= r2;

          if (keep) {
            survived++;
            this.w[idx] = 2.0;
          } else {
            this.r[idx] = 0; this.g[idx] = 0; this.b[idx] = 0; this.a[idx] = 0;
            this.m[idx] = 0; this.u[idx] = 0; this.v[idx] = 0; this.w[idx] = 0;
            this.species[idx] = -1;
          }
        }
      }

      this.activeMask.fill(0);
      this._wakeNeighborhood(keepY, keepX, Math.ceil(keepRadius) + 3);
      this.lazarusMarker = { y: keepY, x: keepX, ttl: 110 };
      this._recountAlive();
      const wipedPct = 100 * (1 - survived / Math.max(1, aliveIdx.length));
      return { survived, wipedPct, keepY, keepX };
    }

    // -------------------------------------------------------------------------
    // Core Strictly-Local Asynchronous Multi-Species 3x3 Sobel Step
    // -------------------------------------------------------------------------
    step(options = {}) {
      const fireRate = options.fireRate ?? 0.5;
      const angleDeg = options.angleDeg ?? 0.0;
      const scale = options.scale ?? 1.0;
      const h10BrakeEnabled = options.h10BrakeEnabled ?? true;
      const sparseMode = options.sparseMode ?? true;

      const H = this.gridH;
      const W = this.gridW;
      const mArr = this.m;
      const uArr = this.u;
      const vArr = this.v;
      const rArr = this.r;
      const gArr = this.g;
      const bArr = this.b;
      const aArr = this.a;
      const wArr = this.w;
      const spArr = this.species;

      this._r.set(rArr);
      this._g.set(gArr);
      this._b.set(bArr);
      this._a.set(aArr);
      this._m.set(mArr);
      this._u.set(uArr);
      this._v.set(vArr);
      this._w.set(wArr);
      this._species.set(spArr);
      this._nextActiveMask.fill(0);

      const angleRad = (angleDeg * Math.PI) / 180.0;
      const hasRot = Math.abs(angleRad) > 1e-5;
      const cosA = hasRot ? Math.cos(angleRad) : 1.0;
      const sinA = hasRot ? Math.sin(angleRad) : 0.0;

      const dna0 = this.dnaList[0];
      const dna1 = this.dnaList[1];
      const coordStep0 = 1.0 / (dna0.coordScale * scale);
      const coordStep1 = 1.0 / (dna1.coordScale * scale);
      const damp = this.colorDamping;
      const tmp5 = this._tmp5;

      if (!sparseMode || !h10BrakeEnabled) {
        this.activeMask.fill(1);
      }

      let evaluated = 0;
      let aliveCount = 0;
      let sp0Count = 0;
      let sp1Count = 0;
      let totalWound = 0;

      for (let y = 0; y < H; y++) {
        const yOff = y * W;
        for (let x = 0; x < W; x++) {
          const idx = yOff + x;

          // S1/S2 Wound-triggered sparsity gate: skip completely quiescent cells!
          if (sparseMode && this.activeMask[idx] === 0) {
            if (mArr[idx] > 0.5) {
              aliveCount++;
              if (spArr[idx] === 1) sp1Count++;
              else sp0Count++;
            }
            if (wArr[idx] > 0.002) {
              this._w[idx] = wArr[idx] * 0.72;
              totalWound += this._w[idx];
            } else {
              this._w[idx] = 0;
            }
            continue;
          }

          // --- 1. Strictly Local 3x3 Per-Species Sobel Perception ---
          let d0 = 0.0, su0 = 0.0, sv0 = 0.0, gx0 = 0.0, gy0 = 0.0;
          let d1 = 0.0, su1 = 0.0, sv1 = 0.0, gx1 = 0.0, gy1 = 0.0;

          for (let k = 0; k < 8; k++) {
            const ox = NBR_OFFSETS[k][0];
            const oy = NBR_OFFSETS[k][1];
            const nw = NBR_OFFSETS[k][2];
            const ny = y + oy;
            const nx = x + ox;
            if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
            const nIdx = ny * W + nx;
            if (mArr[nIdx] > 0.5) {
              if (spArr[nIdx] === 1) {
                d1 += nw;
                su1 += nw * uArr[nIdx];
                sv1 += nw * vArr[nIdx];
                gx1 += nw * ox;
                gy1 += nw * oy;
              } else {
                d0 += nw;
                su0 += nw * uArr[nIdx];
                sv0 += nw * vArr[nIdx];
                gx0 += nw * ox;
                gy0 += nw * oy;
              }
            }
          }

          const isAlive = mArr[idx] > 0.5;
          const hasNbr0 = d0 > 0.5;
          const hasNbr1 = d1 > 0.5;
          const hasAnyNbr = hasNbr0 || hasNbr1;

          if (!isAlive && !hasAnyNbr) {
            this._w[idx] = 0;
            continue;
          }

          evaluated++;

          // Asynchronous stochastic firing mask (no global clock!)
          if (fireRate < 1.0 && Math.random() > fireRate) {
            if (wArr[idx] > 0.015 || !isAlive || !h10BrakeEnabled) {
              this._nextActiveMask[idx] = 1;
            }
            if (isAlive) {
              aliveCount++;
              if (spArr[idx] === 1) sp1Count++;
              else sp0Count++;
            }
            totalWound += wArr[idx];
            continue;
          }

          // --- 2. Species Selection & Exact Local Coordinate Consensus ---
          let chosenSp = isAlive ? (spArr[idx] === 1 ? 1 : 0) : -1;
          let uHat = uArr[idx];
          let vHat = vArr[idx];
          let shouldLive = false;

          if (isAlive) {
            // Living cells keep their own genetic species identity and consult same-species neighbors
            const dSame = chosenSp === 1 ? d1 : d0;
            if (dSame > 0.5) {
              let gx = chosenSp === 1 ? gx1 : gx0;
              let gy = chosenSp === 1 ? gy1 : gy0;
              if (hasRot) {
                const gxR = gx * cosA - gy * sinA;
                const gyR = gx * sinA + gy * cosA;
                gx = gxR;
                gy = gyR;
              }
              const cs = chosenSp === 1 ? coordStep1 : coordStep0;
              const su = chosenSp === 1 ? su1 : su0;
              const sv = chosenSp === 1 ? sv1 : sv0;
              uHat = (su - cs * gx) / dSame;
              vHat = (sv - cs * gy) / dSame;
            }
            const dna = chosenSp === 1 ? dna1 : dna0;
            dna.decodeAt(uHat, vHat, tmp5);
            shouldLive = h10BrakeEnabled ? (tmp5[4] > 0.5) : true;
          } else {
            // Empty void cell: dominant neighbor species attempts colonization;
            // if outside dominant species' boundary, secondary neighbor species may colonize!
            const primarySp = d0 > d1 ? 0 : (d1 > d0 ? 1 : (Math.random() < 0.5 ? 0 : 1));
            const secondarySp = 1 - primarySp;

            for (let attempt = 0; attempt < 2; attempt++) {
              const cand = attempt === 0 ? primarySp : secondarySp;
              const dC = cand === 1 ? d1 : d0;
              if (dC <= 0.5) continue;

              let gx = cand === 1 ? gx1 : gx0;
              let gy = cand === 1 ? gy1 : gy0;
              if (hasRot) {
                const gxR = gx * cosA - gy * sinA;
                const gyR = gx * sinA + gy * cosA;
                gx = gxR;
                gy = gyR;
              }
              const cs = cand === 1 ? coordStep1 : coordStep0;
              const su = cand === 1 ? su1 : su0;
              const sv = cand === 1 ? sv1 : sv0;
              const uCand = (su - cs * gx) / dC;
              const vCand = (sv - cs * gy) / dC;

              const dna = cand === 1 ? dna1 : dna0;
              dna.decodeAt(uCand, vCand, tmp5);
              const liveCand = h10BrakeEnabled ? (tmp5[4] > 0.5) : true;
              if (liveCand) {
                chosenSp = cand;
                uHat = uCand;
                vHat = vCand;
                shouldLive = true;
                break;
              }
            }
          }

          // H10 Boundary Brake Knockout visual tissue (distinct tint per species!)
          if (!h10BrakeEnabled && shouldLive && tmp5[4] <= 0.5) {
            const ripple = 0.5 + 0.5 * Math.sin(uHat * 14.0 + vHat * 14.0);
            if (chosenSp === 1) {
              tmp5[0] = 0.14;
              tmp5[1] = 0.52 + 0.24 * ripple;
              tmp5[2] = 0.62;
              tmp5[3] = 1.0;
            } else {
              tmp5[0] = 0.84;
              tmp5[1] = 0.19 + 0.24 * ripple;
              tmp5[2] = 0.52;
              tmp5[3] = 1.0;
            }
          }

          // --- 3. Damped Homeostatic Update (contractive negative-diagonal law) ---
          let nr = 0, ng = 0, nb = 0, na = 0, nm = 0, nu = 0, nv = 0;
          let nSp = -1;
          let wound = 0;

          if (shouldLive) {
            nr = rArr[idx] + damp * (tmp5[0] - rArr[idx]);
            ng = gArr[idx] + damp * (tmp5[1] - gArr[idx]);
            nb = bArr[idx] + damp * (tmp5[2] - bArr[idx]);
            na = aArr[idx] + damp * (tmp5[3] - aArr[idx]);
            nm = 1.0;
            nu = uHat;
            nv = vHat;
            nSp = chosenSp;

            const dr = tmp5[0] - rArr[idx];
            const dg = tmp5[1] - gArr[idx];
            const db = tmp5[2] - bArr[idx];
            const da = tmp5[3] - aArr[idx];
            const colorErr = Math.sqrt(dr * dr + dg * dg + db * db + da * da);
            const coordErr = Math.abs(nu - uArr[idx]) + Math.abs(nv - vArr[idx]);
            wound = (isAlive ? 0 : 1.0) + colorErr + Math.min(1.0, coordErr * 8.0);
            if (!h10BrakeEnabled && tmp5[4] <= 0.5) wound = Math.max(wound, 0.9);

            aliveCount++;
            if (nSp === 1) sp1Count++;
            else sp0Count++;
          } else {
            wound = isAlive ? 1.0 : 0.0;
          }

          if (wound > 2.0) wound = 2.0;

          this._r[idx] = nr;
          this._g[idx] = ng;
          this._b[idx] = nb;
          this._a[idx] = na;
          this._m[idx] = nm;
          this._u[idx] = nu;
          this._v[idx] = nv;
          this._w[idx] = wound;
          this._species[idx] = nSp;
          totalWound += wound;

          // Propagate sparse wake-up strictly to the 3x3 neighborhood of active wounds!
          if (wound > 0.008 || (isAlive !== shouldLive)) {
            for (let oy = -1; oy <= 1; oy++) {
              const ny = y + oy;
              if (ny < 0 || ny >= H) continue;
              const nOff = ny * W;
              for (let ox = -1; ox <= 1; ox++) {
                const nx = x + ox;
                if (nx < 0 || nx >= W) continue;
                this._nextActiveMask[nOff + nx] = 1;
              }
            }
          }
        }
      }

      // Swap buffers
      let t;
      t = this.r; this.r = this._r; this._r = t;
      t = this.g; this.g = this._g; this._g = t;
      t = this.b; this.b = this._b; this._b = t;
      t = this.a; this.a = this._a; this._a = t;
      t = this.m; this.m = this._m; this._m = t;
      t = this.u; this.u = this._u; this._u = t;
      t = this.v; this.v = this._v; this._v = t;
      t = this.w; this.w = this._w; this._w = t;
      t = this.species; this.species = this._species; this._species = t;
      t = this.activeMask; this.activeMask = this._nextActiveMask; this._nextActiveMask = t;

      this.stepCount++;
      this.lastEvaluatedCells = evaluated;
      this.lastAliveCells = aliveCount;
      this.lastSpecies0Alive = sp0Count;
      this.lastSpecies1Alive = sp1Count;
      this.lastTotalWound = totalWound;
      if (this.lazarusMarker && this.lazarusMarker.ttl > 0) {
        this.lazarusMarker.ttl--;
      }
    }

    getTelemetry() {
      const alivePct = Math.min(100, (100 * this.lastAliveCells) / Math.max(1, this.expectedAliveCells));
      const sparseSavedPct = Math.max(0, 100 * (1 - this.lastEvaluatedCells / this.nCells));
      return {
        stepCount: this.stepCount,
        aliveCells: this.lastAliveCells,
        species0Alive: this.lastSpecies0Alive,
        species1Alive: this.lastSpecies1Alive,
        expectedAliveCells: this.expectedAliveCells,
        alivePct,
        evaluatedCells: this.lastEvaluatedCells,
        totalCells: this.nCells,
        sparseSavedPct,
        totalWound: this.lastTotalWound,
      };
    }
  }

  const LivingDNAStudioEngine = {
    FIELD_SIZE,
    DEFAULT_MARGIN,
    COLORS,
    PAINT_PALETTE,
    PRESET_DEFS,
    Surface,
    buildPresetField,
    buildPresetDNA,
    buildAllPresets,
    sampleArtworkField,
    prepareImageDataToField,
    compileCustomRGBAToDNA,
    MultiSpeciesDNAEngine,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = LivingDNAStudioEngine;
  } else {
    root.LivingDNAStudioEngine = LivingDNAStudioEngine;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
