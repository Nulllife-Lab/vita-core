/**
 * VITA Holographic QR Vault — Self-Contained ISO/IEC 18004 QR Encoder & Reed-Solomon Decoder
 *
 * Zero dependencies, GitHub-Pages & file:// ready.
 * Supports:
 *   - QR Versions 1..6 (21x21 to 41x41 modules)
 *   - UTF-8 Byte mode (up to 134 bytes at EC-L, 106 bytes at EC-M, 74 at EC-Q, 58 at EC-H)
 *   - All 8 ISO mask patterns with official 4-rule penalty scoring
 *   - Full GF(256) Berlekamp-Massey + Chien + Forney Reed-Solomon live pixel-buffer decoding!
 */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------------------
  // GF(256) Arithmetic (Primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 = 0x11D)
  // ---------------------------------------------------------------------------
  const GF_EXP = new Uint8Array(512);
  const GF_LOG = new Uint8Array(256);
  (function initGF() {
    let x = 1;
    for (let i = 0; i < 255; i++) {
      GF_EXP[i] = x;
      GF_LOG[x] = i;
      x <<= 1;
      if (x & 0x100) x ^= 0x11d;
    }
    for (let i = 255; i < 512; i++) {
      GF_EXP[i] = GF_EXP[i - 255];
    }
  })();

  function gfMul(a, b) {
    if (a === 0 || b === 0) return 0;
    return GF_EXP[GF_LOG[a] + GF_LOG[b]];
  }

  function gfDiv(a, b) {
    if (b === 0) throw new Error("GF(256) division by zero");
    if (a === 0) return 0;
    return GF_EXP[(GF_LOG[a] - GF_LOG[b] + 255) % 255];
  }

  function gfPow(base, exp) {
    if (exp === 0) return 1;
    if (base === 0) return 0;
    return GF_EXP[(GF_LOG[base] * exp) % 255];
  }

  function gfPolyMul(p, q) {
    const out = new Uint8Array(p.length + q.length - 1);
    for (let i = 0; i < p.length; i++) {
      if (p[i] === 0) continue;
      for (let j = 0; j < q.length; j++) {
        out[i + j] ^= gfMul(p[i], q[j]);
      }
    }
    return out;
  }

  function rsGeneratorPoly(ecLen) {
    let g = new Uint8Array([1]);
    for (let i = 0; i < ecLen; i++) {
      g = gfPolyMul(g, new Uint8Array([1, GF_EXP[i]]));
    }
    return g;
  }

  function rsEncodeBlock(data, ecLen) {
    const gen = rsGeneratorPoly(ecLen);
    const rem = new Uint8Array(ecLen);
    for (let i = 0; i < data.length; i++) {
      const factor = data[i] ^ rem[0];
      for (let j = 0; j < ecLen - 1; j++) {
        rem[j] = rem[j + 1] ^ gfMul(gen[j + 1], factor);
      }
      rem[ecLen - 1] = gfMul(gen[ecLen], factor);
    }
    return rem;
  }

  /**
   * Full GF(256) Reed-Solomon Decoder (Berlekamp-Massey + Chien + Forney, FCR = 0).
   * Returns { ok, correctedData, errorsCorrected, uncorrectable }.
   */
  function rsDecodeBlock(received, ecLen) {
    const n = received.length;
    const dataLen = n - ecLen;
    const cw = new Uint8Array(received);

    // 1. Compute syndromes S_i = R(alpha^i) for i = 0 .. ecLen - 1
    const syn = new Uint8Array(ecLen);
    let hasError = false;
    for (let i = 0; i < ecLen; i++) {
      let s = 0;
      const a = GF_EXP[i];
      for (let k = 0; k < n; k++) {
        s = gfMul(s, a) ^ cw[k];
      }
      syn[i] = s;
      if (s !== 0) hasError = true;
    }

    if (!hasError) {
      return { ok: true, data: cw.slice(0, dataLen), errorsCorrected: 0 };
    }

    // 2. Berlekamp-Massey algorithm to find error locator polynomial Lambda(x)
    // Lambda(x) = C[0] + C[1] x + ... + C[L] x^L, with C[0] = 1
    let C = new Uint8Array(ecLen + 1);
    let B = new Uint8Array(ecLen + 1);
    C[0] = 1;
    B[0] = 1;
    let L = 0;
    let m = 1;
    let b = 1;

    for (let step = 0; step < ecLen; step++) {
      let d = syn[step];
      for (let i = 1; i <= L; i++) {
        d ^= gfMul(C[i], syn[step - i]);
      }
      if (d === 0) {
        m++;
      } else {
        const T = C.slice();
        const coef = gfDiv(d, b);
        for (let i = 0; i + m <= ecLen; i++) {
          if (B[i] !== 0) {
            C[i + m] ^= gfMul(coef, B[i]);
          }
        }
        if (2 * L <= step) {
          L = step + 1 - L;
          B = T;
          b = d;
          m = 1;
        } else {
          m++;
        }
      }
    }

    if (L === 0 || L > Math.floor(ecLen / 2)) {
      return { ok: false, data: null, errorsCorrected: 0 };
    }

    // 3. Chien search: find powers p in [0, n-1] where Lambda(alpha^{-p}) == 0
    const errPowers = [];
    for (let p = 0; p < n; p++) {
      const xInv = GF_EXP[(255 - p) % 255];
      let val = 0;
      let xPow = 1;
      for (let i = 0; i <= L; i++) {
        val ^= gfMul(C[i], xPow);
        xPow = gfMul(xPow, xInv);
      }
      if (val === 0) {
        errPowers.push(p);
      }
    }

    if (errPowers.length !== L) {
      return { ok: false, data: null, errorsCorrected: 0 };
    }

    // 4. Error evaluator Omega(x) = S(x) * Lambda(x) mod x^ecLen
    const omega = new Uint8Array(ecLen);
    for (let i = 0; i < ecLen; i++) {
      let v = 0;
      for (let j = 0; j <= L && j <= i; j++) {
        v ^= gfMul(C[j], syn[i - j]);
      }
      omega[i] = v;
    }

    // Formal derivative Lambda'(x) in char 2: only odd powers survive
    // Lambda'(x) = C[1] + C[3] x^2 + C[5] x^4 + ...
    for (let idx = 0; idx < errPowers.length; idx++) {
      const p = errPowers[idx];
      const Xj = GF_EXP[p % 255];
      const XjInv = GF_EXP[(255 - p) % 255];

      // Evaluate Omega(Xj^{-1})
      let num = 0;
      let xp = 1;
      for (let i = 0; i < ecLen; i++) {
        num ^= gfMul(omega[i], xp);
        xp = gfMul(xp, XjInv);
      }

      // Evaluate Lambda'(Xj^{-1})
      let den = 0;
      const x2 = gfMul(XjInv, XjInv);
      let x2p = 1;
      for (let i = 1; i <= L; i += 2) {
        den ^= gfMul(C[i], x2p);
        x2p = gfMul(x2p, x2);
      }

      if (den === 0) {
        return { ok: false, data: null, errorsCorrected: 0 };
      }

      // For FCR = 0: e_j = X_j * Omega(X_j^-1) / Lambda'(X_j^-1)
      const mag = gfDiv(gfMul(Xj, num), den);
      const cwIdx = n - 1 - p;
      cw[cwIdx] ^= mag;
    }

    // 5. Final syndrome check to guarantee true codeword validity
    for (let i = 0; i < ecLen; i++) {
      let s = 0;
      const a = GF_EXP[i];
      for (let k = 0; k < n; k++) {
        s = gfMul(s, a) ^ cw[k];
      }
      if (s !== 0) {
        return { ok: false, data: null, errorsCorrected: 0 };
      }
    }

    return { ok: true, data: cw.slice(0, dataLen), errorsCorrected: L };
  }

  // ---------------------------------------------------------------------------
  // ISO/IEC 18004 Tables (Versions 1..6, EC Levels L / M / Q / H)
  // ---------------------------------------------------------------------------
  const EC_INDICATORS = { L: 0b01, M: 0b00, Q: 0b11, H: 0b10 };
  const EC_FROM_BITS = { 1: "L", 0: "M", 3: "Q", 2: "H" };

  const ALIGN_COORDS = {
    1: [],
    2: [6, 18],
    3: [6, 22],
    4: [6, 26],
    5: [6, 30],
    6: [6, 34],
  };

  // Each entry: { ecPerBlock, groups: [[numBlocks, dataCWPerBlock], ...] }
  const VERSION_SPECS = {
    1: {
      L: { ecPerBlock: 7, groups: [[1, 19]] },
      M: { ecPerBlock: 10, groups: [[1, 16]] },
      Q: { ecPerBlock: 13, groups: [[1, 13]] },
      H: { ecPerBlock: 17, groups: [[1, 9]] },
    },
    2: {
      L: { ecPerBlock: 10, groups: [[1, 34]] },
      M: { ecPerBlock: 16, groups: [[1, 28]] },
      Q: { ecPerBlock: 22, groups: [[1, 22]] },
      H: { ecPerBlock: 28, groups: [[1, 16]] },
    },
    3: {
      L: { ecPerBlock: 15, groups: [[1, 55]] },
      M: { ecPerBlock: 26, groups: [[1, 44]] },
      Q: { ecPerBlock: 18, groups: [[2, 17]] },
      H: { ecPerBlock: 22, groups: [[2, 13]] },
    },
    4: {
      L: { ecPerBlock: 20, groups: [[1, 80]] },
      M: { ecPerBlock: 18, groups: [[2, 32]] },
      Q: { ecPerBlock: 26, groups: [[2, 24]] },
      H: { ecPerBlock: 16, groups: [[4, 9]] },
    },
    5: {
      L: { ecPerBlock: 26, groups: [[1, 108]] },
      M: { ecPerBlock: 24, groups: [[2, 43]] },
      Q: { ecPerBlock: 18, groups: [[2, 15], [2, 16]] },
      H: { ecPerBlock: 22, groups: [[2, 11], [2, 12]] },
    },
    6: {
      L: { ecPerBlock: 18, groups: [[2, 68]] },
      M: { ecPerBlock: 16, groups: [[4, 27]] },
      Q: { ecPerBlock: 24, groups: [[4, 19]] },
      H: { ecPerBlock: 28, groups: [[4, 15]] },
    },
  };

  function totalDataCodewords(version, ecLevel) {
    const spec = VERSION_SPECS[version][ecLevel];
    let sum = 0;
    for (const [nb, dc] of spec.groups) sum += nb * dc;
    return sum;
  }

  function maxByteCapacity(version, ecLevel) {
    // Byte mode header is 4 (mode) + 8 (count) = 12 bits -> consumes 2 bytes ceiling overhead
    return totalDataCodewords(version, ecLevel) - 2;
  }

  function chooseVersion(byteLen, ecLevel) {
    for (let v = 1; v <= 6; v++) {
      if (byteLen <= maxByteCapacity(v, ecLevel)) return v;
    }
    return -1;
  }

  // Format info BCH(15, 5)
  function computeFormatBits(ecLevel, maskId) {
    const data5 = (EC_INDICATORS[ecLevel] << 3) | (maskId & 7);
    let rem = data5 << 10;
    const poly = 0x537;
    for (let bit = 14; bit >= 10; bit--) {
      if (rem & (1 << bit)) {
        rem ^= poly << (bit - 10);
      }
    }
    return ((data5 << 10) | rem) ^ 0x5412;
  }

  // Precompute all 32 valid format bitstrings for exact nearest-Hamming decode
  const ALL_FORMAT_ENTRIES = [];
  for (const ec of ["L", "M", "Q", "H"]) {
    for (let mask = 0; mask < 8; mask++) {
      ALL_FORMAT_ENTRIES.push({ ecLevel: ec, maskId: mask, bits: computeFormatBits(ec, mask) });
    }
  }

  function popcount15(x) {
    let c = 0;
    while (x) {
      x &= x - 1;
      c++;
    }
    return c;
  }

  function decodeFormatBits(raw15) {
    let best = null;
    let bestDist = 99;
    for (const entry of ALL_FORMAT_ENTRIES) {
      const d = popcount15(raw15 ^ entry.bits);
      if (d < bestDist) {
        bestDist = d;
        best = entry;
      }
    }
    return bestDist <= 3 ? { ...best, hammingDist: bestDist } : null;
  }

  function maskBit(maskId, r, c) {
    switch (maskId) {
      case 0: return ((r + c) & 1) === 0;
      case 1: return (r & 1) === 0;
      case 2: return c % 3 === 0;
      case 3: return (r + c) % 3 === 0;
      case 4: return ((Math.floor(r / 2) + Math.floor(c / 3)) & 1) === 0;
      case 5: return ((r * c) % 2) + ((r * c) % 3) === 0;
      case 6: return ((((r * c) % 2) + ((r * c) % 3)) & 1) === 0;
      case 7: return ((((r + c) % 2) + ((r * c) % 3)) & 1) === 0;
      default: return false;
    }
  }

  // Build function-module layout mask & static patterns (finders, timing, alignment, dark module)
  function buildFunctionLayout(version) {
    const size = 17 + 4 * version;
    const isFunc = new Uint8Array(size * size);
    const funcVal = new Uint8Array(size * size);

    function setFunc(r, c, v) {
      if (r < 0 || r >= size || c < 0 || c >= size) return;
      isFunc[r * size + c] = 1;
      funcVal[r * size + c] = v ? 1 : 0;
    }

    // 3 Finder patterns + 1-module white separator
    const finderOrigins = [
      [0, 0],
      [0, size - 7],
      [size - 7, 0],
    ];
    for (const [r0, c0] of finderOrigins) {
      for (let dr = -1; dr <= 7; dr++) {
        for (let dc = -1; dc <= 7; dc++) {
          const r = r0 + dr;
          const c = c0 + dc;
          if (r < 0 || r >= size || c < 0 || c >= size) continue;
          const inOuter = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
          const onBorder = dr === 0 || dr === 6 || dc === 0 || dc === 6;
          const inCore = dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4;
          setFunc(r, c, inOuter && (onBorder || inCore) ? 1 : 0);
        }
      }
    }

    // Timing patterns
    for (let i = 8; i < size - 8; i++) {
      const dark = (i & 1) === 0 ? 1 : 0;
      setFunc(6, i, dark);
      setFunc(i, 6, dark);
    }

    // Alignment patterns (Versions 2..6)
    const coords = ALIGN_COORDS[version];
    for (let i = 0; i < coords.length; i++) {
      for (let j = 0; j < coords.length; j++) {
        const cr = coords[i];
        const cc = coords[j];
        // Skip corners overlapping the 3 finder patterns
        if (
          (cr === 6 && cc === 6) ||
          (cr === 6 && cc === size - 7) ||
          (cr === size - 7 && cc === 6)
        ) {
          continue;
        }
        for (let dr = -2; dr <= 2; dr++) {
          for (let dc = -2; dc <= 2; dc++) {
            const dist = Math.max(Math.abs(dr), Math.abs(dc));
            setFunc(cr + dr, cc + dc, dist === 2 || dist === 0 ? 1 : 0);
          }
        }
      }
    }

    // Reserve format information areas (values written after mask choice)
    for (let i = 0; i <= 8; i++) {
      if (i !== 6) {
        setFunc(8, i, 0);
        setFunc(i, 8, 0);
      }
    }
    for (let i = size - 8; i < size; i++) {
      setFunc(8, i, 0);
      setFunc(i, 8, 0);
    }
    // Fixed dark module at (4*version + 9, 8) == (size - 8, 8)
    setFunc(size - 8, 8, 1);

    return { size, isFunc, funcVal };
  }

  function writeFormatModules(grid, size, fmtBits) {
    // Bit 14 = MSB, Bit 0 = LSB
    const bit = (i) => (fmtBits >> i) & 1;

    // Copy 1 (top-left)
    const c1 = [
      [8, 0], [8, 1], [8, 2], [8, 3], [8, 4], [8, 5], [8, 7], [8, 8],
      [7, 8], [5, 8], [4, 8], [3, 8], [2, 8], [1, 8], [0, 8],
    ];
    for (let k = 0; k < 15; k++) {
      const [r, c] = c1[k];
      grid[r * size + c] = bit(14 - k);
    }

    // Copy 2 (bottom-left col 8 & top-right row 8)
    for (let k = 0; k < 7; k++) {
      grid[(size - 1 - k) * size + 8] = bit(14 - k);
    }
    grid[(size - 8) * size + 8] = 1; // fixed dark module
    for (let k = 0; k < 8; k++) {
      grid[8 * size + (size - 8 + k)] = bit(7 - k);
    }
  }

  function readFormatCopies(grid, size) {
    const c1 = [
      [8, 0], [8, 1], [8, 2], [8, 3], [8, 4], [8, 5], [8, 7], [8, 8],
      [7, 8], [5, 8], [4, 8], [3, 8], [2, 8], [1, 8], [0, 8],
    ];
    let f1 = 0;
    for (let k = 0; k < 15; k++) {
      const [r, c] = c1[k];
      f1 = (f1 << 1) | (grid[r * size + c] ? 1 : 0);
    }
    let f2 = 0;
    for (let k = 0; k < 7; k++) {
      f2 = (f2 << 1) | (grid[(size - 1 - k) * size + 8] ? 1 : 0);
    }
    for (let k = 0; k < 8; k++) {
      f2 = (f2 << 1) | (grid[8 * size + (size - 8 + k)] ? 1 : 0);
    }
    return [f1, f2];
  }

  // Official ISO/IEC 18004 4-rule mask penalty evaluation
  function computePenalty(grid, size) {
    let penalty = 0;

    // Rule 1: 5+ same-color consecutive modules in row/col
    for (let r = 0; r < size; r++) {
      let runColor = grid[r * size];
      let runLen = 1;
      for (let c = 1; c < size; c++) {
        const v = grid[r * size + c];
        if (v === runColor) {
          runLen++;
        } else {
          if (runLen >= 5) penalty += 3 + (runLen - 5);
          runColor = v;
          runLen = 1;
        }
      }
      if (runLen >= 5) penalty += 3 + (runLen - 5);
    }
    for (let c = 0; c < size; c++) {
      let runColor = grid[c];
      let runLen = 1;
      for (let r = 1; r < size; r++) {
        const v = grid[r * size + c];
        if (v === runColor) {
          runLen++;
        } else {
          if (runLen >= 5) penalty += 3 + (runLen - 5);
          runColor = v;
          runLen = 1;
        }
      }
      if (runLen >= 5) penalty += 3 + (runLen - 5);
    }

    // Rule 2: 2x2 same-color blocks
    for (let r = 0; r < size - 1; r++) {
      for (let c = 0; c < size - 1; c++) {
        const v = grid[r * size + c];
        if (
          v === grid[r * size + c + 1] &&
          v === grid[(r + 1) * size + c] &&
          v === grid[(r + 1) * size + c + 1]
        ) {
          penalty += 3;
        }
      }
    }

    // Rule 3: Finder-like 1:1:3:1:1 patterns (10111010000 or 00001011101)
    const pA = [1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0];
    const pB = [0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1];
    for (let r = 0; r < size; r++) {
      for (let c = 0; c <= size - 11; c++) {
        let mA = true, mB = true;
        for (let k = 0; k < 11; k++) {
          const v = grid[r * size + c + k];
          if (v !== pA[k]) mA = false;
          if (v !== pB[k]) mB = false;
        }
        if (mA || mB) penalty += 40;
      }
    }
    for (let c = 0; c < size; c++) {
      for (let r = 0; r <= size - 11; r++) {
        let mA = true, mB = true;
        for (let k = 0; k < 11; k++) {
          const v = grid[(r + k) * size + c];
          if (v !== pA[k]) mA = false;
          if (v !== pB[k]) mB = false;
        }
        if (mA || mB) penalty += 40;
      }
    }

    // Rule 4: Dark/light ratio deviation from 50%
    let dark = 0;
    const total = size * size;
    for (let i = 0; i < total; i++) dark += grid[i];
    const pct = (dark * 100) / total;
    const k = Math.floor(Math.abs(pct - 50) / 5);
    penalty += k * 10;

    return penalty;
  }

  // ---------------------------------------------------------------------------
  // UTF-8 helpers (browser & Node compatible)
  // ---------------------------------------------------------------------------
  function utf8Encode(str) {
    if (typeof TextEncoder !== "undefined") {
      return new TextEncoder().encode(str);
    }
    const bytes = [];
    for (let i = 0; i < str.length; i++) {
      let cp = str.charCodeAt(i);
      if (cp < 0x80) bytes.push(cp);
      else if (cp < 0x800) bytes.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
      else bytes.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
    }
    return new Uint8Array(bytes);
  }

  function utf8Decode(bytes) {
    if (typeof TextDecoder !== "undefined") {
      return new TextDecoder("utf-8", { fatal: false }).decode(bytes);
    }
    let out = "";
    for (let i = 0; i < bytes.length; i++) out += String.fromCharCode(bytes[i]);
    return out;
  }

  // ---------------------------------------------------------------------------
  // Public QR Encoder
  // ---------------------------------------------------------------------------
  function encodeQR(text, ecLevel = "M") {
    const ec = ecLevel in EC_INDICATORS ? ecLevel : "M";
    const bytes = utf8Encode(text);
    const version = chooseVersion(bytes.length, ec);
    if (version < 0) {
      const cap = maxByteCapacity(6, ec);
      throw new Error(`Payload too long (${bytes.length} bytes > max ${cap} bytes for EC-${ec}).`);
    }

    const totalDataCW = totalDataCodewords(version, ec);
    const spec = VERSION_SPECS[version][ec];

    // Build bit stream: Byte Mode (0100) + 8-bit length + payload bytes + terminator + pad
    const bits = [];
    const pushBits = (val, nBits) => {
      for (let i = nBits - 1; i >= 0; i--) bits.push((val >> i) & 1);
    };
    pushBits(0b0100, 4);
    pushBits(bytes.length, 8);
    for (let i = 0; i < bytes.length; i++) pushBits(bytes[i], 8);

    const maxDataBits = totalDataCW * 8;
    const termBits = Math.min(4, maxDataBits - bits.length);
    for (let i = 0; i < termBits; i++) bits.push(0);
    while (bits.length % 8 !== 0) bits.push(0);

    const dataCW = new Uint8Array(totalDataCW);
    let byteIdx = 0;
    for (let i = 0; i < bits.length; i += 8) {
      let b = 0;
      for (let j = 0; j < 8; j++) b = (b << 1) | bits[i + j];
      dataCW[byteIdx++] = b;
    }
    const padBytes = [0xec, 0x11];
    let padI = 0;
    while (byteIdx < totalDataCW) {
      dataCW[byteIdx++] = padBytes[padI++ & 1];
    }

    // Split into RS blocks & compute EC codewords
    const blocks = [];
    let offset = 0;
    for (const [numBlocks, cwCount] of spec.groups) {
      for (let b = 0; b < numBlocks; b++) {
        const slice = dataCW.slice(offset, offset + cwCount);
        offset += cwCount;
        const ecCW = rsEncodeBlock(slice, spec.ecPerBlock);
        blocks.push({ data: slice, ec: ecCW });
      }
    }

    // Interleave data codewords, then EC codewords
    const maxDataLen = Math.max(...blocks.map((b) => b.data.length));
    const interleaved = [];
    for (let i = 0; i < maxDataLen; i++) {
      for (const blk of blocks) {
        if (i < blk.data.length) interleaved.push(blk.data[i]);
      }
    }
    for (let i = 0; i < spec.ecPerBlock; i++) {
      for (const blk of blocks) {
        interleaved.push(blk.ec[i]);
      }
    }

    // Convert interleaved codewords to flat bit array
    const streamBits = new Uint8Array(interleaved.length * 8 + 7);
    let sbIdx = 0;
    for (let i = 0; i < interleaved.length; i++) {
      const byte = interleaved[i];
      for (let b = 7; b >= 0; b--) {
        streamBits[sbIdx++] = (byte >> b) & 1;
      }
    }

    // Place into matrix and pick best mask 0..7
    const layout = buildFunctionLayout(version);
    const { size, isFunc, funcVal } = layout;

    const baseGrid = funcVal.slice();
    let bitPtr = 0;
    let upward = true;
    for (let rightCol = size - 1; rightCol >= 1; rightCol -= 2) {
      if (rightCol === 6) rightCol--; // skip vertical timing pattern
      for (let step = 0; step < size; step++) {
        const r = upward ? size - 1 - step : step;
        for (let dx = 0; dx < 2; dx++) {
          const c = rightCol - dx;
          const idx = r * size + c;
          if (!isFunc[idx]) {
            baseGrid[idx] = bitPtr < streamBits.length ? streamBits[bitPtr++] : 0;
          }
        }
      }
      upward = !upward;
    }

    let bestMask = 0;
    let bestPenalty = Infinity;
    let bestGrid = null;

    for (let maskId = 0; maskId < 8; maskId++) {
      const candidate = baseGrid.slice();
      for (let r = 0; r < size; r++) {
        for (let c = 0; c < size; c++) {
          const idx = r * size + c;
          if (!isFunc[idx] && maskBit(maskId, r, c)) {
            candidate[idx] ^= 1;
          }
        }
      }
      writeFormatModules(candidate, size, computeFormatBits(ec, maskId));
      const p = computePenalty(candidate, size);
      if (p < bestPenalty) {
        bestPenalty = p;
        bestMask = maskId;
        bestGrid = candidate;
      }
    }

    return {
      text,
      bytes,
      version,
      ecLevel: ec,
      maskId: bestMask,
      size,
      modules: bestGrid, // Uint8Array(size * size), 1 = dark, 0 = light
      totalCodewords: interleaved.length,
      dataCodewords: totalDataCW,
      ecCodewords: interleaved.length - totalDataCW,
      maxCorrectableBytes: blocks.length * Math.floor(spec.ecPerBlock / 2),
    };
  }

  // ---------------------------------------------------------------------------
  // Live Pixel-Buffer QR Decoder (NO PEEKING — reads raw 0/1 module matrix!)
  // ---------------------------------------------------------------------------
  function checkFinderScore(modules, size) {
    const origins = [
      [0, 0],
      [0, size - 7],
      [size - 7, 0],
    ];
    let match = 0;
    let total = 0;
    for (const [r0, c0] of origins) {
      for (let dr = 0; dr < 7; dr++) {
        for (let dc = 0; dc < 7; dc++) {
          const expected =
            dr === 0 || dr === 6 || dc === 0 || dc === 6 ||
            (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4)
              ? 1
              : 0;
          if ((modules[(r0 + dr) * size + (c0 + dc)] ? 1 : 0) === expected) match++;
          total++;
        }
      }
    }
    return match / total;
  }

  /**
   * Decode a raw (possibly damaged / regenerating!) binary QR module grid (size x size).
   * Runs genuine format BCH decoding, unmasking, de-interleaving, and GF(256) Reed-Solomon
   * error correction — ZERO peeking at original text.
   */
  function decodeQRMatrix(modules, size) {
    const version = (size - 17) / 4;
    if (!Number.isInteger(version) || version < 1 || version > 6) {
      return { ok: false, reason: "Invalid QR dimensions", finderScore: 0, errorsCorrected: 0 };
    }

    const finderScore = checkFinderScore(modules, size);
    // Require reasonable structural lock on the 3 finder targets before trusting decode
    if (finderScore < 0.72) {
      return {
        ok: false,
        reason: "Finder targets damaged",
        finderScore,
        errorsCorrected: 0,
      };
    }

    // Decode format info from both copies (pick lowest Hamming distance)
    const [f1, f2] = readFormatCopies(modules, size);
    const d1 = decodeFormatBits(f1);
    const d2 = decodeFormatBits(f2);
    let fmt = null;
    if (d1 && d2) {
      fmt = d1.hammingDist <= d2.hammingDist ? d1 : d2;
    } else {
      fmt = d1 || d2;
    }
    if (!fmt) {
      return {
        ok: false,
        reason: "Format BCH corrupted",
        finderScore,
        errorsCorrected: 0,
      };
    }

    const { ecLevel, maskId } = fmt;
    const spec = VERSION_SPECS[version][ecLevel];
    const layout = buildFunctionLayout(version);
    const { isFunc } = layout;

    // Total codewords for this version/EC
    const blockMeta = [];
    let totalCW = 0;
    for (const [nb, dc] of spec.groups) {
      for (let b = 0; b < nb; b++) {
        blockMeta.push({ dataLen: dc, ecLen: spec.ecPerBlock });
        totalCW += dc + spec.ecPerBlock;
      }
    }

    // Read & unmask zigzag bitstream
    const rawCW = new Uint8Array(totalCW);
    let cwIdx = 0;
    let curByte = 0;
    let bitCount = 0;
    let upward = true;

    for (let rightCol = size - 1; rightCol >= 1 && cwIdx < totalCW; rightCol -= 2) {
      if (rightCol === 6) rightCol--;
      for (let step = 0; step < size && cwIdx < totalCW; step++) {
        const r = upward ? size - 1 - step : step;
        for (let dx = 0; dx < 2 && cwIdx < totalCW; dx++) {
          const c = rightCol - dx;
          const idx = r * size + c;
          if (!isFunc[idx]) {
            let bit = modules[idx] ? 1 : 0;
            if (maskBit(maskId, r, c)) bit ^= 1;
            curByte = (curByte << 1) | bit;
            bitCount++;
            if (bitCount === 8) {
              rawCW[cwIdx++] = curByte;
              curByte = 0;
              bitCount = 0;
            }
          }
        }
      }
      upward = !upward;
    }

    // De-interleave into RS blocks
    const blocks = blockMeta.map((m) => new Uint8Array(m.dataLen + m.ecLen));
    const maxDataLen = Math.max(...blockMeta.map((m) => m.dataLen));
    let ptr = 0;
    for (let i = 0; i < maxDataLen; i++) {
      for (let b = 0; b < blocks.length; b++) {
        if (i < blockMeta[b].dataLen) {
          blocks[b][i] = rawCW[ptr++];
        }
      }
    }
    for (let i = 0; i < spec.ecPerBlock; i++) {
      for (let b = 0; b < blocks.length; b++) {
        blocks[b][blockMeta[b].dataLen + i] = rawCW[ptr++];
      }
    }

    // Run GF(256) Reed-Solomon error correction on every block
    const decodedData = [];
    let totalErrorsCorrected = 0;
    for (let b = 0; b < blocks.length; b++) {
      const res = rsDecodeBlock(blocks[b], blockMeta[b].ecLen);
      if (!res.ok) {
        return {
          ok: false,
          reason: "Reed-Solomon error budget exceeded",
          finderScore,
          ecLevel,
          maskId,
          errorsCorrected: totalErrorsCorrected,
        };
      }
      totalErrorsCorrected += res.errorsCorrected;
      for (let i = 0; i < res.data.length; i++) decodedData.push(res.data[i]);
    }

    // Parse Byte-mode bitstream
    let bitPos = 0;
    const totalBits = decodedData.length * 8;
    const readBits = (n) => {
      if (bitPos + n > totalBits) return -1;
      let val = 0;
      for (let i = 0; i < n; i++) {
        const b = (decodedData[bitPos >> 3] >> (7 - (bitPos & 7))) & 1;
        val = (val << 1) | b;
        bitPos++;
      }
      return val;
    };

    const mode = readBits(4);
    if (mode !== 0b0100) {
      return {
        ok: false,
        reason: `Unexpected mode header (${mode})`,
        finderScore,
        ecLevel,
        maskId,
        errorsCorrected: totalErrorsCorrected,
      };
    }
    const len = readBits(8);
    if (len < 0 || bitPos + len * 8 > totalBits) {
      return {
        ok: false,
        reason: "Corrupted payload length",
        finderScore,
        ecLevel,
        maskId,
        errorsCorrected: totalErrorsCorrected,
      };
    }

    const outBytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      outBytes[i] = readBits(8);
    }

    return {
      ok: true,
      text: utf8Decode(outBytes),
      bytes: outBytes,
      version,
      ecLevel,
      maskId,
      finderScore,
      errorsCorrected: totalErrorsCorrected,
    };
  }

  const VitaQR = {
    encodeQR,
    decodeQRMatrix,
    maxByteCapacity,
    chooseVersion,
    computeFormatBits,
    rsEncodeBlock,
    rsDecodeBlock,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = VitaQR;
  } else {
    root.VitaQR = VitaQR;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
