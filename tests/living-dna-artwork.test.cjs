const test = require("node:test");
const assert = require("node:assert/strict");
const Studio = require("../demos/living_dna_studio/studio_engine.js");
const DNAEngine = require("../demos/holographic_memory_vault/vita_dna_engine.js");

test("a thin feature crossing four growth cells keeps its source color and coverage", () => {
  const side = 33;
  const pixels = new Uint8ClampedArray(side * side * 4);
  const color = [240, 120, 30, 192];
  pixels.set(color, (16 * side + 16) * 4);

  // A two-cell drawing with the Studio's four-cell margin. The source pixel
  // straddles the corner between all four cells and misses their sample centers.
  const size = 10;
  const { rgba, supportMask } = Studio.sampleArtworkField(pixels, side, side, size);
  const expectedAlpha = (color[3] / 255) / (side * side);
  for (const y of [4, 5]) {
    for (const x of [4, 5]) {
      const offset = (y * size + x) * 4;
      for (let c = 0; c < 3; c++) {
        assert.ok(Math.abs(rgba[offset + c] - color[c] / 255) < 1e-6);
      }
      assert.ok(Math.abs(rgba[offset + 3] - expectedAlpha) < 1e-8);
    }
  }

  const dna = Studio.compileCustomRGBAToDNA(rgba, size, size, DNAEngine, { alphaThreshold: 0, supportMask });
  assert.equal(dna.meta.visibleCount, 4);
  assert.equal(dna.meta.aliveCount, 16);
  const neighbor = (3 * size + 4) * 5;
  assert.deepEqual(Array.from(dna.fieldRgbaM.subarray(neighbor, neighbor + 5)), [0, 0, 0, 0, 1]);

  const unpadded = Studio.compileCustomRGBAToDNA(rgba, size, size, DNAEngine, { alphaThreshold: 0 });
  assert.equal(unpadded.meta.aliveCount, 4);
});
