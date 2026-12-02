const test = require("node:test");
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { GPSFreeSwarmEngine } = require("../demos/gps_free_swarm/swarm_engine.js");

test("the swarm page requests fresh copies of changed assets", () => {
  const demo = path.join(__dirname, "../demos/gps_free_swarm");
  const html = readFileSync(path.join(demo, "index.html"), "utf8");
  for (const file of ["swarm_engine.js", "app.js", "style.css"]) {
    const source = readFileSync(path.join(demo, file), "utf8").replace(/\r\n/g, "\n");
    const revision = createHash("sha256").update(source).digest("hex").slice(0, 12);
    const attribute = file.endsWith(".js") ? "src" : "href";
    const reference = `${attribute}="./${file}?v=${revision}"`;
    assert.ok(html.includes(reference), `Expected ${reference} in the swarm page`);
  }
});

test("pushing the anchor with a large brush leaves the ring in place", () => {
  const swarm = new GPSFreeSwarmEngine({ seed: 9 });
  swarm.setFormation("ring");
  const origin = swarm.getFormationOrigin();
  for (let i = 0; i < 280; i++) swarm.step();

  for (let hit = 0; hit < 5; hit++) {
    const a = swarm.anchorIdx;
    swarm.blastCircle(swarm.px[a] - 0.08, swarm.py[a] + 0.03, 0.44);
    const after = swarm.getFormationOrigin();
    assert.ok(Math.hypot(after.x - origin.x, after.y - origin.y) < 1e-10);
    for (let i = 0; i < 24; i++) swarm.step();
  }

  for (let i = 0; i < 360; i++) swarm.step();
  assert.ok(swarm.getTelemetry().formationCoveragePct > 95);
  for (let i = 0; i < swarm.totalAgents; i++) {
    assert.ok(Math.hypot(swarm.px[i] - origin.x, swarm.py[i] - origin.y) < 0.75);
  }
});

test("the arena and newly added dots follow the same reference after a wipe", () => {
  const swarm = new GPSFreeSwarmEngine({ seed: 1, formation: "ring" });
  swarm.wipeFraction(0.8);
  assert.notEqual(swarm.anchorIdx, 0);
  const origin = swarm.getFormationOrigin();
  const survivors = swarm.alive.slice();
  swarm.replenishSwarm();
  for (let i = 0; i < swarm.totalAgents; i++) {
    if (survivors[i]) continue;
    const r = Math.hypot(swarm.px[i] - origin.x, swarm.py[i] - origin.y);
    assert.ok(r >= 0.72 && r <= 0.89);
  }

  swarm.step();
  for (let i = 0; i < swarm.totalAgents; i++) {
    assert.ok(Math.abs(swarm.px[i] - origin.x) <= 0.94 + 1e-10);
    assert.ok(Math.abs(swarm.py[i] - origin.y) <= 0.94 + 1e-10);
  }
});
