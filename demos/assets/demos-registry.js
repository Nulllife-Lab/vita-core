/**
 * VITA Demos — Minimal Multi-Demo Registry, Shared Header & Subtle Site-Wide Background
 */
(function (root) {
  "use strict";

  const VITA_DEMOS = [
    {
      id: "holographic_memory_vault",
      title: "Holographic QR Vault",
      status: "live",
      category: "Morphogenesis",
      path: "holographic_memory_vault/index.html",
      stat: "99.98% → 100%",
      bgMode: "wound",
    },
    {
      id: "living_dna_studio",
      title: "Living DNA Studio",
      status: "live",
      category: "Morphogenesis",
      path: "living_dna_studio/index.html",
      stat: "0 SGD · Chimera",
      bgMode: "grayscott",
    },
    {
      id: "self_healing_circuit",
      title: "Self-Healing Circuits",
      status: "live",
      category: "Logic",
      path: "self_healing_circuit/index.html",
      stat: "W1.5 · 3×3",
      bgMode: "circuit",
    },
    {
      id: "sparse_physics_xray",
      title: "Sparse Physics X-Ray",
      status: "live",
      category: "Physics",
      path: "sparse_physics_xray/index.html",
      stat: "99.3% sparse",
      bgMode: "ruliology",
    },
    {
      id: "wound_replanner_lab",
      title: "Wound Re-Planner",
      status: "live",
      category: "Logic",
      path: "wound_replanner_lab/index.html",
      stat: "99.4% sparse",
      bgMode: "wound",
    },
    {
      id: "gps_free_swarm",
      title: "GPS-Free Swarm",
      status: "live",
      category: "Robotics",
      path: "gps_free_swarm/index.html",
      stat: "W1+W5 · 0 GPS",
      bgMode: "continuum",
    },
  ];

  // The frame name is also readable when local files have opaque origins.
  const sharedSurface = (root.name === "vita-viewer" && root.parent !== root)
    || root.frameElement?.dataset?.vitaSurface === "shared";
  let lastActivity = null;
  let lastSignalTime = -Infinity;

  // Use the demo's existing telemetry cadence. Only a change in activity
  // wakes the surrounding field, including the drop as a repair completes.
  function reportActivity(percent) {
    if (!sharedSurface) return;
    if (lastActivity === null) lastActivity = percent;
    const change = Math.abs(percent - lastActivity);
    const now = performance.now();
    if (change < 4 || now - lastSignalTime < 320) return;
    lastActivity = percent;
    lastSignalTime = now;
    document.dispatchEvent(new CustomEvent("vita-activity", { detail: Math.min(1, change / 40) }));
  }

  function clearDemoCanvas(ctx, paper, transparent = sharedSurface) {
    const { width, height } = ctx.canvas;
    if (transparent) {
      ctx.clearRect(0, 0, width, height);
    } else {
      ctx.fillStyle = paper;
      ctx.fillRect(0, 0, width, height);
    }
  }

  // Recover straight RGBA from a pixel that was drawn over white paper.
  function removeWhiteMatte(bytes, index, opacity) {
    if (opacity >= 1) return;
    bytes[index + 3] = 255 * opacity;
    if (opacity <= 0) return;
    const paper = 255 * (1 - opacity);
    for (let channel = index; channel < index + 3; channel++) {
      bytes[channel] = (bytes[channel] - paper) / opacity;
    }
  }

  function demoPng(canvas, render) {
    if (!sharedSurface) return canvas.toDataURL("image/png");
    try {
      render(false);
      return canvas.toDataURL("image/png");
    } finally {
      render(true);
    }
  }

  function mountSubpageBackground(host) {
    const bgApi =
      root.VitaBgAutomaton ||
      (typeof window !== "undefined" ? window.VitaBgAutomaton : null);
    if (
      !bgApi ||
      typeof bgApi.mount !== "function" ||
      typeof document === "undefined" ||
      !document.body ||
      typeof document.createElement !== "function" ||
      document.getElementById("vita-bg-canvas")
    ) {
      return null;
    }

    const bgEl = document.createElement("canvas");
    bgEl.id = "vita-bg-canvas";
    if (typeof bgEl.setAttribute === "function") {
      bgEl.setAttribute("aria-hidden", "true");
    }
    if (bgEl.style) {
      bgEl.style.position = "fixed";
      bgEl.style.inset = "0";
      bgEl.style.width = "100vw";
      bgEl.style.height = "100vh";
      bgEl.style.zIndex = "0";
      bgEl.style.pointerEvents = "none";
    }

    if (document.body.firstChild && typeof document.body.insertBefore === "function") {
      document.body.insertBefore(bgEl, document.body.firstChild);
    } else if (typeof document.body.appendChild === "function") {
      document.body.appendChild(bgEl);
    }

    // Keep demo plates & topbar crisp and isolated from background pointer capture
    if (host && typeof host.setAttribute === "function") {
      host.setAttribute("data-no-bg-input", "");
    }
    if (typeof document.querySelectorAll === "function") {
      document.querySelectorAll(".canvas-frame").forEach((el) => {
        if (typeof el.setAttribute === "function") {
          el.setAttribute("data-no-bg-input", "");
        }
      });
    }

    try {
      const ctrl = bgApi.mount(bgEl, {
        mode: "wound",
        cellSize: 6,
        interactive: true,
        opacityScale: 0.55,
      });
      if (ctrl && typeof ctrl.setOpacityScale === "function") {
        ctrl.setOpacityScale(0.55);
      }
      root.__vitaSubpageBgCtrl = ctrl;
      return ctrl;
    } catch (_e) {
      return null;
    }
  }

  function mountTopbar(opts) {
    const { activeDemoId = null, basePath = "./" } = opts || {};
    if (sharedSurface) {
      document.documentElement.classList.add("embedded-demo");
      const sheet = document.createElement("link");
      sheet.rel = "stylesheet";
      sheet.href = basePath + "assets/viewer.css";
      document.head.append(sheet);
      const rail = document.querySelector(".rail");
      if (!rail) return;
      const heading = document.createElement("h2");
      heading.className = "settings-heading";
      heading.id = "viewer-settings-heading";
      heading.textContent = "Settings";
      rail.prepend(heading);
      rail.setAttribute("role", "region");
      rail.setAttribute("aria-labelledby", heading.id);
      return;
    }
    const host = document.getElementById("vita-topbar");
    if (!host) return;

    const optionsHtml = [
      `<option value="${basePath}index.html"${activeDemoId === null ? " selected" : ""}>Demos</option>`,
      ...VITA_DEMOS.map(
        (d) =>
          `<option value="${basePath}${d.path}"${d.id === activeDemoId ? " selected" : ""}>${d.title}</option>`
      ),
    ].join("");

    host.innerHTML = `
      <div class="vita-topbar-inner">
        <a class="vita-brand" href="${basePath}index.html">VITA</a>
        <select id="vita-switcher-select" class="vita-switcher" aria-label="Switch demo">
          ${optionsHtml}
        </select>
      </div>
    `;

    const sel = document.getElementById("vita-switcher-select");
    if (sel) {
      sel.addEventListener("change", (e) => {
        if (e.target.value) window.location.href = e.target.value;
      });
    }

    mountSubpageBackground(host);
  }

  const api = { VITA_DEMOS, mountTopbar, sharedSurface, clearDemoCanvas, removeWhiteMatte, demoPng, reportActivity };
  root.VitaDemosRegistry = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
