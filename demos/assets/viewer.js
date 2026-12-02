(() => {
  "use strict";

  const demos = window.VitaDemosRegistry.VITA_DEMOS;
  const defaultDemo = demos.find(demo => demo.id === "holographic_memory_vault");
  const stage = document.getElementById("viewer-stage");
  const menu = document.getElementById("demo-list");
  const menuToggle = document.querySelector(".menu-toggle");
  const dock = document.getElementById("bg-dock");
  const substrateKey = "vita_bg_mode";
  let initialMode = "wound";
  try {
    initialMode = sessionStorage.getItem(substrateKey) || initialMode;
  } catch {
    // The automaton also works when the browser disables session storage.
  }
  const background = window.VitaBgAutomaton.mount(document.getElementById("vita-bg-canvas"), {
    mode: initialMode, cellSize: 6, interactive: true,
  });
  let selectedDemo;

  for (const demo of demos) {
    const row = document.createElement("a");
    row.className = "demo-item";
    row.href = "#" + demo.id;
    row.textContent = demo.title;
    menu.append(row);
  }

  function closeMenu() {
    menuToggle.setAttribute("aria-expanded", "false");
  }
  document.querySelector(".wordmark").addEventListener("click", closeMenu);
  menuToggle.addEventListener("click", () => {
    menuToggle.setAttribute("aria-expanded", String(menuToggle.getAttribute("aria-expanded") !== "true"));
  });
  menu.addEventListener("click", event => {
    if (event.target.closest("a")) closeMenu();
  });
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    if (menuToggle.getAttribute("aria-expanded") === "true") {
      closeMenu();
      menuToggle.focus();
    }
    if (document.body.classList.contains("zen")) document.getElementById("btn-bg-zen").click();
  });

  function connectDemo(frame, doc) {
    const plate = doc.getElementById("canvas-frame");
    plate.removeAttribute("data-no-bg-input");
    for (const controls of doc.querySelectorAll(".rail, .icon-bar, .split-handle")) {
      controls.setAttribute("data-no-bg-input", "");
    }
    background.setPointerFrame(frame);
    const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
    let focusX = 0.5;
    let focusY = 0.5;
    function trackBrush(event) {
      if (!event.buttons || event.target.closest(".split-handle")) return;
      const rect = plate.getBoundingClientRect();
      focusX = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
      focusY = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
    }
    plate.addEventListener("pointerdown", trackBrush, { passive: true });
    plate.addEventListener("pointermove", trackBrush, { passive: true });
    doc.addEventListener("vita-activity", event => {
      if (reducedMotion.matches || document.hidden) return;
      const host = frame.getBoundingClientRect();
      const bounds = plate.getBoundingClientRect();
      const x = host.left + bounds.left + focusX * bounds.width;
      const y = host.top + bounds.top + focusY * bounds.height;
      if (y < host.top || y > host.bottom) return;
      background.disturbAt(x, y, 26 + 32 * event.detail, 0.25 + 0.5 * event.detail);
    });

    // A selection or committed setting sends a short signal from that
    // control to the nearest side of the live canvas, in page coordinates.
    function signalFrom(control) {
      if (!control || reducedMotion.matches) return;
      const origin = control.getBoundingClientRect();
      if (!origin.width || !origin.height) return;
      const host = frame.getBoundingClientRect();
      const bounds = plate.getBoundingClientRect();
      const inside = control.ownerDocument === doc;
      const x = origin.left + origin.width / 2 + (inside ? host.left : 0);
      const y = origin.top + origin.height / 2 + (inside ? host.top : 0);
      const left = host.left + bounds.left;
      const top = host.top + bounds.top;
      const tx = left + bounds.width * (x < left + bounds.width / 2 ? 0.08 : 0.92);
      const ty = top + Math.max(bounds.height * 0.22, Math.min(bounds.height * 0.78, y - top));
      if (ty < host.top || ty > host.bottom) return;
      focusX = (tx - left) / bounds.width;
      focusY = (ty - top) / bounds.height;
      background.emitTrace(x, y, tx, ty, "teal");
      background.pulseAt(tx, ty, 36, 0.65);
    }

    doc.addEventListener("click", event => {
      signalFrom(event.target.closest('.rail button:not([id^="btn-export"])'));
    });
    doc.addEventListener("change", event => {
      signalFrom(event.target.closest('.rail input[type="range"], .rail select'));
    });
    signalFrom(menu.querySelector('[aria-current="page"]'));
  }

  function showDemo() {
    closeMenu();
    const id = location.hash.slice(1);
    const demo = id === "background" ? null : demos.find(item => item.id === id) || defaultDemo;
    if (selectedDemo === demo) return;
    selectedDemo = demo;
    for (const link of menu.querySelectorAll("a")) {
      if (demo && link.hash === "#" + demo.id) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    document.title = demo ? demo.title + " · VITA" : "VITA";
    document.getElementById("menu-label").textContent = demo ? demo.title : "Demos";
    if (demo && document.body.classList.contains("zen")) document.getElementById("btn-bg-zen").click();
    dock.hidden = Boolean(demo);
    background.setPointerFrame(null);
    stage.replaceChildren();
    if (!demo) return;

    // Keep the canvas, the rail and their event listeners in their original document.
    // Removing the iframe on navigation also stops the previous simulation.
    const frame = document.createElement("iframe");
    frame.title = demo.title;
    frame.name = "vita-viewer";
    frame.src = demo.path;
    frame.addEventListener("load", () => {
      if (!frame.isConnected) return;
      frame.classList.add("ready");
      // Local file URLs can display the demo but may disallow cross-frame input.
      const doc = frame.contentDocument;
      if (doc?.getElementById("canvas-frame")) connectDemo(frame, doc);
    }, { once: true });
    stage.append(frame);
  }
  window.addEventListener("hashchange", showDemo);
  showDemo();

  function mountHomeTools() {
    const tools = document.querySelector(".home-tools");
    const xray = tools.querySelector("#btn-home-xray");
    const h10 = tools.querySelector("#btn-home-h10");
    const reseed = tools.querySelector("#btn-home-reseed");
    for (const button of [xray, h10]) {
      button.addEventListener("click", () => {
        const enabled = button.classList.toggle("active");
        button.setAttribute("aria-pressed", String(enabled));
        if (button === xray) background.setXray(enabled);
        else background.setH10Brake(enabled);
      });
    }
    reseed.addEventListener("click", () => {
      background.clear();
      background.pulseAt(innerWidth * 0.5, innerHeight * 0.38, 58, 1);
    });
    const modeButtons = dock.querySelectorAll("[data-bg-mode]");
    const stat = dock.querySelector("#bg-quiescent-stat");
    function syncDock() {
      for (const button of modeButtons) {
        const active = button.dataset.bgMode === background.getMode();
        button.classList.toggle("active", active);
        button.setAttribute("aria-pressed", String(active));
      }
      const stats = background.getStats();
      stat.textContent = Math.round(stats.quiescentPct) + "%";
      stat.title = (stats.ruleName || stats.mode) + " · " + stat.textContent + " quiescent";
    }
    for (const button of modeButtons) {
      button.addEventListener("click", () => {
        const mode = background.setMode(button.dataset.bgMode);
        if (mode === "wound") background.pulseAt(innerWidth * 0.5, innerHeight * 0.45, 56, 0.85);
        try {
          sessionStorage.setItem(substrateKey, mode);
        } catch {
          // Keep the chosen mode for this page when storage is unavailable.
        }
        syncDock();
      });
    }
    dock.querySelector("#btn-bg-cycle").addEventListener("click", () => {
      background.cycleRule();
      syncDock();
    });
    dock.querySelector("#btn-bg-clear").addEventListener("click", () => {
      background.clear();
      syncDock();
    });
    const zen = dock.querySelector("#btn-bg-zen");
    zen.addEventListener("click", () => {
      const enabled = document.body.classList.toggle("zen");
      background.setZenMode(enabled);
      if (enabled && background.getMode() === "wound") {
        background.pulseAt(innerWidth * 0.5, innerHeight * 0.48, 64, 0.9);
      }
      zen.setAttribute("aria-pressed", String(enabled));
      zen.classList.toggle("active", enabled);
      dock.querySelector("#icon-zen-enter").style.display = enabled ? "none" : "";
      dock.querySelector("#icon-zen-exit").style.display = enabled ? "" : "none";
    });
    syncDock();
    window.setInterval(() => {
      if (!dock.hidden && !document.hidden) syncDock();
    }, 750);
  }
  mountHomeTools();
})();
