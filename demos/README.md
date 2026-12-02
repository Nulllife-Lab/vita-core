# VITA Interactive Demos

**Live site:** [**`https://nulllife-lab.github.io/vita-core/`**](https://nulllife-lab.github.io/vita-core/)

A zero-dependency static viewer for six interactive VITA cellular automata. The homepage opens Holographic QR Vault. Choose a demo from the left menu to load its canvas and its own controls, with settings expanded. Each selection has a shareable URL, such as [Living DNA Studio](https://nulllife-lab.github.io/vita-core/#living_dna_studio) (or locally via [index.html#living_dna_studio](index.html#living_dna_studio)).

---

## Site-Wide Living Automaton & Zen Canvas

Every page across the portal runs on a shared, zero-dependency VITA cellular substrate (`assets/bg_automaton.js`):

1. Select the **VITA** wordmark to explore the background. The bottom dock switches between five substrates and remembers the selection for the session.
   - **Wound** *(default)*: 100% quiescent spotless white paper at rest; cursor wounds bloom into contractive `3×3` wavelets and decay back to stillness.
   - **Gray–Scott**: 2D isotropic reaction–diffusion morphogenesis waves (`F, k` presets + symmetric catalyst rings).
   - **Circuit (`W1.5`)**: Self-healing rectilinear Wireworld micro-traces that regrow severed paths locally.
   - **262k Life (`Paper 4`)**: Outer-totalistic rule-space (`B3/S23`, HighLife, Day&Night, Morley, Seeds) with canonical Glider / LWSS / R-Pentomino / Pulsar click stamps.
   - **Continuum (`W5`)**: Coupled Kuramoto phase-oscillator field that desynchronizes on touch and re-locks locally.
2. The expand button in the dock opens Zen Canvas. Press `Esc` to restore the menu.
3. The top-right buttons control the background’s wound X-Ray, H10 boundary brake, and reseeding. Within a demo, the settings panel and playback controls act on that demo. When served over HTTP, brush strokes and setting changes also send signals into the surrounding field.

---

## Site Structure

```text
demos/
├── index.html                        # Main viewer and background controls
├── .nojekyll                         # Verbatim static serving on GitHub Pages
├── assets/
│   ├── theme.css                     # Shared Distill-inspired white-paper stylesheet
│   ├── demos-registry.js             # Demo catalog, embedded settings, standalone navigation
│   ├── bg_automaton.js               # Full-viewport background automaton
│   ├── viewer.css                    # Desktop and mobile viewer layouts
│   └── viewer.js                     # Demo selection and shared background interactions
├── holographic_memory_vault/         # ★ LIVE #1 — Holographic QR Vault
├── living_dna_studio/                # ★ LIVE #2 — Living DNA Studio (Morphogenesis & Chimeras)
├── self_healing_circuit/             # ★ LIVE #3 — Self-Healing Circuits (W1.5 3×3 Logic)
├── sparse_physics_xray/              # ★ LIVE #4 — Sparse Physics X-Ray (Gray-Scott, Fluid, 262k Rules)
├── wound_replanner_lab/              # ★ LIVE #5 — Wound Re-Planner (System-1 / System-2 Maze DP)
├── gps_free_swarm/                   # ★ LIVE #6 — GPS-Free Swarm (W1 + W5 Self-Assembly)
└── README.md
```

---

## Running Locally

From the repository root, start the static server and open [VITA](http://localhost:8080/).

```powershell
python -m http.server 8080 --directory demos
```

You can also open [index.html](index.html) directly from disk to use the demos and their controls.

---

## GitHub Pages Deployment

All assets use relative paths with zero external CDNs, fonts, or bundlers, and `.github/workflows/pages.yml` automatically publishes `./demos` at the site root on every push to `main`:

1. Push `main` to `https://github.com/Nulllife-Lab/vita-core`.
2. One-time repository setting: open **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. The live portal is served at [**`https://nulllife-lab.github.io/vita-core/`**](https://nulllife-lab.github.io/vita-core/).

---

## Live Demo Catalog

| Status | Demo | Folder | Highlights |
| :---: | :--- | :--- | :--- |
| **LIVE** | **Holographic QR Vault** | `holographic_memory_vault/` | Zero-SGD Exact Spline & Neural Fourier DNA, `99.98%` 1-cell Lazarus recovery, live GF(256) Reed–Solomon pixel decoder, `H10` brake knockout, Python `.dna.json` export. |
| **LIVE** | **Living DNA Studio** | `living_dna_studio/` | Nine original organism illustrations, three procedural symbols, scalpel and ectopic seeding, chimera grafting, image import and DNA export. |
| **LIVE** | **Self-Healing Circuits** | `self_healing_circuit/` | Strictly local `3×3` morphogenesis + concurrent Boolean signal propagation (Half-Adder, MUX, Majority, Parity, Ring Oscillator, custom 2-input truth-table synthesis); slash live silicon and watch gates regrow to `100%` accuracy. |
| **LIVE** | **Sparse Physics X-Ray** | `sparse_physics_xray/` | Split-screen physics vs wound-gated S2 X-Ray across 2D Gray–Scott PDEs (`80%–99.3%` sparse), 2D incompressible vorticity mergers (`E` & `Z` conservation), and the `262,144`-rule 2D cellular universe explorer. |
| **LIVE** | **Wound Re-Planner** | `wound_replanner_lab/` | Interactive braided labyrinths (`25×25`–`41×41`) with live wall blockades showing frozen System-1 (`90%–99.4%` compute saved) and localized System-2 incremental Bellman shortest-path repair. |
| **LIVE** | **GPS-Free Swarm** | `gps_free_swarm/` | `240` decentralized agents with zero global GPS self-assembling 6 broadcast formations (`VITA`, Ring, Star, Chevron, Butterfly, Hex) via local-neighbor metric-free consensus (`W1` + `W5`) and reforming after `50%`–`80%` wipes. |

---

## Adding a New Demo

1. Create `demos/<demo_id>/index.html` linking `../assets/theme.css`, `../assets/bg_automaton.js`, and `../assets/demos-registry.js`, then mount the shared header (which also mounts the subtle living margin background automatically):
   ```html
   <header id="vita-topbar"></header>
   <script src="../assets/bg_automaton.js"></script>
   <script src="../assets/demos-registry.js"></script>
   <script>
     window.VitaDemosRegistry.mountTopbar({ activeDemoId: "<demo_id>", basePath: "../" });
   </script>
   ```
2. Set `status: "live"` (and an optional `bgMode` hint) for `<demo_id>` in [`demos/assets/demos-registry.js`](assets/demos-registry.js).

---

## Python Interoperability (`.dna.json`)

Living DNA Studio uses a 72 × 72 DNA field for growth. In Tissue view each healed cell reveals its portion of the original 1,050 × 1,050 illustration. PNG snapshots capture that view. DNA exports contain the cellular field. [Artwork and license](https://zenodo.org/records/18395998)

Every `.dna.json` exported from **Holographic QR Vault** or **Living DNA Studio** loads directly into VITA's Python compiler:

```python
from src.foundations.dna_compiler import MorphogenesisDNA, DNACellularEngine

dna = MorphogenesisDNA.load_json("specimen.dna.json")
engine = DNACellularEngine(dna)
seed = engine.make_seed(grid_size=dna.height + 12)
grown = engine.rollout(seed, steps=160, fire_rate=0.5)
```
