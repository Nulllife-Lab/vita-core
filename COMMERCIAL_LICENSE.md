# Commercial Licensing & Open-Research / Humanitarian Pledge for VITA

**Copyright (C) 2026 Francis Renzaho (`frank@nulllife.dev`)**

**VITA** is dual-licensed by **Francis Renzaho**:

1. **Open-Source License (Free for Open Research & AGPLv3-Compliant Projects):**  
   The entire VITA codebase, Rust + `wgpu` (Vulkan) compute engines, robotics runtimes, and experiment suites are publicly available under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).  
   Under AGPLv3, researchers, students, hobbyists, and open-source teams may freely run, inspect, modify, reproduce, and build upon VITA, provided that any distributed derivative works or network-accessible services built on VITA also disclose their complete corresponding source code under AGPLv3.

2. **Open-Research & Humanitarian Pledge (Royalty-Free):**  
   To ensure this research accelerates science and never hinders human progress, **Francis Renzaho** pledges that VITA — as well as any future patents or derived systems owned by Francis Renzaho — will be licensed **royalty-free** for:
   - Universities, academic researchers, students, and independent scientists conducting open non-commercial research;
   - Registered non-profit and open-source educational initiatives;
   - Non-commercial humanitarian, disaster-relief, wildlife/environmental protection, and search-and-rescue deployments.

3. **Commercial License (Closed-Source / Proprietary Deployment):**  
   If your for-profit organization wishes to incorporate any part of VITA—including the **VITA Core `v5` pure Rust + `wgpu` (Vulkan) engine**, **zero-shot `LatentHyperDNA` robotics shock-adaptation runtime**, **sparse PDE / anomaly observers**, or **trillion-scale Vulkan ruliology & hypergraph kernels**—into a proprietary product, embedded robot controller, or closed-source cloud/SaaS service without the copyleft obligations of AGPLv3, a **Commercial License** is available.

---

## Requesting a Commercial License

Contact: **Francis Renzaho** (`frank@nulllife.dev`)

Please include:
- Organization name and intended deployment scope (e.g., robotics hardware, internal R&D, SaaS/API service, embedded Vulkan/WebGPU compute).
- Which VITA subsystems you plan to license (`src/robotics/`, `src/language/v5/rust/`, `src/physics/rust_ruliology/`, `src/foundations/`, etc.).
- Team size / deployment scale.

---

## Third-Party Assets & Upstream Credits

A commercial license from **Francis Renzaho** covers **only original VITA source code and compiled recipes authored by Francis Renzaho**. External datasets, pretrained weights, robot meshes, and dependencies remain governed by their respective upstream licenses:

- **Distill Growing Neural Cellular Automata** (Mordvintsev, Randazzo, Niklasson & Levin, *Distill*, 2020): Apache-2.0.
- **Pollen Robotics Open Duck / MicroDuck MJCF Assets**: Upstream Pollen Robotics open-source hardware/MJCF license.
- **MuJoCo Physics Engine**: Apache-2.0.
- **`state-spaces/mamba-130m-hf`** pretrained weights (if downloaded locally): Apache-2.0.
- **Rust / `wgpu` / Python ecosystem crates & packages**: MIT / Apache-2.0 / BSD per `Cargo.toml` and `pyproject.toml`.
