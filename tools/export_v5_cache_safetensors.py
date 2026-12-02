"""Export cached PyTorch Wikipedia concept dataset to pure .safetensors for Rust wgpu training."""
from __future__ import annotations

from pathlib import Path
import torch
from safetensors.torch import save_file


def main() -> None:
    src = Path("data/models/vita_v5/wiki_concept_cache_24000x5.pt")
    dst = Path("data/models/vita_v5/wiki_concept_cache_24000x5.safetensors")
    if not src.exists():
        raise FileNotFoundError(f"Missing cache: {src}")
    data = torch.load(src, map_location="cpu", weights_only=True)
    out = {
        "z_goals": data["z_goals"].float().contiguous(),
        "z_steps": data["z_steps"].float().contiguous(),
        "roles": data["roles"].to(torch.int32).contiguous(),
    }
    save_file(out, str(dst))
    print(f"Exported {dst} ({dst.stat().st_size / 1e6:.1f} MB): "
          f"z_goals={tuple(out['z_goals'].shape)}, z_steps={tuple(out['z_steps'].shape)}, roles={tuple(out['roles'].shape)}")


if __name__ == "__main__":
    main()
