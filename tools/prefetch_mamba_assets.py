"""One-time offline cache prefetch for VITA Broca-Mamba (model + Stage-A human dialogue datasets).

Downloads into `data/hf_cache/` (gitignored) so local RX 9060 XT ROCm training and VITA-Chat
inference both run 100% offline thereafter.
"""
from __future__ import annotations

import os
from pathlib import Path

CACHE_DIR = Path("data/hf_cache").resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_DATASETS_CACHE"] = str(CACHE_DIR / "datasets")

from datasets import load_dataset
from transformers import AutoTokenizer, MambaForCausalLM


def main() -> None:
    print(f"Prefetching HuggingFace assets into {CACHE_DIR} ...")
    print("  [1/4] state-spaces/mamba-130m-hf ...")
    AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf")
    MambaForCausalLM.from_pretrained("state-spaces/mamba-130m-hf")

    for idx, name in enumerate(
        ["databricks/databricks-dolly-15k", "stanfordnlp/coqa", "OpenAssistant/oasst1"],
        start=2,
    ):
        print(f"  [{idx}/4] {name} ...")
        ds = load_dataset(name, split="train")
        print(f"        cached {len(ds):,} rows")

    print("All Mamba-130M & Stage-A dialogue assets cached locally!")


if __name__ == "__main__":
    main()
