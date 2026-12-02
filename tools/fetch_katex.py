"""Download KaTeX v0.16.11 locally into tools/_katex/ for 100% offline PDF math typesetting."""

from __future__ import annotations

from pathlib import Path
import re
import urllib.request

BASE_URL = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
OUT_DIR = Path(__file__).resolve().parent / "_katex"


def download(rel_path: str, dest: Path) -> bytes:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{rel_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "vita-pdf-builder/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return data


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    css_bytes = download("katex.min.css", OUT_DIR / "katex.min.css")
    download("katex.min.js", OUT_DIR / "katex.min.js")
    download("contrib/auto-render.min.js", OUT_DIR / "contrib" / "auto-render.min.js")

    css_text = css_bytes.decode("utf-8")
    woff2_files = sorted(set(re.findall(r"fonts/[A-Za-z0-9_\-]+\.woff2", css_text)))
    print(f"Downloading {len(woff2_files)} KaTeX WOFF2 font files...")
    for wf in woff2_files:
        download(wf, OUT_DIR / wf)
    print(f"[OK] Cached KaTeX v0.16.11 offline in {OUT_DIR} ({len(woff2_files)} fonts).")


if __name__ == "__main__":
    main()
