"""Download all 31 official Distill Growing NCA WebGL models into data/models/."""

from pathlib import Path
import json
import urllib.parse
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/distillpub/post--growing-ca/master/public/webgl_models8/"

EMOJI_NAMES = {
    "🎄": "tree",
    "🐞": "ladybug",
    "🐠": "fish",
    "👁": "eye",
    "💥": "explosion",
    "🕸": "web",
    "😀": "smiley",
    "🥨": "pretzel",
    "🦋": "butterfly",
    "🦎": "lizard",
}


def main() -> None:
    out_dir = Path("data/models")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    targets = []
    for regime in ("ex1", "ex2", "ex3"):
        for emoji, slug in EMOJI_NAMES.items():
            targets.append((regime, slug, f"{regime}_{emoji}.json", f"{regime}_{slug}.json"))
    targets.append(("ex3", "planarian", "ex3_planarian.json", "ex3_planarian.json"))

    for regime, slug, remote_name, local_name in targets:
        local_path = out_dir / local_name
        url = BASE_URL + urllib.parse.quote(remote_name)
        if not local_path.exists() or local_path.stat().st_size < 1000:
            urllib.request.urlretrieve(url, local_path)
            status = "downloaded"
        else:
            status = "cached"
        manifest.append({"regime": regime, "shape": slug, "file": str(local_path).replace("\\", "/")})
        print(f"  [{status}] {local_name} ({local_path.stat().st_size} bytes)")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Total models ready: {len(manifest)}")


if __name__ == "__main__":
    main()
