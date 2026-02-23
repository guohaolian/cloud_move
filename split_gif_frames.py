from __future__ import annotations

"""Split a GIF into individual PNG frames for easy frame-by-frame inspection.

Why?
- PyCharm/IDE image preview often shows only the first frame of a GIF.
- Extracting frames lets you open them like normal images and step manually.

Default input:  outputs/cloud_nowcast.gif
Default output: outputs/gif_frames/

Usage (PowerShell):
  python split_gif_frames.py
  python split_gif_frames.py --gif outputs/cloud_nowcast.gif --out outputs/gif_frames

Also writes a tiny HTML viewer: outputs/gif_frames/frames.html
(Use Left/Right arrows or Prev/Next buttons.)
"""

import argparse
from pathlib import Path

from PIL import Image, ImageSequence


def split_gif(gif_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(gif_path) as im:
        n = 0
        for i, frame in enumerate(ImageSequence.Iterator(im)):
            # Convert to RGB so the saved PNGs display consistently
            rgb = frame.convert("RGB")
            frame_path = out_dir / f"{i:04d}.png"
            rgb.save(frame_path, format="PNG")
            n += 1

    frames = sorted(out_dir.glob("*.png"))
    frame_names = [p.name for p in frames]
    # Minimal offline viewer (relative paths so it works anywhere)
    html = """<!doctype html>
<meta charset=\"utf-8\">
<title>GIF Frames</title>
<style>
  body { font-family: sans-serif; margin: 12px; }
  img { max-width: 96vw; max-height: 90vh; border: 1px solid #ccc; }
  .bar { margin: 8px 0; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  code { font-size: 0.95em; }
</style>
<div class=\"bar\">
  <button id=\"prev\">Prev</button>
  <button id=\"next\">Next</button>
  <input id=\"slider\" type=\"range\" min=\"0\" max=\"0\" value=\"0\" step=\"1\" style=\"width: min(480px, 70vw)\">
  <span id=\"idx\"></span>
</div>
<img id=\"img\" />
<script>
const frames = [%s];
let i = 0;
const img = document.getElementById('img');
const idx = document.getElementById('idx');
const slider = document.getElementById('slider');
slider.max = Math.max(0, frames.length - 1);
function show() {
  img.src = frames[i];
  slider.value = i;
  idx.innerHTML = (i + 1) + ' / ' + frames.length + ' : <code>' + frames[i] + '</code>';
}
document.getElementById('prev').onclick = () => { i = (i - 1 + frames.length) %% frames.length; show(); };
document.getElementById('next').onclick = () => { i = (i + 1) %% frames.length; show(); };
slider.oninput = () => { i = parseInt(slider.value, 10); show(); };
document.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft') document.getElementById('prev').click();
  if (e.key === 'ArrowRight') document.getElementById('next').click();
});
show();
</script>
""" % (", ".join(["\"" + name + "\"" for name in frame_names]))

    (out_dir / "frames.html").write_text(html, encoding="utf-8")
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gif", type=str, default=str(Path("outputs") /"recursive"/ "chgt_nowcast.gif"))
    p.add_argument("--out", type=str, default=str(Path("outputs") / "gif_frames_recursive"))
    args = p.parse_args()

    gif_path = Path(args.gif)
    out_dir = Path(args.out)

    if not gif_path.exists():
        raise SystemExit(f"GIF not found: {gif_path}")

    n = split_gif(gif_path, out_dir)
    print(f"Extracted {n} frames to {out_dir}")
    print(f"Open: {out_dir / 'frames.html'}")


if __name__ == "__main__":
    main()

