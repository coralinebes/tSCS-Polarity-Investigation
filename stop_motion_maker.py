#!/usr/bin/env python3
"""
Combine stop-motion frames under:
  <script_dir>/gaf_analysis_output/radar_frames/<version>/<theme>/<condition>/*.(png|jpg|jpeg)
(or flat <version>/<condition>/) into videos (MP4 by default, plus optional GIF).

Install dependency if needed:
  pip install imageio imageio-ffmpeg pillow
"""
import argparse
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

VERSIONS = ["v1", "v2", "v3"]
THEMES = ["dark", "light"]
CONDITIONS = [
    "sub01_anodic",
    "sub01_cathodic",
    "sub_01_anodic",
    "sub_01_cathodic",
    "sub02_anodic",
    "sub02_cathodic",
    "sub04_anodic",
    "sub04_cathodic",
]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def natural_sort_key(path: Path):
    """Sort filenames so frame_02 comes before frame_10."""
    return [
        int(tok) if tok.isdigit() else tok.lower()
        for tok in re.split(r"(\d+)", path.name)
    ]


def load_frame_rgb(path: Path, target_size=None, bg_color=(255, 255, 255)):
    """Load an image as an RGB uint8 array, flattening transparency onto bg_color."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, (*bg_color, 255))
            im_rgb = Image.alpha_composite(canvas, rgba).convert("RGB")
        else:
            im_rgb = im.convert("RGB")

        if target_size is not None and im_rgb.size != target_size:
            im_rgb = im_rgb.resize(target_size, Image.Resampling.LANCZOS)

        return np.asarray(im_rgb, dtype=np.uint8), im_rgb.size


def frames_to_mp4(frame_paths, out_path: Path, fps: int, bg_color):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Use first frame's dimensions; H.264/yuv420p requires even width and height
    _, (w, h) = load_frame_rgb(frame_paths[0], bg_color=bg_color)
    even_w = w - (w % 2)
    even_h = h - (h % 2)
    target_size = (even_w, even_h)

    writer = imageio.get_writer(
        out_path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
    )
    try:
        for p in frame_paths:
            arr, _ = load_frame_rgb(p, target_size=target_size, bg_color=bg_color)
            writer.append_data(arr)
    finally:
        writer.close()


def frames_to_gif(frame_paths, out_path: Path, fps: int, bg_color):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000 / max(fps, 1)))
    pil_frames = []
    target_size = None
    for p in frame_paths:
        arr, sz = load_frame_rgb(p, target_size=target_size, bg_color=bg_color)
        if target_size is None:
            target_size = sz
        pil_frames.append(Image.fromarray(arr))

    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )


def process_folder(folder: Path, out_base: Path, fps: int, bg_color, make_gif: bool):
    if not folder.is_dir():
        return

    frames = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS],
        key=natural_sort_key,
    )
    if not frames:
        print(f"[skip] No image frames in: {folder}")
        return

    mp4_path = out_base / f"{folder.name}.mp4"
    frames_to_mp4(frames, mp4_path, fps=fps, bg_color=bg_color)
    print(f"[ok] {mp4_path} ({len(frames)} frames @ {fps} fps)")

    if make_gif:
        gif_path = out_base / f"{folder.name}.gif"
        frames_to_gif(frames, gif_path, fps=fps, bg_color=bg_color)
        print(f"[ok] {gif_path}")


def main():
    ap = argparse.ArgumentParser(description="Stitch stop-motion radar frames into videos.")
    ap.add_argument(
        "--frames-root",
        type=Path,
        default=HERE / "gaf_analysis_output" / "radar_frames",
        help="Root directory containing v1, v2, v3",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "gaf_analysis_output" / "radar_videos",
        help="Output directory for generated videos",
    )
    ap.add_argument("--fps", type=int, default=6, help="Frames per second (default: 6)")
    ap.add_argument(
        "--bg",
        type=str,
        default=None,
        choices=["white", "black"],
        help="Override background color for flattening alpha (default: black for 'dark', white for 'light')",
    )
    ap.add_argument(
        "--gif",
        action="store_true",
        help="Also export an animated .gif alongside each .mp4",
    )
    args = ap.parse_args()

    found_any = False
    for ver in VERSIONS:
        ver_dir = args.frames_root / ver
        if not ver_dir.is_dir():
            print(f"[skip] Missing version folder: {ver_dir}")
            continue

        # Check theme subfolders (dark / light) first
        theme_dirs = [ver_dir / t for t in THEMES if (ver_dir / t).is_dir()]
        if theme_dirs:
            for t_dir in theme_dirs:
                default_bg = (0, 0, 0) if t_dir.name == "dark" else (255, 255, 255)
                if args.bg == "white":
                    bg_color = (255, 255, 255)
                elif args.bg == "black":
                    bg_color = (0, 0, 0)
                else:
                    bg_color = default_bg

                for cond in CONDITIONS:
                    cond_dir = t_dir / cond
                    if cond_dir.is_dir():
                        found_any = True
                        process_folder(
                            cond_dir,
                            args.out_dir / ver / t_dir.name,
                            fps=args.fps,
                            bg_color=bg_color,
                            make_gif=args.gif,
                        )
        else:
            # Fallback if conditions sit directly under <version>/
            bg_color = (0, 0, 0) if args.bg == "black" else (255, 255, 255)
            for cond in CONDITIONS:
                cond_dir = ver_dir / cond
                if cond_dir.is_dir():
                    found_any = True
                    process_folder(
                        cond_dir,
                        args.out_dir / ver,
                        fps=args.fps,
                        bg_color=bg_color,
                        make_gif=args.gif,
                    )

    if not found_any:
        print(f"[warn] No matching frame folders found under: {args.frames_root}")


if __name__ == "__main__":
    main()