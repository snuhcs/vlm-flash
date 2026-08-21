#!/usr/bin/env python3
"""Write a synthetic clip for the scripts to run on, with numpy and PIL only.

    python3 scripts/make_clip.py --output clip.mp4
    python3 scripts/run.py --video clip.mp4

Sparsification works on the spread of activation magnitudes across a frame's
tokens. A flat synthetic field has almost no spread, so the vision tower emits
a handful of distinct tokens and any selection statistic measured on it says
nothing.

This draws something a vision tower responds to. Each scene is a 1/f texture
field, which is the amplitude spectrum natural images have, panned behind a
few independently moving textured shapes, with a vignette, exposure drift,
grain and a hard-edged caption. Scene cuts every few seconds force the
per-frame mask to actually change. Against real clips (LLaVA-NeXT and LongVA
demo videos) the defaults land inside the measured range on patch diversity,
intra- and inter-frame token cosine similarity, and spectral slope.

lmms-eval samples 32 frames uniformly over a clip, at 384x384 after a squash
resize, giving 196 tokens per frame on LLaVA-OneVision. The defaults here leave
room for that sampling to land on different scenes.

This only gives the vision tower something to respond to, so the activation
spread the selection works on is not degenerate. Use a real clip for anything
you report.
"""

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CAPTIONS = ["EXIT 4B", "42 km/h", "REC 00:14", "LIVE", "CAM 3", "N 37.46"]


def pink(rng, h, w, beta):
    """A 1/f^beta noise field normalised to [0, 1]."""
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    f = np.hypot(fy, fx)
    f[0, 0] = 1.0
    spec = np.fft.fft2(rng.normal(size=(h, w))) / f**beta
    spec[0, 0] = 0.0
    x = np.fft.ifft2(spec).real
    return (x - x.min()) / (np.ptp(x) + 1e-9)


def texture(rng, h, w, beta):
    """Natural-ish RGB: one luminance field, two weaker chroma fields, gamma.

    The channels share their luminance because real images do. Independent RGB
    noise gives a colour distribution no photograph has.
    """
    lum = pink(rng, h, w, beta)
    ca, cb = pink(rng, h, w, beta + 0.45), pink(rng, h, w, beta + 0.45)
    rgb = np.stack([lum + 0.28 * (ca - 0.5),
                    lum + 0.20 * (cb - 0.5),
                    lum - 0.24 * (ca - 0.5)], -1) * rng.uniform(0.55, 1.0, 3)
    return (255 * np.clip(rgb, 0, 1) ** rng.uniform(1.4, 2.0)).astype(np.uint8)


def scene(rng, w, h, count, beta, caption):
    """One shot: a panning textured background with moving textured shapes."""
    cw, ch = int(w * 1.7), int(h * 1.7)
    bg = Image.fromarray(texture(rng, ch, cw, beta))
    span = min(w, h)

    objects = []
    for _ in range(rng.integers(3, 6)):
        s = int(span * rng.uniform(0.12, 0.32))
        mask = Image.new("L", (s, s), 0)
        draw = ImageDraw.Draw(mask)
        if rng.random() < 0.5:
            draw.ellipse([0, 0, s - 1, s - 1], fill=255)
        else:
            draw.polygon([(int(s * rng.random()), int(s * rng.random()))
                          for _ in range(rng.integers(3, 6))], fill=255)
        objects.append((Image.fromarray(texture(rng, s, s, beta)), mask, s,
                        rng.uniform(0, [w - s, h - s]),
                        rng.normal(0, span * 0.012, 2)))

    origin = rng.uniform(0, [cw - w, ch - h])
    pan = rng.normal(0, [(cw - w) * 0.02, (ch - h) * 0.02])
    yy, xx = np.mgrid[0:h, 0:w] / span - 0.5
    vignette = (1 - 0.45 * (yy**2 + xx**2))[..., None]

    frames = []
    for t in range(count):
        c = np.clip(origin + pan * t, 0, [cw - w, ch - h]).astype(int)
        frame = bg.crop((c[0], c[1], c[0] + w, c[1] + h)).copy()
        for im, mask, s, p0, v in objects:
            p = np.clip(p0 + v * t, -s // 2, [w - s // 2, h - s // 2]).astype(int)
            frame.paste(im, tuple(p), mask)
        if caption:
            tile = Image.new("RGB", (72, 16), (14, 14, 18))
            ImageDraw.Draw(tile).text((3, 3), caption, font=ImageFont.load_default(),
                                      fill=(238, 234, 218))
            tile = tile.resize((w // 6, h // 20), Image.NEAREST)
            box = (w // 14, h - h // 7)
            under = frame.crop((*box, box[0] + tile.width, box[1] + tile.height))
            frame.paste(Image.blend(under, tile, 0.72), box)
        frame = frame.filter(ImageFilter.GaussianBlur(0.6))  # lens, not a sensor grid
        a = np.asarray(frame).astype(np.float32) * vignette
        a *= 1 + 0.12 * np.sin(2 * np.pi * t / max(count, 1))  # exposure drift
        a += rng.normal(0, 2.5, a.shape)  # grain, so no two frames are identical
        frames.append(np.clip(a, 0, 255).astype(np.uint8))
    return frames


class _Formatter(argparse.ArgumentDefaultsHelpFormatter,
                 argparse.RawDescriptionHelpFormatter):
    """Keep the module docstring's layout and print every default."""
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_Formatter)
    ap.add_argument("--output", required=True, help="where to write the clip, e.g. out/clip.mp4")
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--size", default="640x360", help="WxH; the processor resizes anyway")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--scenes", type=int, default=4,
                    help="hard cuts. One mask is chosen per frame, so a clip without a "
                         "cut never exercises that")
    ap.add_argument("--beta", type=float, default=1.35,
                    help="texture spectral exponent. 1.35 puts the power slope near the "
                         "-2.8 to -3.1 that real clips measure, and lower is sharper")
    ap.add_argument("--no-caption", action="store_true",
                    help="drop the on-screen text, where most of the heavy tail comes from")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import cv2  # only for the container. Everything above is numpy and PIL

    w, h = (int(v) for v in args.size.lower().split("x"))
    rng = np.random.default_rng(args.seed)
    per = [args.frames // args.scenes + (i < args.frames % args.scenes)
           for i in range(args.scenes)]

    # mp4v (MPEG-4 Part 2) is the only mp4 encoder in the pip opencv wheels;
    # they ship an FFmpeg built without H.264, so avc1 fails to open.
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"could not open {args.output} for writing")
    for i, count in enumerate(per):
        caption = None if args.no_caption else CAPTIONS[i % len(CAPTIONS)]
        for frame in scene(rng, w, h, count, args.beta, caption):
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()

    cap = cv2.VideoCapture(args.output)
    decoded = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if decoded != args.frames:
        raise SystemExit(f"wrote {args.frames} frames but the file reports {decoded}")
    print(f"{args.output}: {args.frames} frames of {w}x{h} in {args.scenes} scenes, "
          f"{args.fps:g} fps")


if __name__ == "__main__":
    main()
