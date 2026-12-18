"""Draws the AREIS logo (same geometry as the SVG in index.html) into areis/ui/areis.ico.

No image library needed: numpy rasterises it with 4x supersampling, then each
size is stored as a PNG inside the .ico.
"""
import struct
import zlib
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "areis" / "ui" / "areis.ico"
SIZES = [256, 64, 48, 32, 24, 16]


def rounded_rect(xx, yy, x, y, w, h, r):
    cx = np.clip(xx, x + r, x + w - r)
    cy = np.clip(yy, y + r, y + h - r)
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def render(size: int) -> np.ndarray:
    ss = 4
    n = size * ss
    coords = (np.arange(n) + 0.5) / n * 32  # pixel centres in the SVG's 32x32 viewBox
    xx, yy = np.meshgrid(coords, coords)
    img = np.zeros((n, n, 4), dtype=np.float64)

    def paint(mask, rgb):
        img[mask, :3] = rgb
        img[mask, 3] = 1.0

    paint(rounded_rect(xx, yy, 1, 1, 30, 30, 9), (0x3a, 0x37, 0x33))           # border
    paint(rounded_rect(xx, yy, 1.6, 1.6, 28.8, 28.8, 8.4), (0x2b, 0x29, 0x26))  # face
    t = np.clip((xx + yy) / 64, 0, 1)[..., None]                                 # diagonal gradient
    grad = (1 - t) * np.array([0xf2, 0xb4, 0x6e]) + t * np.array([0xd9, 0x82, 0x4a])
    for x, y, h in ((8, 12, 8), (14.2, 7.5, 17), (20.4, 10, 12)):
        m = rounded_rect(xx, yy, x, y, 3.6, h, 1.8)
        img[m, :3] = grad[m]
        img[m, 3] = 1.0

    img = img.reshape(size, ss, size, ss, 4).mean(axis=(1, 3))  # downsample = anti-aliasing
    rgb = np.where(img[..., 3:] > 0, img[..., :3] / np.maximum(img[..., 3:], 1e-9), 0)
    return np.dstack([rgb, img[..., 3:] * 255]).round().clip(0, 255).astype(np.uint8)


def png(rgba: np.ndarray) -> bytes:
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main():
    images = [png(render(s)) for s in SIZES]
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = b""
    for s, data in zip(SIZES, images):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    OUT.write_bytes(header + entries + b"".join(images))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
