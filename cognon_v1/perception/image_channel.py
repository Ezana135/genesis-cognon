"""Bounded image → numerical observation (supplied transforms, not invented understanding)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

from .frames import extract_groups


MAX_BYTES = 5 * 1024 * 1024
MAX_WORKING = (128, 128)


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgba(path: Path) -> tuple[int, int, list[list[tuple[int, int, int]]]]:
    """Minimal PNG decoder for RGB/RGBA 8-bit (no dependency). Rejects oversized files."""
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("image exceeds size budget")
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos = 8
    width = height = None
    bit_depth = color_type = None
    idat = bytearray()
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError("truncated PNG chunk")
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        pos += 4
        ctype = data[pos : pos + 4]
        pos += 4
        if pos + length + 4 > len(data):
            raise ValueError("truncated PNG chunk")
        chunk = data[pos : pos + length]
        pos += length
        pos += 4  # crc
        if ctype == b"IHDR":
            if len(chunk) != 13:
                raise ValueError("invalid PNG header")
            width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(">IIBBBBB", chunk)
            if compression or filtering or interlace:
                raise ValueError("unsupported PNG encoding")
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if width is None or height is None:
        raise ValueError("invalid PNG")
    if bit_depth != 8 or color_type not in (2, 6):
        raise ValueError("only 8-bit RGB/RGBA PNG supported in this channel")
    if width < 1 or height < 1 or width * height > MAX_WORKING[0] * MAX_WORKING[1] * 16:
        raise ValueError("decoded dimensions too large before downsample")
    bpp = 3 if color_type == 2 else 4
    stride = width * bpp
    expected = (stride + 1) * height
    inflater = zlib.decompressobj()
    try:
        raw = inflater.decompress(bytes(idat), expected + 1)
    except zlib.error as exc:
        raise ValueError("invalid PNG compressed stream") from exc
    if len(raw) != expected or not inflater.eof or inflater.unconsumed_tail or inflater.unused_data:
        raise ValueError("PNG decoded data does not match bounded dimensions")
    rows = []
    i = 0
    prev = bytearray(stride)
    for _y in range(height):
        filt = raw[i]
        i += 1
        row = bytearray(raw[i : i + stride])
        i += stride
        if filt == 0:
            pass
        elif filt == 1:
            for x in range(stride):
                left = row[x - bpp] if x >= bpp else 0
                row[x] = (row[x] + left) & 255
        elif filt == 2:
            for x in range(stride):
                row[x] = (row[x] + prev[x]) & 255
        elif filt == 3:
            for x in range(stride):
                left = row[x - bpp] if x >= bpp else 0
                row[x] = (row[x] + ((left + prev[x]) // 2)) & 255
        elif filt == 4:
            for x in range(stride):
                left = row[x - bpp] if x >= bpp else 0
                up = prev[x]
                up_left = prev[x - bpp] if x >= bpp else 0
                row[x] = (row[x] + _paeth(left, up, up_left)) & 255
        else:
            raise ValueError(f"unsupported PNG filter {filt}")
        prev = row
        pix = []
        for x in range(width):
            o = x * bpp
            pix.append((row[o], row[o + 1], row[o + 2]))
        rows.append(pix)
    return width, height, rows


def downsample(rgb: list[list[tuple[int, int, int]]], tw: int, th: int) -> list[list[tuple[int, int, int]]]:
    h = len(rgb)
    w = len(rgb[0]) if h else 0
    out = []
    for y in range(th):
        sy = min(h - 1, int(y * h / th))
        row = []
        for x in range(tw):
            sx = min(w - 1, int(x * w / tw))
            row.append(rgb[sy][sx])
        out.append(row)
    return out


def grayscale(rgb) -> list[list[int]]:
    return [[(r + g + b) // 3 for r, g, b in row] for row in rgb]


def intensity_gradients(gray) -> tuple[list[list[int]], list[list[int]]]:
    h, w = len(gray), len(gray[0])
    gx = [[0] * w for _ in range(h)]
    gy = [[0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w - 1):
            gx[y][x] = gray[y][x + 1] - gray[y][x]
    for y in range(h - 1):
        for x in range(w):
            gy[y][x] = gray[y + 1][x] - gray[y][x]
    return gx, gy


def region_features(frame_gray, background: int = 0) -> list[dict[str, Any]]:
    groups = extract_groups(frame_gray, background=background)
    feats = []
    for g in groups:
        xs = [c[0] for c in g["cells"]]
        ys = [c[1] for c in g["cells"]]
        w = max(xs) - min(xs) + 1
        h = max(ys) - min(ys) + 1
        area = len(g["cells"])
        feats.append(
            {
                "width": w,
                "height": h,
                "area": area,
                "aspect_ratio": w / max(h, 1),
                "centroid": (sum(xs) / area, sum(ys) / area),
                "signature": g["signature"],
                "min_x": g["min_x"],
                "min_y": g["min_y"],
            }
        )
    return feats


def ingest_png(path: str | Path, working: tuple[int, int] = MAX_WORKING) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("file too large")
    w, h, rgb = decode_png_rgba(path)
    work = downsample(rgb, working[0], working[1])
    gray = grayscale(work)
    gx, gy = intensity_gradients(gray)
    # Connected regions on thresholded gray
    binary = [[0 if v < 16 else 1 for v in row] for row in gray]
    feats = region_features(binary, background=0)
    return {
        "source": str(path),
        "original_size": (w, h),
        "working_size": working,
        "preprocessing": "downsample+gray+gradients+connected_components",
        "supplied_not_learned": True,
        "mean_rgb": (
            sum(p[0] for row in work for p in row) / (working[0] * working[1]),
            sum(p[1] for row in work for p in row) / (working[0] * working[1]),
            sum(p[2] for row in work for p in row) / (working[0] * working[1]),
        ),
        "region_features": feats,
        "gray": gray,
    }
