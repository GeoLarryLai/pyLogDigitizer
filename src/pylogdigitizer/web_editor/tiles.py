# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""tiles: Deep Zoom (DZI) pyramid of a working sheet image, built lazily with a byte-capped LRU tile cache."""
from __future__ import annotations
from collections import OrderedDict
import io, math
import numpy as np

DEFAULT_TILE_CACHE_BYTES = 64 * 1024 * 1024   # 64 MiB per pyramid


class TilePyramid:
    """DZI tiles from a bool ink image (True = ink) or uint8 gray/RGB image. Levels are built on demand
    by 2x area-averaging the next finer level (thin ink stays visible as gray). Full-resolution bool
    scans are sliced directly on demand instead of pinning a full-size uint8 copy in RAM."""

    def __init__(self, image: np.ndarray, tile_size: int = 512, max_cache_bytes: int = DEFAULT_TILE_CACHE_BYTES):
        self.tile = tile_size
        self.h, self.w = image.shape[:2]
        self.max_level = int(math.ceil(math.log2(max(self.h, self.w, 1))))
        self._full = image
        self._levels: dict[int, np.ndarray] = {}
        self._cache: OrderedDict[tuple, bytes] = OrderedDict()
        self._cache_bytes: int = 0
        self.max_cache_bytes: int = max(1, int(max_cache_bytes))

    def dzi_xml(self) -> str:
        return ('<?xml version="1.0" encoding="UTF-8"?>'
                f'<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" Format="png" Overlap="0" TileSize="{self.tile}">'
                f'<Size Width="{self.w}" Height="{self.h}"/></Image>')

    def _downsample_bool_half(self, im: np.ndarray) -> np.ndarray:
        """2x area-average a bool ink array into uint8 in row strips (never allocates a full-size uint8 copy)."""
        import cv2
        h, w = im.shape[:2]
        nh, nw = max(1, -(-h // 2)), max(1, -(-w // 2))
        out = np.empty((nh, nw), np.uint8)
        strip = 2048  # even number of rows
        for r0 in range(0, h, strip):
            r1 = min(h, r0 + strip)
            sub = np.where(im[r0:r1], np.uint8(0), np.uint8(255))
            o0, o1 = r0 // 2, min(nh, -(-r1 // 2))
            out[o0:o1] = cv2.resize(sub, (nw, o1 - o0), interpolation=cv2.INTER_AREA)
        return out

    def level(self, lv: int) -> np.ndarray:
        if lv in self._levels:
            return self._levels[lv]
        if lv >= self.max_level:
            im = self._full
            if im.dtype == bool:
                return np.where(im, np.uint8(0), np.uint8(255))
            self._levels[lv] = im
            return im
        if lv == self.max_level - 1 and self._full.dtype == bool:
            img = self._downsample_bool_half(self._full)
            self._levels[lv] = img
            return img
        import cv2
        up = self.level(lv + 1)
        img = cv2.resize(up, (max(1, -(-up.shape[1] // 2)), max(1, -(-up.shape[0] // 2))), interpolation=cv2.INTER_AREA)
        self._levels[lv] = img
        return img

    def tile_png(self, lv: int, col: int, row: int) -> bytes:
        key = (lv, col, row)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        from PIL import Image
        eff_lv = min(lv, self.max_level)
        r0, r1 = row * self.tile, (row + 1) * self.tile
        c0, c1 = col * self.tile, (col + 1) * self.tile
        if eff_lv >= self.max_level and self._full.dtype == bool:
            sub = self._full[r0:r1, c0:c1]
            if sub.size == 0:
                raise KeyError(key)
            t = np.where(sub, np.uint8(0), np.uint8(255))
        else:
            img = self.level(eff_lv)
            t = img[r0:r1, c0:c1]
            if t.size == 0:
                raise KeyError(key)
        b = io.BytesIO(); Image.fromarray(t).save(b, "PNG", compress_level=1); data = b.getvalue()
        n = len(data)
        while self._cache and self._cache_bytes + n > self.max_cache_bytes:
            _, old = self._cache.popitem(last=False)
            self._cache_bytes -= len(old)
        if n <= self.max_cache_bytes:
            self._cache[key] = data
            self._cache_bytes += n
        return data

    def clear(self) -> None:
        """Drop all cached levels and PNG tiles to release memory."""
        self._levels.clear()
        self._cache.clear()
        self._cache_bytes = 0
