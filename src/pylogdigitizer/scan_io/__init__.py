# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""scan_io: Load raster/PDF scans of well logs (TIFF via Pillow), tiling and downsampling for viewers.

The pixel sizes used by the layout, depth, tracing and line-style steps were tuned on 300 dpi scans and
hold from 200 to 400 dpi (NATIVE_DPI; the public examples are 300 and 200 dpi). A scan in that band is
read as it is. A scan outside it (from the file's dpi tag, or the page size of a scanned PDF) is
resampled to the 300 dpi working frame when it is loaded. Missing or implausible tags (none, the 72 or
96 screen defaults, or outside 100-1200 dpi) count as unknown: the scan is read as it is and a short
note says 300 dpi was assumed (scan_resolution; set_scan_dpi sets the resolution by hand).
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import logging
import math
import numpy as np

WORK_DPI = 300.0              # working frame for scans outside NATIVE_DPI
NATIVE_DPI = (200.0, 400.0)   # read as they are: the pixel sizes hold in this band
DPI_RANGE = (100.0, 1200.0)   # plausible scan resolutions
SCREEN_DPI = (72.0, 96.0)     # screen defaults written by many programs: not a scan resolution
_log = logging.getLogger("pylogdigitizer")
_DPI_SET: dict = {}
_RES_CACHE: dict = {}
_NOTED: set = set()

@dataclass
class Scan:
    """A loaded log scan: grayscale uint8 array (0=black ink, 255=paper) plus metadata."""
    path: Path
    image: np.ndarray
    dpi: tuple[float, float] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape[:2]

def _pil_open(path: Path):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    return Image.open(path)

def set_scan_dpi(path: str | Path, dpi: float | None) -> None:
    """Set the scan resolution of a file by hand (None clears it), e.g. for a file without a dpi tag."""
    k = str(Path(path).resolve())
    if dpi is None:
        _DPI_SET.pop(k, None)
    else:
        if not DPI_RANGE[0] <= float(dpi) <= DPI_RANGE[1]:
            raise ValueError(f"scan resolution must be {DPI_RANGE[0]:.0f}-{DPI_RANGE[1]:.0f} dpi, got {dpi}")
        _DPI_SET[k] = float(dpi)
    _RES_CACHE.clear()


def _pdf_page_dpi(path: Path, page: int = 0):
    """Resolution of the scan inside a raster PDF page: image pixels over the page size in inches."""
    from pypdf import PdfReader
    pg = PdfReader(str(path)).pages[page]
    imgs = [i.image for i in pg.images]
    if not imgs:
        return None
    w, h = max(imgs, key=lambda m: m.size[0] * m.size[1]).size
    pw, ph = float(pg.mediabox.width) / 72.0, float(pg.mediabox.height) / 72.0
    if (w > h) != (pw > ph):
        pw, ph = ph, pw
    return (w / pw, h / ph) if pw > 0 and ph > 0 else None


def _plausible(d):
    d = float(d)
    if not math.isfinite(d) or round(d) in SCREEN_DPI or not DPI_RANGE[0] <= d <= DPI_RANGE[1]:
        return None
    return WORK_DPI if abs(d - WORK_DPI) <= 0.01 * WORK_DPI else float(round(d))


def _is_screen(raw) -> bool:
    try:
        return round(float(raw[0])) in SCREEN_DPI
    except (TypeError, ValueError, IndexError):
        return False


def scan_resolution(path: str | Path) -> dict:
    """Scan resolution of an image or scanned-PDF file and how it was found (the image is not decoded).

    Returns dict(dpi=(x, y) used, scale=(x, y) applied on load (1 inside NATIVE_DPI, else to 300 dpi), source='set by hand' |
    'file' | 'PDF page size' | 'assumed', file_dpi=raw value or None, note='' or a short note when
    300 dpi had to be assumed)."""
    path = Path(path)
    try:
        st = path.stat(); key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        key = (str(path), 0, 0)
    if key in _RES_CACHE:
        return dict(_RES_CACHE[key])
    raw, source = None, "file"
    if key[0] in _DPI_SET:
        raw, source = (_DPI_SET[key[0]],) * 2, "set by hand"
    elif path.suffix.lower() == ".pdf":
        try:
            raw, source = _pdf_page_dpi(path), "PDF page size"
        except Exception:
            raw = None
    else:
        try:
            raw = _pil_open(path).info.get("dpi")
        except Exception:
            raw = None
        try:                               # Pillow reports 1 dpi for a TIFF without a resolution tag
            raw = None if raw and max(float(x) for x in raw) <= 1 else raw
        except (TypeError, ValueError):
            raw = None
    dpi, note = None, ""
    if raw:
        try:
            dx, dy = (_plausible(raw[0]), _plausible(raw[1])) if len(raw) > 1 else (_plausible(raw[0]),) * 2
        except (TypeError, ValueError, IndexError):
            dx = dy = None
        if dx and dy:
            if source == "PDF page size":     # one square resolution, only when width and height agree
                dpi = (_plausible((dx + dy) / 2),) * 2 if abs(dx - dy) <= 0.03 * max(dx, dy) else None
            else:
                dpi = (dx, dy)
    if dpi is None:
        try:
            shown = f" ({float(raw[0]):.0f} dpi)" if raw else ""
        except (TypeError, ValueError, IndexError):
            shown = ""
        why = ("no scan resolution in the file" if not raw else
               f"the file's resolution{shown} looks like a screen default" if _is_screen(raw) else
               f"the file's resolution{shown} is not a usual scan resolution")
        note = f"Scan resolution unknown ({why}); assumed {WORK_DPI:.0f} dpi."
        dpi, source = (WORK_DPI, WORK_DPI), "assumed"
        if key[0] not in _NOTED:
            _NOTED.add(key[0])
            _log.warning("%s: %s", path.name, note)
    try:
        fd = tuple(float(x) for x in raw) if raw else None
    except (TypeError, ValueError):
        fd = None
    native = all(NATIVE_DPI[0] <= d <= NATIVE_DPI[1] for d in dpi)
    out = dict(dpi=dpi, scale=(1.0, 1.0) if native else (WORK_DPI / dpi[0], WORK_DPI / dpi[1]), source=source,
               file_dpi=fd, note=note)
    _RES_CACHE[key] = out
    return dict(out)


def _scale(path: Path):
    return scan_resolution(path)["scale"]


def copy_dpi(path: str | Path) -> dict:
    """Pillow save keywords for a copy made from pixels loaded with this module: the resolution of those
    pixels when it is known, else the file's own tag, so the copy is never resampled twice."""
    r = scan_resolution(path)
    if r["source"] != "assumed":
        return {"dpi": (WORK_DPI, WORK_DPI) if r["scale"] != (1.0, 1.0) else r["dpi"]}
    return {"dpi": r["file_dpi"]} if r["file_dpi"] else {}


def _working(im, crop, sx: float, sy: float, mode: str):
    """The image resampled to the working frame (crop in working pixels) as a mode image. Done in row
    strips, so a large 1-bit sheet never gets a full-size 8-bit copy."""
    from PIL import Image
    W0, H0 = im.size
    W, H = max(1, round(W0 * sx)), max(1, round(H0 * sy))
    l, t, r, b = (int(v) for v in (crop if crop is not None else (0, 0, W, H)))
    out = Image.new(mode, (max(0, r - l), max(0, b - t)), 255 if mode == "L" else (255, 255, 255))
    l2, t2, r2, b2 = max(l, 0), max(t, 0), min(r, W), min(b, H)
    if r2 <= l2 or b2 <= t2:
        return out
    filt = Image.BOX if sx <= 1 and sy <= 1 else Image.NEAREST    # upsampling: no blended colours or grey edges
    for y in range(t2, b2, 4096):
        y1 = min(y + 4096, b2)
        bx = (l2 / sx, y / sy, min(r2 / sx, W0), min(y1 / sy, H0))
        cx0, cy0 = max(0, int(bx[0]) - 2), max(0, int(bx[1]) - 2)
        cx1, cy1 = min(W0, math.ceil(bx[2]) + 2), min(H0, math.ceil(bx[3]) + 2)
        piece = im.crop((cx0, cy0, cx1, cy1)).convert(mode)
        piece = piece.resize((r2 - l2, y1 - y), filt, box=(bx[0] - cx0, bx[1] - cy0, bx[2] - cx0, bx[3] - cy0))
        out.paste(piece, (l2 - l, y - t))
    return out


def read_info(path: str | Path) -> dict:
    """Return width, height (in the 300 dpi working frame), mode and dpi without decoding all pixels.
    dpi is the file's own tag; scan_dpi the resolution used (see scan_resolution)."""
    path = Path(path)
    res = scan_resolution(path)
    sx, sy = res["scale"]
    if path.suffix.lower() == ".pdf":
        rgb = pdf_embedded_image(path)
        w, h, mode, dpi = int(rgb.shape[1]), int(rgb.shape[0]), "RGB", None
    else:
        im = _pil_open(path)
        w, h, mode, dpi = im.size[0], im.size[1], im.mode, im.info.get("dpi")
    if (sx, sy) != (1.0, 1.0):
        w, h = max(1, round(w * sx)), max(1, round(h * sy))
    return {"width": w, "height": h, "mode": mode, "dpi": dpi, "scan_dpi": res["dpi"][0], "resolution_note": res["note"]}

def load_scan(path: str | Path, crop: tuple[int, int, int, int] | None = None) -> Scan:
    """Load a scan (optionally a crop box left, top, right, bottom) as grayscale uint8."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        rgb = load_rgb(path, crop)
        from PIL import Image as _Im
        arr = np.asarray(_Im.fromarray(rgb).convert("L"), dtype=np.uint8)
        return Scan(path=path, image=arr, dpi=None)
    im = _pil_open(path)
    dpi = im.info.get("dpi")
    sx, sy = _scale(path)
    if (sx, sy) != (1.0, 1.0):
        return Scan(path=path, image=np.asarray(_working(im, crop, sx, sy, "L"), dtype=np.uint8), dpi=(WORK_DPI, WORK_DPI))
    if crop is not None:
        im = im.crop(crop)
    arr = np.asarray(im.convert("L"), dtype=np.uint8)
    return Scan(path=path, image=arr, dpi=tuple(dpi) if dpi else None)

def load_ink(path: str | Path, crop: tuple[int, int, int, int] | None = None, threshold: int = 128) -> np.ndarray:
    """Load a scan (or crop box left, top, right, bottom) as a boolean ink mask (True = dark).
    Bilevel TIFFs are read without a uint8 copy, so large scans stay memory-friendly."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        rgb = load_rgb(path, crop)
        from PIL import Image as _Im
        return np.asarray(_Im.fromarray(rgb).convert("L"), dtype=np.uint8) < threshold
    im = _pil_open(path)
    sx, sy = _scale(path)
    if (sx, sy) != (1.0, 1.0):
        return np.asarray(_working(im, crop, sx, sy, "L"), dtype=np.uint8) < threshold
    if crop is not None:
        im = im.crop(crop)
    if im.mode == "1":
        return ~np.asarray(im, dtype=bool)
    return np.asarray(im.convert("L"), dtype=np.uint8) < threshold

def downsample(scan: Scan, factor: int) -> np.ndarray:
    """Block-mean downsample by an integer factor (preview / overview images)."""
    h, w = scan.shape
    a = scan.image[: h - h % factor, : w - w % factor].astype(np.float32)
    return a.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3)).astype(np.uint8)

def save_png(array: np.ndarray, out: str | Path) -> Path:
    """Write an array to PNG (for previews)."""
    from PIL import Image
    Image.fromarray(array).save(out)
    return Path(out)

def to_dzi(path: str | Path, out_dir: str | Path, tile_size: int = 512) -> Path:
    """Write a Deep Zoom (DZI) tile pyramid for OpenSeadragon."""
    raise NotImplementedError


def load_rgb(path: str | Path, crop: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Load a scan (TIFF / JPEG / PNG, or a raster PDF page) as an RGB uint8 array (300 dpi working frame)."""
    path = Path(path)
    sx, sy = _scale(path)
    if path.suffix.lower() == ".pdf":
        rgb = pdf_embedded_image(path)
        if (sx, sy) != (1.0, 1.0):
            from PIL import Image as _Im
            return np.asarray(_working(_Im.fromarray(rgb), crop, sx, sy, "RGB"), dtype=np.uint8)
    else:
        im = _pil_open(path)
        if (sx, sy) != (1.0, 1.0):
            return np.asarray(_working(im, crop, sx, sy, "RGB"), dtype=np.uint8)
        if crop is not None:
            im = im.crop(crop)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return rgb
    if crop is not None:
        l, u, r, b = crop
        rgb = rgb[u:b, l:r]
    return rgb


def pdf_embedded_image(pdf_path, page: int = 0) -> np.ndarray:
    """The scan stored inside a raster PDF page, as an RGB array (lossless, native resolution).

    Vector (digital-print) PDFs have no embedded image — use
    :func:`pylogdigitizer.pdf_vector.digitize_pdf` for those.
    """
    from pypdf import PdfReader
    pg = PdfReader(str(pdf_path)).pages[page]
    imgs = [i.image for i in pg.images]
    if not imgs:
        raise ValueError(f"{Path(pdf_path).name} page {page}: no embedded image. This looks like a "
                         "vector (digital) PDF — use pylogdigitizer.pdf_vector.digitize_pdf for it instead.")
    im = max(imgs, key=lambda m: m.size[0] * m.size[1])
    return np.asarray(im.convert("RGB"))


def is_color_scan(path: str | Path) -> bool:
    """True when ``path`` decodes to a chromatic RGB image (not a 1-bit / gray scan)."""
    from pylogdigitizer.scan_color import is_color_rgb
    path = Path(path)
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return is_color_rgb(load_rgb(path))
    if path.suffix.lower() == ".pdf":
        try:
            return is_color_rgb(pdf_embedded_image(path))
        except ValueError:
            return False
    im = _pil_open(path)
    if im.mode in ("1", "L", "LA", "I;16"):
        return False
    if im.mode == "P":
        pal = im.getpalette() or []
        used = np.unique(np.asarray(im)[::8, ::8])
        for i in used:
            i = int(i)
            if i * 3 + 2 >= len(pal):
                continue
            c = (pal[i * 3], pal[i * 3 + 1], pal[i * 3 + 2])
            if max(c) - min(c) >= 18 and min(c) < 200:
                return True
        return False
    return is_color_rgb(np.asarray(im.convert("RGB")))

