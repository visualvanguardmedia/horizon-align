#!/usr/bin/env python3
"""
horizon_align.py — Magic Horizon Align for DaVinci Resolve (Photo + Color pages).

Self-contained pure-Python core; optional OpenCV backend; works inside Resolve's
embedded Python AND standalone on system Python. Dry-run by default. Non-destructive
RotationAngle. See docs/horizon_align.md.
"""
import base64
import json
import os
import platform
import math
import struct
import sys
import zlib

__version__ = "1.1.0"

__all__ = [
    # image core
    "ImageDecodeError", "decode_png", "to_grayscale", "resize_gray", "sobel",
    # horizon detection
    "HorizonResult", "detect_horizon_pure", "detect_horizon_opencv", "detect_horizon_lsd", "detect_horizon",
    "cv2_available", "compare_backends", "compare_backends_on",
    # comparison
    "run_comparison", "format_comparison",
    # rotation math
    "CORRECTION_SIGN", "COLOR_CORRECTION_SIGN", "PHOTO_CORRECTION_SIGN",
    "EXPORT_INCLUDES_TRANSFORMS", "clamp_rotation", "correction_for", "compute_fill_zoom",
    "decode_export_frame",
    # Resolve glue
    "get_resolve", "current_page", "restore_page", "read_rotation", "set_rotation", "set_zoom",
    "export_frame_b64", "enumerate_targets", "align_item", "main",
]

# ----------------------------------------------------------------------------
# Image decoding
# ----------------------------------------------------------------------------

class ImageDecodeError(Exception):
    """Raised when an image cannot be decoded."""


_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _paeth(a, b, c):
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _reconstruct(scanlines, stride, bpp):
    """scanlines: list of (filter_type, bytes). Returns list of reconstructed rows."""
    rows = []
    prev = bytearray(stride)
    for ftype, enc in scanlines:
        out = bytearray(stride)
        for i in range(stride):
            a = out[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            x = enc[i]
            if ftype == 0:
                v = x
            elif ftype == 1:
                v = x + a
            elif ftype == 2:
                v = x + b
            elif ftype == 3:
                v = x + ((a + b) >> 1)
            elif ftype == 4:
                v = x + _paeth(a, b, c)
            else:
                raise ImageDecodeError("unknown PNG filter %d" % ftype)
            out[i] = v & 0xff
        rows.append(bytes(out))
        prev = out
    return rows


def _unpack_samples(row, width, nch, bit_depth, palette, out_ch):
    """Unpack one reconstructed scanline into `width * out_ch` 8-bit values."""
    total = width * nch
    is_palette = palette is not None
    if bit_depth == 8:
        vals = list(row[:total])
    elif bit_depth == 16:
        vals = [row[2 * i] for i in range(total)]  # high byte
    elif bit_depth in (1, 2, 4):
        mask = (1 << bit_depth) - 1
        scale = 255 // mask
        vals = []
        bitpos = 0
        for _ in range(total):
            byte = row[bitpos >> 3]
            shift = 8 - bit_depth - (bitpos & 7)
            v = (byte >> shift) & mask
            # grayscale scaling to 0..255; palette indices are NOT scaled
            vals.append(v if is_palette else v * scale)
            bitpos += bit_depth
    else:
        raise ImageDecodeError("unsupported PNG bit depth %d" % bit_depth)

    if is_palette:
        out = []
        ncol = len(palette) // 3
        for idx in vals:
            base = idx * 3
            if idx < 0 or idx >= ncol:
                out += [0, 0, 0]
            else:
                out += [palette[base], palette[base + 1], palette[base + 2]]
        return out
    return vals


def decode_png(data):
    """Decode a PNG to (width, height, channels, pixels:bytearray 8-bit).

    channels: 1=gray, 2=gray+alpha, 3=RGB, 4=RGBA. Palette -> 3. 16-bit -> high byte.
    Non-interlaced only. Raises ImageDecodeError.
    """
    if isinstance(data, str):
        raise ImageDecodeError("decode_png expects bytes, got str")
    if data[:8] != _PNG_SIG:
        raise ImageDecodeError("not a PNG (bad signature)")
    pos = 8
    n = len(data)
    width = height = bit_depth = color_type = None
    interlace = 0
    idat = bytearray()
    palette = None
    while pos + 8 <= n:
        try:
            (length,) = struct.unpack(">I", data[pos:pos + 4])
        except struct.error as e:
            raise ImageDecodeError("truncated chunk length: %s" % e)
        ctype = data[pos + 4:pos + 8]
        cstart = pos + 8
        cend = cstart + length
        if cend + 4 > n:
            raise ImageDecodeError("truncated chunk data")
        chunk = data[cstart:cend]
        try:
            (crc_read,) = struct.unpack(">I", data[cend:cend + 4])
        except struct.error as e:
            raise ImageDecodeError("truncated chunk CRC: %s" % e)
        if (zlib.crc32(ctype + chunk) & 0xffffffff) != crc_read:
            raise ImageDecodeError("CRC mismatch in chunk %r" % ctype)
        pos = cend + 4
        if ctype == b"IHDR":
            if length != 13:
                raise ImageDecodeError("bad IHDR length %d" % length)
            try:
                (width, height, bit_depth, color_type, _comp, _filt, interlace) = struct.unpack(">IIBBBBB", chunk)
            except struct.error as e:
                raise ImageDecodeError("malformed IHDR: %s" % e)
        elif ctype == b"PLTE":
            palette = bytes(chunk)
        elif ctype == b"IDAT":
            idat += chunk
        elif ctype == b"IEND":
            break
    if width is None or height is None:
        raise ImageDecodeError("missing IHDR")
    if width <= 0 or height <= 0:
        raise ImageDecodeError("invalid dimensions")
    if color_type not in _PNG_CHANNELS:
        raise ImageDecodeError("unsupported PNG color type %r" % color_type)
    if interlace != 0:
        raise ImageDecodeError("interlaced PNG not supported")
    # validate bit depth per color type
    _valid_bd = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
    if bit_depth not in _valid_bd[color_type]:
        raise ImageDecodeError("invalid bit depth %d for color type %d" % (bit_depth, color_type))
    nch = _PNG_CHANNELS[color_type]
    palette = palette if color_type == 3 else None
    out_ch = 3 if color_type == 3 else nch

    if bit_depth in (1, 2, 4):
        stride = (width * nch * bit_depth + 7) // 8
    else:
        stride = width * nch * (bit_depth // 8)
    bpp = max(1, (nch * bit_depth + 7) // 8)

    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error as e:
        raise ImageDecodeError("zlib decompress failed: %s" % e)

    scanlines = []
    p = 0
    for _y in range(height):
        if p + 1 + stride > len(raw):
            raise ImageDecodeError("truncated image data")
        ftype = raw[p]
        enc = raw[p + 1:p + 1 + stride]
        scanlines.append((ftype, enc))
        p += 1 + stride

    try:
        rows = _reconstruct(scanlines, stride, bpp)
    except ImageDecodeError:
        raise
    except Exception as e:
        raise ImageDecodeError("reconstruct failed: %s" % e)

    pixels = bytearray()
    for row in rows:
        pixels += bytes(_unpack_samples(row, width, nch, bit_depth, palette, out_ch))
    return width, height, out_ch, pixels


# ----------------------------------------------------------------------------
# Grayscale + resampling
# ----------------------------------------------------------------------------

def to_grayscale(w, h, ch, pixels):
    """Return h x w list-of-lists float luma (Rec.601). ch:1,2,3,4."""
    gray = [[0.0] * w for _ in range(h)]
    for y in range(h):
        rowbase = y * w * ch
        grow = gray[y]
        for x in range(w):
            i = rowbase + x * ch
            if ch == 1 or ch == 2:
                v = pixels[i]
            else:
                r = pixels[i]; g = pixels[i + 1]; b = pixels[i + 2]
                v = 0.299 * r + 0.587 * g + 0.114 * b
            grow[x] = float(v)
    return gray


def resize_gray(src, sw, sh, dw, dh):
    """Area-average downscale / bilinear upscale. src: sh x sw floats."""
    if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
        raise ValueError("invalid dimensions")
    out = [[0.0] * dw for _ in range(dh)]
    if dw <= sw and dh <= sh:
        # box average
        xscale = sw / dw
        yscale = sh / dh
        for oy in range(dh):
            y0 = int(oy * yscale)
            y1 = max(y0 + 1, int((oy + 1) * yscale))
            y1 = min(y1, sh)
            for ox in range(dw):
                x0 = int(ox * xscale)
                x1 = max(x0 + 1, int((ox + 1) * xscale))
                x1 = min(x1, sw)
                acc = 0.0
                cnt = 0
                for yy in range(y0, y1):
                    srow = src[yy]
                    for xx in range(x0, x1):
                        acc += srow[xx]
                        cnt += 1
                out[oy][ox] = acc / cnt if cnt else 0.0
        return out
    # bilinear upscale / general
    for oy in range(dh):
        fy = (oy + 0.5) * sh / dh - 0.5
        y0 = int(math.floor(fy))
        ty = fy - y0
        y0c = min(max(y0, 0), sh - 1)
        y1c = min(max(y0 + 1, 0), sh - 1)
        for ox in range(dw):
            fx = (ox + 0.5) * sw / dw - 0.5
            x0 = int(math.floor(fx))
            tx = fx - x0
            x0c = min(max(x0, 0), sw - 1)
            x1c = min(max(x0 + 1, 0), sw - 1)
            v00 = src[y0c][x0c]; v01 = src[y0c][x1c]
            v10 = src[y1c][x0c]; v11 = src[y1c][x1c]
            top = v00 + (v01 - v00) * tx
            bot = v10 + (v11 - v10) * tx
            out[oy][ox] = top + (bot - top) * ty
    return out


# ----------------------------------------------------------------------------
# Edge detection
# ----------------------------------------------------------------------------

def sobel(gray, w, h):
    """Sobel. Returns (mag, gx, gy), each h x w floats. Border=0."""
    mag = [[0.0] * w for _ in range(h)]
    gx = [[0.0] * w for _ in range(h)]
    gy = [[0.0] * w for _ in range(h)]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            tl = gray[y - 1][x - 1]; tc = gray[y - 1][x]; tr = gray[y - 1][x + 1]
            ml = gray[y][x - 1];                      mr = gray[y][x + 1]
            bl = gray[y + 1][x - 1]; bc = gray[y + 1][x]; br = gray[y + 1][x + 1]
            sx = (tr + 2 * mr + br) - (tl + 2 * ml + bl)
            sy = (bl + 2 * bc + br) - (tl + 2 * tc + tr)
            gx[y][x] = sx
            gy[y][x] = sy
            mag[y][x] = math.hypot(sx, sy)
    return mag, gx, gy


# ----------------------------------------------------------------------------
# Horizon detection (pure-Python restricted Hough)
# ----------------------------------------------------------------------------

class HorizonResult:
    __slots__ = ("angle_deg", "confidence", "tilt_h", "tilt_v", "n_edges", "correction_deg", "backend_used")

    def __init__(self, angle_deg=0.0, confidence=0.0, tilt_h=0.0, tilt_v=0.0,
                 n_edges=0, correction_deg=0.0, backend_used=""):
        self.angle_deg = float(angle_deg)
        self.confidence = float(confidence)
        self.tilt_h = float(tilt_h)
        self.tilt_v = float(tilt_v)
        self.n_edges = int(n_edges)
        self.correction_deg = float(correction_deg)
        self.backend_used = backend_used

    def __repr__(self):
        return ("HorizonResult(angle=%.3f, conf=%.3f, tilt_h=%.3f, tilt_v=%.3f, "
                "n_edges=%d, correction=%.3f)" % (
                    self.angle_deg, self.confidence, self.tilt_h, self.tilt_v,
                    self.n_edges, self.correction_deg))


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _frange(a, b, step):
    n = int(math.floor((b - a) / step + 1e-9)) + 1
    return [a + i * step for i in range(max(0, n))]


def _hough_peak(edges, thetas, rhomax, rhobin=1.0):
    """Restricted Hough. edges: list[(x,y,w)]. Returns (theta_peak, best, n_edges, concentration)."""
    if not edges or not thetas:
        return 0.0, 0.0, len(edges), 0.0
    nrho = int(2 * rhomax / rhobin) + 1
    nt = len(thetas)
    acc = [[0.0] * nrho for _ in range(nt)]      # weighted, for peak finding
    acc_c = [[0] * nrho for _ in range(nt)]      # unweighted counts, for concentration
    cos = [math.cos(math.radians(t)) for t in thetas]
    sin = [math.sin(math.radians(t)) for t in thetas]
    for (x, y, wt) in edges:
        for ti in range(nt):
            rho = x * cos[ti] + y * sin[ti]
            bi = int(round((rho + rhomax) / rhobin))
            if 0 <= bi < nrho:
                acc[ti][bi] += wt
                acc_c[ti][bi] += 1
    best = -1.0
    bti = 0
    bbi = 0
    for ti in range(nt):
        row = acc[ti]
        for bi in range(nrho):
            v = row[bi]
            if v > best:
                best = v
                bti = ti
                bbi = bi
    # parabolic sub-bin interpolation on theta
    theta_peak = thetas[bti]
    if 0 < bti < nt - 1:
        # interpolate across theta using same rho bin
        y0 = acc[bti - 1][bbi]
        y1 = acc[bti][bbi]
        y2 = acc[bti + 1][bbi]
        denom = (y0 - 2 * y1 + y2)
        if denom != 0:
            off = 0.5 * (y0 - y2) / denom
            off = _clamp(off, -1.0, 1.0)
            step = (thetas[1] - thetas[0]) if nt > 1 else 0.0
            theta_peak = thetas[bti] + off * step
    n_edges = len(edges)
    peak_count = acc_c[bti][bbi]
    concentration = peak_count / n_edges if n_edges else 0.0
    return theta_peak, best, n_edges, concentration


def _gray_bg_dilated(small, dw, dh, thresh=12, radius=2):
    """Dilated mask of dark (<=thresh) pixels connected to the frame border.

    Pure-Python counterpart of the LSD backend's border exclusion: Resolve
    exports of rotated photos include pure-black corners, and the photo
    border along them is a long straight edge at exactly the applied
    rotation -- unmasked, the Hough peak simply measures that border.
    Returns dh x dw list-of-lists of bool.
    """
    dark = [[small[y][x] <= thresh for x in range(dw)] for y in range(dh)]
    bg = [[False] * dw for _ in range(dh)]
    stack = []
    for x in range(dw):
        for y in (0, dh - 1):
            if dark[y][x] and not bg[y][x]:
                bg[y][x] = True
                stack.append((x, y))
    for y in range(dh):
        for x in (0, dw - 1):
            if dark[y][x] and not bg[y][x]:
                bg[y][x] = True
                stack.append((x, y))
    while stack:
        x, y = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < dw and 0 <= ny < dh and dark[ny][nx] and not bg[ny][nx]:
                    bg[ny][nx] = True
                    stack.append((nx, ny))
    for _ in range(radius):
        dil = [row[:] for row in bg]
        for y in range(dh):
            for x in range(dw):
                if bg[y][x]:
                    continue
                hit = False
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < dw and 0 <= ny < dh and bg[ny][nx]:
                            hit = True
                            break
                    if hit:
                        break
                dil[y][x] = hit
        bg = dil
    return bg


def detect_horizon_pure(gray, w, h, max_tilt=20.0, max_dim=256,
                        edge_thresh=None, step=0.2):
    """Pure-Python horizon tilt detector.

    gray: h x w floats (or ints). Returns HorizonResult.
    angle_deg = measured tilt of dominant near-horizontal/vertical line (deg),
    confidence in [0,1], correction_deg = measured angle (provisional; sign reconciled by correction_for).

    Edges on the black export background / frame ring are excluded (see
    _gray_bg_dilated). NOTE: confidence is a Hough-concentration scale that
    reads very low (~0.02-0.05) on busy real photos, so at the default
    conf_min=0.15 this backend safely skips most real frames -- it is the
    in-Resolve (no OpenCV) fallback, not the batch path. Use --backend lsd
    standalone for production batches.
    """
    if w <= 0 or h <= 0:
        return HorizonResult()
    # downscale for speed
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        dw = max(8, int(round(w * scale)))
        dh = max(8, int(round(h * scale)))
        small = resize_gray(gray, w, h, dw, dh)
    else:
        small = gray
        dw, dh = w, h

    # Exclude black-background border + a frame ring: both are long straight
    # edges at exactly 0deg / the applied rotation, not scene tilt (see
    # _gray_bg_dilated). Without this the Hough peak measures the border.
    dil_bg = _gray_bg_dilated(small, dw, dh)
    mag, gx, gy = sobel(small, dw, dh)
    # adaptive edge threshold
    maxmag = 0.0
    for y in range(2, dh - 2):
        row = mag[y]
        drow = dil_bg[y]
        for x in range(2, dw - 2):
            if drow[x]:
                continue
            if row[x] > maxmag:
                maxmag = row[x]
    if maxmag <= 1e-6:
        return HorizonResult()  # blank / no edges
    thresh = edge_thresh if edge_thresh is not None else max(8.0, 0.1 * maxmag)

    edges = []
    for y in range(2, dh - 2):
        mrow = mag[y]
        drow = dil_bg[y]
        for x in range(2, dw - 2):
            if drow[x]:
                continue
            m = mrow[x]
            if m >= thresh:
                edges.append((float(x), float(y), m))
    n_edges = len(edges)
    if n_edges < 4:
        return HorizonResult(n_edges=n_edges)

    rhomax = math.hypot(dw, dh)

    # horizontal pass: theta ~ 90 deg (horizontal lines), tilt = theta_peak - 90
    ths_h = _frange(90.0 - max_tilt, 90.0 + max_tilt, step)
    th_peak_h, best_h, _, conc_h = _hough_peak(edges, ths_h, rhomax)
    tilt_h = th_peak_h - 90.0

    # vertical pass: theta ~ 0 deg (vertical lines); vertical tilt = theta_peak
    ths_v = _frange(-max_tilt, max_tilt, step)
    th_peak_v, best_v, _, conc_v = _hough_peak(edges, ths_v, rhomax)
    # map vertical theta into signed tilt; symmetric, pick smaller |.|
    tilt_v = th_peak_v

    # choose evidence
    if best_h >= best_v:
        angle = tilt_h
        conc = conc_h
    else:
        angle = tilt_v
        conc = conc_v

    # confidence: concentration scaled; blank->0; noise->small; clean line->high
    confidence = _clamp(conc * 2.0, 0.0, 1.0)
    # penalize when |angle| pinned at search boundary (likely no real peak in range)
    if abs(angle) >= max_tilt - 1e-6:
        confidence *= 0.5

    return HorizonResult(
        angle_deg=angle,
        confidence=confidence,
        tilt_h=tilt_h,
        tilt_v=tilt_v,
        n_edges=n_edges,
        correction_deg=angle,
    )


# ----------------------------------------------------------------------------
# Optional OpenCV backend
# ----------------------------------------------------------------------------

def cv2_available():
    try:
        import cv2  # noqa
        import numpy  # noqa
        return True
    except Exception:
        return False


def _to_u8_array(gray, w, h):
    import numpy as np
    if hasattr(gray, "dtype") and hasattr(gray, "shape"):
        arr = np.asarray(gray, dtype=np.float32)
    else:
        arr = np.array([[float(v) for v in row] for row in gray], dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.shape != (h, w):
        arr = np.array(arr, dtype=np.float32)
    mn = float(arr.min()); mx = float(arr.max())
    if mx - mn > 1e-6:
        # already 0..255 range likely; just clip
        pass
    return np.clip(arr, 0, 255).astype("uint8")


def detect_horizon_opencv(gray, w, h, max_tilt=20.0, max_dim=512):
    """OpenCV backend. Same HorizonResult contract as detect_horizon_pure."""
    import cv2
    import numpy as np

    arr = _to_u8_array(gray, w, h)
    # downscale
    if max(arr.shape) > max_dim:
        scale = max_dim / float(max(arr.shape))
        nw = max(8, int(round(arr.shape[1] * scale)))
        nh = max(8, int(round(arr.shape[0] * scale)))
        arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
    H, W = arr.shape
    if H < 4 or W < 4:
        return HorizonResult()

    edges = cv2.Canny(arr, 50, 150, apertureSize=3)
    diag = math.hypot(W, H)
    min_len = max(8, int(0.06 * min(W, H)))
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180.0,
                            threshold=max(10, int(0.04 * min(W, H))),
                            minLineLength=min_len, maxLineGap=4)
    if lines is None:
        return HorizonResult()

    horiz = []   # (tilt, length)
    vert = []    # (tilt, length)
    total_len = 0.0
    for ln in lines:
        vals = [float(v) for v in np.asarray(ln).reshape(-1)]
        if len(vals) < 4:
            continue
        x1, y1, x2, y2 = vals[0], vals[1], vals[2], vals[3]
        dx = x2 - x1; dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        ang = math.degrees(math.atan2(dy, dx))  # y-down; horizontal=0
        # normalize to [-90,90)
        while ang >= 90.0: ang -= 180.0
        while ang < -90.0: ang += 180.0
        total_len += length
        if abs(ang) <= max_tilt:
            horiz.append((ang, length))
        # near-vertical: angle near +/-90; tilt from vertical = ang - sign*90
        if abs(abs(ang) - 90.0) <= max_tilt:
            vtilt = ang - (90.0 if ang > 0 else -90.0)
            vert.append((vtilt, length))

    def weighted_mean(items):
        if not items:
            return 0.0, 0.0
        sw = sum(l for _, l in items)
        if sw <= 0:
            return 0.0, 0.0
        m = sum(a * l for a, l in items) / sw
        return m, sw

    tilt_h, len_h = weighted_mean(horiz)
    tilt_v, len_v = weighted_mean(vert)

    if len_h >= len_v and len_h > 0:
        angle = tilt_h
        support = len_h
    elif len_v > 0:
        angle = tilt_v
        support = len_v
    else:
        return HorizonResult(n_edges=len(lines))

    confidence = _clamp(support / diag, 0.0, 1.0)
    n_edges = int(np.count_nonzero(edges))
    return HorizonResult(
        angle_deg=angle, confidence=confidence, tilt_h=tilt_h, tilt_v=tilt_v,
        n_edges=n_edges, correction_deg=angle,
    )


def _huber_mean(items, c=3.0, iters=10, power=1.5):
    """Length^power-weighted mean with Huber down-weighting of far angles.

    items: [(angle_deg, length)]. Init = weighted mean; iterate with
    weight *= c/|resid| beyond c degrees. Robust to junk segments (limbs,
    diagonals) while staying smooth -- unlike a hard mode/median pick, which
    jumps between clusters on busy photos. power>1 privileges long segments:
    true architectural/horizon lines are the longest straight segments in a
    photo, while texture/limb junk is shorter (validated on real frames).
    """
    if not items:
        return 0.0
    sw = sum(l ** power for _, l in items)
    if sw <= 0:
        return 0.0
    mu = sum(a * (l ** power) for a, l in items) / sw
    for _ in range(iters):
        num = 0.0
        den = 0.0
        for a, l in items:
            r = a - mu
            base = l ** power
            wgt = base if abs(r) <= c else base * (c / abs(r))
            num += wgt * a
            den += wgt
        if den <= 0:
            break
        new = num / den
        if abs(new - mu) < 1e-9:
            mu = new
            break
        mu = new
    return mu


def _mode_mean(items, power=1.5, binw=0.5, halfwin=1.5, max_tilt=20.0):
    """Length^power-weighted histogram mode (sliding +-halfwin window).

    Used only as an agreement cross-check on _huber_mean: when the dominant
    cluster and the Huber mean disagree strongly, the segment distribution
    is multimodal/junky and the reading should not be trusted.
    """
    if not items:
        return None
    lo = -max_tilt
    n_bins = int(round(2 * max_tilt / binw))
    best_c = None
    best_s = -1.0
    for i in range(n_bins):
        c = lo + binw / 2 + i * binw
        s = sum(l ** power for a, l in items if abs(a - c) <= halfwin)
        if s > best_s:
            best_s = s
            best_c = c
    sel = [(a, l) for a, l in items if abs(a - best_c) <= halfwin]
    if not sel:
        return None
    sw = sum(l ** power for _, l in sel)
    est = sum(a * (l ** power) for a, l in sel) / sw if sw else best_c
    sel2 = [(a, l) for a, l in items if abs(a - est) <= halfwin]
    if sel2:
        sw2 = sum(l ** power for _, l in sel2)
        if sw2:
            est = sum(a * (l ** power) for a, l in sel2) / sw2
    return est


def _border_bg_mask(arr, thresh=12):
    """Mask of the (pure-black) background connected to the frame border.

    Resolve exports include black corners around a rotated photo; those
    pixels are exactly 0. Returns uint8 mask (255 = background) of dark
    connected components touching any frame edge. Scene blacks that touch
    the border are included too -- segment rejection only discards segments
    *lying along* this region, so interior scene lines are unaffected.
    """
    import cv2
    import numpy as np

    dark = (arr <= thresh).astype(np.uint8)
    _n, labels, _stats, _c = cv2.connectedComponentsWithStats(dark, connectivity=8)
    bg = np.zeros(arr.shape, dtype=np.uint8)
    border_labels = set()
    border_labels.update(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)
    for lb in border_labels:
        bg[labels == lb] = 255
    return bg


def _segment_on_border(x1, y1, x2, y2, dil_bg, fm, W, H):
    """True if a segment lies along the frame edge or the black-bg border.

    Frame-edge (collinear with y=0 etc.) segments carry no scene tilt and can
    be longer than any real horizon (250px+ on real exports) -- including them
    biases pooled estimates toward 0deg / the applied rotation. Segments that
    merely END at a frame edge (a true horizon spanning the frame) are kept.
    """
    if (y1 < fm and y2 < fm) or (y1 >= H - fm and y2 >= H - fm) or \
       (x1 < fm and x2 < fm) or (x1 >= W - fm and x2 >= W - fm):
        return True
    n_in = 0
    n_tot = 0
    for i in range(11):
        t = i / 10.0
        xi = int(round(x1 + (x2 - x1) * t))
        yi = int(round(y1 + (y2 - y1) * t))
        if 0 <= yi < H and 0 <= xi < W:
            n_tot += 1
            if dil_bg[yi, xi]:
                n_in += 1
    return n_tot > 0 and (n_in / float(n_tot)) >= 0.6


def detect_horizon_lsd(gray, w, h, max_tilt=20.0, max_dim=512):
    """LSD backend: cv2.createLineSegmentDetector segments, pooled + Huber.

    Deterministic (unlike probabilistic HoughLinesP). Horizontal segments give
    a tilt estimate directly; near-vertical segments give the same tilt via
    tilt-from-vertical; BOTH are pooled (length-weighted) into one Huber mean
    instead of averaging every segment in one class or picking a histogram
    mode -- both of which proved unstable on real wedding photos.

    Segments lying along the export frame edge or along the black background
    border of a rotated photo are EXCLUDED (see _segment_on_border): they sit
    at exactly 0deg / exactly the already-applied rotation and otherwise bias
    the estimate toward those values (measured: up to ~13deg on frames whose
    only scene reference is vertical, and ~0.6deg systematic on synthetic
    Resolve-like exports with known scene/border tilts). LSD runs on the
    original image; exclusion is per-segment, so no artificial mask-boundary
    edges are created. Same HorizonResult contract as detect_horizon_opencv.
    Confidence = inlier (<3deg from estimate) segment length /
    (3 * image diagonal), clamped [0,1]; 0 when <2 usable segments
    (a single clear horizon legitimately yields just its two edge segments;
    the confidence formula itself suppresses short/junk segment sets).
    Segments are weighted by length^1.5 in the Huber mean. If the histogram
    mode and the Huber mean disagree by >3deg (multimodal/junky segment
    distribution, e.g. diamond-tile patterns vs a wall corner), confidence
    is penalised x0.25 so such frames are skipped rather than mis-rotated.
    """
    import cv2
    import numpy as np

    arr = _to_u8_array(gray, w, h)
    if max(arr.shape) > max_dim:
        scale = max_dim / float(max(arr.shape))
        nw = max(8, int(round(arr.shape[1] * scale)))
        nh = max(8, int(round(arr.shape[0] * scale)))
        arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
    H, W = arr.shape
    if H < 4 or W < 4:
        return HorizonResult()
    bg = _border_bg_mask(arr)
    dil_bg = cv2.dilate(bg, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (7, 7))) > 0
    fm = max(2, int(round(0.01 * min(W, H))))
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, scale=1.0)
    det = lsd.detect(arr)
    lines = det[0] if det else None
    if lines is None:
        return HorizonResult()
    min_len = max(8, int(0.06 * min(W, H)))
    horiz = []
    vert = []
    pooled = []
    for ln in lines:
        vals = [float(v) for v in np.asarray(ln).reshape(-1)]
        if len(vals) < 4:
            continue
        x1, y1, x2, y2 = vals[0], vals[1], vals[2], vals[3]
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        if _segment_on_border(x1, y1, x2, y2, dil_bg, fm, W, H):
            continue
        ang = math.degrees(math.atan2(dy, dx))  # y-down; horizontal=0
        while ang >= 90.0:
            ang -= 180.0
        while ang < -90.0:
            ang += 180.0
        if abs(ang) <= max_tilt:
            horiz.append((ang, length))
            pooled.append((ang, length))
        if abs(abs(ang) - 90.0) <= max_tilt:
            vtilt = ang - (90.0 if ang > 0 else -90.0)
            vert.append((vtilt, length))
            pooled.append((vtilt, length))
    if len(pooled) < 2:
        return HorizonResult(n_edges=len(pooled))
    angle = _huber_mean(pooled, c=3.0)
    inlier_len = sum(l for a, l in pooled if abs(a - angle) <= 3.0)
    diag = math.hypot(W, H)
    confidence = _clamp(inlier_len / (3.0 * diag), 0.0, 1.0) if diag > 0 else 0.0
    mode_angle = _mode_mean(pooled, max_tilt=max_tilt)
    if mode_angle is not None and abs(mode_angle - angle) > 3.0:
        confidence *= 0.25
    return HorizonResult(
        angle_deg=angle, confidence=confidence,
        tilt_h=_huber_mean(horiz, c=3.0), tilt_v=_huber_mean(vert, c=3.0),
        n_edges=len(pooled), correction_deg=angle,
    )


def detect_horizon(gray, w, h, backend="auto", max_tilt=20.0):
    """Dispatch. backend: 'auto'|'pure'|'opencv'|'lsd'. Falls back to pure if cv2 missing."""
    if backend in ("opencv", "lsd") or (backend == "auto" and cv2_available()):
        if cv2_available():
            fn = detect_horizon_lsd if backend == "lsd" else detect_horizon_opencv
            label = "lsd" if backend == "lsd" else "opencv"
            try:
                r = fn(gray, w, h, max_tilt=max_tilt)
                r.backend_used = label
                return r
            except Exception:
                # explicit or auto backend failed -> fall back to pure, never crash a batch
                r = detect_horizon_pure(gray, w, h, max_tilt=max_tilt)
                r.backend_used = "pure(fallback-from-%s)" % label
                return r
    r = detect_horizon_pure(gray, w, h, max_tilt=max_tilt)
    r.backend_used = "pure"
    return r


def compare_backends(gray, w, h, max_tilt=20.0):
    """Run both backends on the same image; nothing applied. Returns dict."""
    out = {"available": cv2_available(),
           "pure": detect_horizon_pure(gray, w, h, max_tilt=max_tilt)}
    if cv2_available():
        try:
            out["opencv"] = detect_horizon_opencv(gray, w, h, max_tilt=max_tilt)
        except Exception as e:
            out["opencv"] = HorizonResult()
            out["opencv_error"] = str(e)
    else:
        out["opencv"] = None
    return out


# ----------------------------------------------------------------------------
# Comparison harness
# ----------------------------------------------------------------------------

def run_comparison(images, backends=("pure", "opencv"), max_tilt=20.0, conf_min=0.0):
    """Compare backends on synthetic/real images.

    images: list of (name, gray, w, h, expected_angle_or_None).
    Returns {backend: {available, n, n_scored, mean_abs_err, max_abs_err,
                       pct_within_0_5, pct_within_1, n_skipped_lowconf, samples}}.
    Nothing is applied.
    """
    out = {}
    for backend in backends:
        available = True if backend == "pure" else cv2_available()
        samples = []
        errs = []
        skipped = 0
        for (name, gray, w, h, expected) in images:
            try:
                if backend == "pure":
                    r = detect_horizon_pure(gray, w, h, max_tilt=max_tilt)
                elif backend == "opencv":
                    if not available:
                        break
                    r = detect_horizon_opencv(gray, w, h, max_tilt=max_tilt)
                else:
                    r = detect_horizon(gray, w, h, backend=backend, max_tilt=max_tilt)
            except Exception:
                r = HorizonResult()  # one bad image must not abort the whole comparison
            scored = expected is not None
            err = None
            if scored:
                err = abs(r.angle_deg - float(expected))
                if r.confidence >= conf_min:
                    errs.append(err)
            if r.confidence < conf_min:
                skipped += 1
            samples.append({"name": name, "angle": r.angle_deg,
                            "confidence": r.confidence, "expected": expected,
                            "err": err, "n_edges": r.n_edges})
        n_scored = len(errs)
        out[backend] = {
            "available": available,
            "n": len(samples),
            "n_scored": n_scored,
            "mean_abs_err": (sum(errs) / n_scored) if n_scored else None,
            "max_abs_err": max(errs) if errs else None,
            "pct_within_0_5": (100.0 * sum(1 for e in errs if e <= 0.5) / n_scored) if n_scored else None,
            "pct_within_1": (100.0 * sum(1 for e in errs if e <= 1.0) / n_scored) if n_scored else None,
            "n_skipped_lowconf": skipped,
            "samples": samples,
        }
    return out


def format_comparison(out):
    """Render run_comparison() dict as a readable table string."""
    lines = []
    header = "%-10s %5s %7s %9s %9s %8s %8s %8s" % (
        "backend", "n", "scored", "mean_err", "max_err", "<=0.5deg", "<=1deg", "skipped")
    lines.append(header)
    lines.append("-" * len(header))
    for backend, d in out.items():
        if not d["available"]:
            lines.append("%-10s %s" % (backend, "(not available)"))
            continue
        fmt = lambda v: ("%9.3f" % v) if isinstance(v, float) else ("%9s" % v)
        lines.append("%-10s %5d %7d %s %s %7.1f%% %7.1f%% %8d" % (
            backend, d["n"], d["n_scored"],
            fmt(d["mean_abs_err"]), fmt(d["max_abs_err"]),
            d["pct_within_0_5"] or 0.0, d["pct_within_1"] or 0.0,
            d["n_skipped_lowconf"]))
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Rotation math + Resolve frame decode
# ----------------------------------------------------------------------------

# Sign of RotationAngle correction relative to measured image tilt. PAGE-DEPENDENT!
# Verified in throwaway scratch projects:
#   Color page: +ΔR shifts measured tilt by -ΔR -> new = current + measured   (sign +1)
#   Photo page: +ΔR shifts measured tilt by +ΔR -> new = current - measured   (sign -1)
COLOR_CORRECTION_SIGN = 1
PHOTO_CORRECTION_SIGN = -1
CORRECTION_SIGN = COLOR_CORRECTION_SIGN  # back-compat default; main() picks per page
# Whether exported frames already include the current RotationAngle transform.
EXPORT_INCLUDES_TRANSFORMS = True


def clamp_rotation(angle):
    a = float(angle)
    if not math.isfinite(a):
        return 0.0
    if a > 360.0:
        a = 360.0
    if a < -360.0:
        a = -360.0
    return a


def correction_for(measured_tilt, current_angle, sign=CORRECTION_SIGN):
    """new RotationAngle = current + sign * measured_tilt, clamped to [-360,360].

    `sign` is PAGE-DEPENDENT. Verified empirically in scratch projects:
    output includes current rotation; adding ΔR shifts measured tilt by -ΔR on
    Color page (sign +1 -> current + measured) and by +ΔR on Photo page
    (sign -1 -> current - measured). measured_tilt = measured tilt of current output (deg).
    """
    new = float(current_angle) + float(sign) * float(measured_tilt)
    return clamp_rotation(new)


def compute_fill_zoom(angle_deg, w, h, current_zoom=1.0):
    """Minimal uniform scale so a w x h image rotated `angle_deg` still covers the frame.

    Returns scale * current_zoom. angle in degrees; symmetric.
    """
    if w <= 0 or h <= 0:
        return float(current_zoom)
    th = math.radians(abs(float(angle_deg)))
    # rotate rect; scale needed to re-cover original frame
    sx = (w * math.cos(th) + h * math.sin(th)) / w
    sy = (w * math.sin(th) + h * math.cos(th)) / h
    s = max(1.0, sx, sy)
    return float(current_zoom) * s


def decode_export_frame(result):
    """Decode an ExportFrame result (base64 PNG) -> (w, h, gray) or None.

    Expects outputType='encodedString', encodedImageFormat='png'.
    """
    if not result or not isinstance(result, dict):
        return None
    if not result.get("success"):
        return None
    data = result.get("data")
    if not data or not isinstance(data, str):
        return None
    s = data
    # strip optional data URI prefix
    if s.startswith("data:"):
        comma = s.find(",")
        if comma != -1:
            s = s[comma + 1:]
    try:
        raw = base64.b64decode(s)
    except Exception:
        return None
    try:
        w, h, ch, px = decode_png(raw)
    except Exception:
        return None  # malformed/truncated image -> None, never raise into a batch
    gray = to_grayscale(w, h, ch, px)
    return w, h, gray


# ----------------------------------------------------------------------------
# DaVinci Resolve glue
# ----------------------------------------------------------------------------

def _default_script_paths(system):
    """Resolve scripting API + library paths per OS (override via RESOLVE_SCRIPT_API/LIB)."""
    if system == "Windows":
        program_data = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
        return {
            "api": os.path.join(program_data, "Blackmagic Design", "DaVinci Resolve",
                                "Support", "Developer", "Scripting"),
            "lib": r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll",
        }
    if system == "Darwin":
        return {
            "api": "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting",
            "lib": "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so",
        }
    return {
        "api": "/opt/resolve/Developer/Scripting",
        "lib": "/opt/resolve/libs/Fusion/fusionscript.so",
    }


def get_resolve(resolve=None):
    """Resolve object: passed-in > pre-injected (inside Resolve) > external bootstrap."""
    if resolve is not None:
        return resolve
    g = globals().get("resolve")
    if g is not None:
        return g
    # external scripting (system Python), per-OS defaults
    defaults = _default_script_paths(platform.system())
    api = os.environ.get("RESOLVE_SCRIPT_API", defaults["api"])
    lib = os.environ.get("RESOLVE_SCRIPT_LIB", defaults["lib"])
    os.environ.setdefault("RESOLVE_SCRIPT_API", api)
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", lib)
    modules = os.path.join(os.environ["RESOLVE_SCRIPT_API"], "Modules")
    if modules not in sys.path:
        sys.path.append(modules)
    try:
        import DaVinciResolveScript as dvr  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "Could not import DaVinciResolveScript. Run inside Resolve, or on system Python "
            "with Resolve running + Preferences>System>General>External scripting=Local. " + str(e))
    r = dvr.scriptapp("Resolve")
    if r is None:
        raise RuntimeError("Resolve not reachable. Is Resolve running with external scripting=Local?")
    return r


def _get_project(resolve, project=None):
    if project is not None:
        return project
    g = globals().get("project")
    if g is not None:
        return g
    try:
        pm = resolve.GetProjectManager()
    except Exception:
        pm = None
    if pm is not None:
        try:
            p = pm.GetCurrentProject()
        except Exception:
            p = None
        if p is not None:
            return p
    try:
        return resolve.GetCurrentProject()
    except Exception:
        return None


def current_page(resolve):
    try:
        return resolve.GetCurrentPage()
    except Exception:
        return None


def restore_page(resolve, page):
    if not page:
        return False
    try:
        return bool(resolve.OpenPage(page))
    except Exception:
        return False


def read_rotation(item, kind):
    """Effective rendered rotation. If transform disabled, current angle isn't applied -> 0."""
    try:
        props = item.GetProperties() or {}
        angle = float(props.get("RotationAngle", 0.0) or 0.0)
        if not math.isfinite(angle):
            angle = 0.0
        key = "SourceTransformEnabled" if kind == "photo" else "TransformEnabled"
        if not props.get(key, True):
            return 0.0
        return angle
    except Exception:
        return 0.0


def _read_zoom(item):
    try:
        props = item.GetProperties() or {}
        vx = props.get("ZoomX", 1.0)
        vy = props.get("ZoomY", 1.0)
        zx = 1.0 if vx is None else float(vx)
        zy = 1.0 if vy is None else float(vy)
        if not math.isfinite(zx):
            zx = 1.0
        if not math.isfinite(zy):
            zy = 1.0
        return zx, zy
    except Exception:
        return 1.0, 1.0


def set_rotation(item, kind, deg, enable_transform=True):
    """Set RotationAngle (+ enable transform). One SetProperties. Checks return.

    RotationAngle is always clamped [-360,360]; nothing else is smuggled in.
    """
    props = {"RotationAngle": clamp_rotation(deg)}
    if enable_transform:
        if kind == "photo":
            props["SourceTransformEnabled"] = True
        else:
            props["TransformEnabled"] = True
    try:
        return bool(item.SetProperties(props))
    except Exception:
        return False


def set_zoom(item, zoomx, zoomy):
    """Separate ZoomX/ZoomY call (keeps rotation call minimal). Checks return."""
    if not (math.isfinite(zoomx) and math.isfinite(zoomy)):
        return False
    try:
        return bool(item.SetProperties({"ZoomX": float(zoomx), "ZoomY": float(zoomy)}))
    except Exception:
        return False


def export_frame_b64(item, kind, max_dimension=512):
    """In-memory PNG export. Returns raw result dict or None."""
    opts = {"outputType": "encodedString", "encodedImageFormat": "png",
            "maxDimension": int(max_dimension)}
    try:
        if kind == "photo":
            return item.ExportFrame(opts)
        return item.ExportFrame(0, opts)  # frame offset 0 for timeline items
    except Exception:
        return None


def enumerate_targets(resolve, project, page, target):
    """Returns (kind, sign, [items]). kind='photo'|'timeline'."""
    items = []
    if page == "photo":
        kind = "photo"
        sign = PHOTO_CORRECTION_SIGN
        album = None
        if project is not None:
            try:
                album = project.GetCurrentPhotoAlbum()
            except Exception:
                album = None
        if album is None:
            return kind, sign, []
        try:
            all_items = album.GetPhotoList() or []
        except Exception:
            all_items = []
        if target == "current":
            cur = None
            try:
                cur = album.GetCurrentItem()
            except Exception:
                cur = None
            items = [cur] if cur is not None else []  # no current -> nothing (never fall back to first)
        else:
            items = list(all_items)
    else:
        kind = "timeline"
        sign = COLOR_CORRECTION_SIGN
        tl = None
        if project is not None:
            try:
                tl = project.GetCurrentTimeline()
            except Exception:
                tl = None
        if tl is None:
            try:
                tl = resolve.GetCurrentTimeline()
            except Exception:
                tl = None
        if tl is None:
            return kind, sign, []
        vids = []
        try:
            n_tracks = 1
            # gather all video tracks; default V1 if unknown
            n_tracks = int(tl.GetTrackCount("video") or 1)
        except Exception:
            n_tracks = 1
        for t in range(1, max(1, n_tracks) + 1):
            try:
                vids += [i for i in (tl.GetItemListInTrack("video", t) or [])
                         if i.GetType() == "video"]
            except Exception:
                pass
        if not vids:
            try:
                vids = [i for i in (tl.GetItemListInTrack("video", 1) or [])
                        if i.GetType() == "video"]
            except Exception:
                vids = []
        if target == "current":
            cur = None
            try:
                cur = tl.GetCurrentVideoItem()
            except Exception:
                cur = None
            items = [cur] if cur is not None else []  # no current -> nothing (never fall back to first)
        else:
            items = list(vids)
    return kind, sign, items


def _name(item):
    try:
        return item.GetName()
    except Exception:
        return "<unknown>"


def align_item(item, kind, sign, backend="auto", max_tilt=20.0, conf_min=0.15,
               max_dimension=512, min_angle=0.10, fill=False, apply=False):
    """Measure + (optionally) apply. Returns a record dict. Never raises."""
    rec = {"name": _name(item), "kind": kind, "ok": False, "applied": False,
           "current": None, "measured": None, "confidence": 0.0, "new": None,
           "skipped": None, "note": ""}
    try:
        cur = read_rotation(item, kind)
        rec["current"] = cur
        res = export_frame_b64(item, kind, max_dimension)
        dec = decode_export_frame(res)
        if dec is None:
            rec["skipped"] = "export/decode failed"
            return rec
        w, h, gray = dec
        r = detect_horizon(gray, w, h, backend=backend, max_tilt=max_tilt)
        rec["measured"] = round(r.angle_deg, 4)
        rec["confidence"] = round(r.confidence, 4)
        if r.confidence < conf_min:
            rec["skipped"] = "low confidence (%.3f < %.3f)" % (r.confidence, conf_min)
            return rec
        if abs(r.angle_deg) < min_angle:
            rec["skipped"] = "already level (|%.3f| < %.3f)" % (r.angle_deg, min_angle)
            rec["ok"] = True
            return rec
        rec["backend"] = getattr(r, "backend_used", None) or _backend_used(backend)
        # correction math assumes EXPORT_INCLUDES_TRANSFORMS (verified=True in scratch).
        rec["export_includes_transforms"] = EXPORT_INCLUDES_TRANSFORMS
        new = correction_for(r.angle_deg, cur, sign=sign)
        rec["new"] = round(new, 4)
        fill_zoom = None
        if fill:
            zx, zy = _read_zoom(item)
            z = compute_fill_zoom(r.angle_deg, w, h, 1.0)
            fill_zoom = (zx * z, zy * z)
            rec["fill_zoom"] = round(z, 4)
        if apply:
            # rotation first (minimal, clamped); then separate zoom if filling
            ok = set_rotation(item, kind, new, enable_transform=True)
            rec["applied"] = ok
            rec["ok"] = ok
            if not ok:
                rec["note"] = "rotation SetProperties returned False"
            if ok and fill_zoom is not None:
                zok = set_zoom(item, fill_zoom[0], fill_zoom[1])
                rec["applied"] = ok and zok
                rec["ok"] = ok and zok
                rec["zoom_applied"] = zok
                if not zok:
                    rec["note"] = "zoom SetProperties returned False (rotation applied)"
        else:
            rec["ok"] = True  # dry-run measured successfully
        return rec
    except Exception as e:
        rec["note"] = "error: %s" % e
        return rec


def _backend_used(backend):
    if backend == "auto":
        return "opencv" if cv2_available() else "pure"
    return backend  # explicit: "pure" | "opencv" | "lsd"


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _selftest():
    """Synthetic pure-detector sanity check (no Resolve needed)."""
    import math as _m
    w, h = 200, 150
    ok = True
    for ang in (-8.0, -3.0, 0.0, 3.0, 8.0):
        img = [[40.0] * w for _ in range(h)]
        t = _m.tan(_m.radians(ang)); xc, yc = w / 2.0, h / 2.0
        for x in range(w):
            ycen = yc + t * (x - xc)
            for d in range(-2, 3):
                y = int(round(ycen)) + d
                if 0 <= y < h:
                    img[y][x] = 230.0
        r = detect_horizon_pure(img, w, h)
        good = abs(r.angle_deg - ang) < 1.0
        ok = ok and good
        print("  selftest angle=%+.1f measured=%+.3f conf=%.3f %s"
              % (ang, r.angle_deg, r.confidence, "OK" if good else "FAIL"))
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None, resolve=None, project=None):
    import argparse
    p = argparse.ArgumentParser(prog="horizon_align",
                                description="Magic Horizon Align for DaVinci Resolve (Photo + Color). Dry-run by default.")
    p.add_argument("--page", default="auto", choices=["auto", "photo", "color"])
    p.add_argument("--target", default="all", choices=["all", "current"])
    p.add_argument("--apply", action="store_true", help="write RotationAngle (default: dry-run)")
    p.add_argument("--backend", default="auto", choices=["auto", "pure", "opencv", "lsd"])
    p.add_argument("--compare", action="store_true", help="read-only: compare pure vs OpenCV on a sample")
    p.add_argument("--sample", type=int, default=20, help="sample size for --compare")
    p.add_argument("--start", type=int, default=1, help="1-based first item to process (resume)")
    p.add_argument("--limit", type=int, default=0, help="max items to process (0=all)")
    p.add_argument("--max-tilt", type=float, default=20.0)
    p.add_argument("--confidence", type=float, default=0.15, help="min confidence to apply")
    p.add_argument("--min-angle", type=float, default=0.10, help="treat |tilt| below this as already level")
    p.add_argument("--max-dimension", type=int, default=512)
    p.add_argument("--fill", action="store_true", help="scale up slightly to hide black corners")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--json", action="store_true", help="emit JSON records")
    args, _unknown = p.parse_known_args(argv)

    if args.selftest:
        return _selftest()

    # resolve + project
    try:
        res = get_resolve(resolve)
    except Exception as e:
        print("ERROR: cannot connect to Resolve: %s" % e, file=sys.stderr)
        return 2
    orig_page = current_page(res)
    # page
    if args.page == "auto":
        page = orig_page or "color"
    else:
        page = args.page
    # normalize
    page_key = "photo" if page == "photo" else "color"

    try:
        # page-sensitive: export + enumeration need the target page active.
        # Switch FIRST, then fetch a fresh project handle: OpenPage() invalidates
        # previously-fetched handles (Resolve API staleness), and calling it when
        # already on that page resets the selected photo album.
        target_page = "photo" if page_key == "photo" else "color"
        if orig_page != target_page:
            try:
                opened = res.OpenPage(target_page)
            except Exception:
                opened = False
            if not opened:
                print("ERROR: could not switch to %s page." % target_page, file=sys.stderr)
                return 1

        try:
            proj = _get_project(res, project)  # fresh AFTER any page switch
        except Exception as e:
            print("ERROR: cannot get current project: %s" % e, file=sys.stderr)
            return 2
        if proj is None:
            print("ERROR: no current project.", file=sys.stderr)
            return 2

        kind, sign, items = enumerate_targets(res, proj, page_key, args.target)
        if page_key == "photo" and resolve is None:
            # ensure correct page for photo enumeration
            pass

        if args.compare:
            return _run_compare(res, proj, page_key, args, items, kind)

        # resume support: --start (1-based) / --limit
        start = max(1, int(args.start))
        work = items[start - 1:]
        if args.limit > 0:
            work = work[:args.limit]
        total = len(work)
        print("page=%s kind=%s target=%s items=%d (from %d) backend=%s mode=%s sign=%+d"
              % (page_key, kind, args.target, total, start, args.backend,
                 "APPLY" if args.apply else "DRY-RUN", sign))
        if total == 0:
            print("nothing to do.")
            return 0

        records = []
        n_applied = 0
        n_skipped = 0
        for i, item in enumerate(work, start):
            rec = align_item(item, kind, sign, backend=args.backend, max_tilt=args.max_tilt,
                             conf_min=args.confidence, max_dimension=args.max_dimension,
                             min_angle=args.min_angle, fill=args.fill, apply=args.apply)
            records.append(rec)
            if rec["applied"]:
                n_applied += 1
            if rec["skipped"]:
                n_skipped += 1
            if args.verbose or args.apply or rec["applied"] or rec["skipped"]:
                _print_rec(i, total, rec)
            elif i % 25 == 0 or i == total:
                print("  ...%d/%d" % (i, total))

        print("-" * 60)
        print("summary: %d items, %d applied, %d skipped, %d measured-ok"
              % (total, n_applied, n_skipped,
                 sum(1 for r in records if r["ok"])))
        if not args.apply:
            print("(dry-run: nothing was written; re-run with --apply to write RotationAngle)")
        if args.json:
            print(json.dumps(records, indent=2))
        return 0
    except Exception as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 1
    finally:
        if not restore_page(res, orig_page):
            print("WARNING: could not restore original page %r." % orig_page, file=sys.stderr)


def _print_rec(i, total, rec):
    name = rec["name"]
    if rec["skipped"]:
        print("  [%d/%d] %-28s SKIP %s" % (i, total, name[:28], rec["skipped"]))
    else:
        meas = rec["measured"]
        new = rec["new"]
        print("  [%d/%d] %-28s tilt=%+.3f conf=%.3f -> new=%s %s%s"
              % (i, total, name[:28], meas if meas is not None else float("nan"),
                 rec["confidence"], ("%+.3f" % new) if new is not None else "-",
                 "APPLIED" if rec["applied"] else ("would" if not rec["skipped"] else ""),
                 (" " + rec["note"]) if rec["note"] else ""))


def _run_compare(res, proj, page_key, args, items, kind):
    """Read-only backend comparison on a sample. Nothing applied."""
    sample = items[:max(1, args.sample)]
    images = []
    for item in sample:
        resf = export_frame_b64(item, kind, args.max_dimension)
        dec = decode_export_frame(resf)
        if dec is None:
            continue
        w, h, gray = dec
        images.append((_name(item), gray, w, h, None))
    print("compare on %d items (read-only, nothing applied)" % len(images))
    if not images:
        print("no exportable frames.")
        return 0
    out = compare_backends_on(images, max_tilt=args.max_tilt)
    print(format_comparison(out))
    # per-backend speed
    return 0


def compare_backends_on(images, max_tilt=20.0):
    """images: list[(name,gray,w,h)] or list[(name,gray,w,h,expected)]. Returns run_comparison dict."""
    named = []
    for img in images:
        if len(img) >= 5:
            n, g, w, h, exp = img[0], img[1], img[2], img[3], img[4]
        else:
            n, g, w, h, exp = img[0], img[1], img[2], img[3], None
        named.append((n, g, w, h, exp))
    return run_comparison(named, backends=("pure", "opencv"), max_tilt=max_tilt)


if __name__ == "__main__":
    sys.exit(main())
