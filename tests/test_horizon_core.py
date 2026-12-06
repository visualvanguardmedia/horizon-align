import math
import struct, zlib, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import horizon_align as ha


# ---- minimal PNG encoder for synthetic test images (stdlib only) ----
def _chunk(tag, data):
    c = tag + data
    return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)

def _apply_filter(ftype, raw, prev, bpp, stride):
    out = bytearray(stride)
    for i in range(stride):
        a = raw[i - bpp] if i >= bpp else 0
        b = prev[i] if prev else 0
        c = prev[i - bpp] if (prev and i >= bpp) else 0
        x = raw[i]
        if ftype == 0:   enc = x
        elif ftype == 1: enc = (x - a) & 0xff
        elif ftype == 2: enc = (x - b) & 0xff
        elif ftype == 3: enc = (x - ((a + b) >> 1)) & 0xff
        elif ftype == 4:
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            enc = (x - pr) & 0xff
        out[i] = enc
    return bytes(out)

def make_png(w, h, color_type, rows, filter=0, bit_depth=8, palette=None, trns=None):
    # rows: list of h bytearrays, each length w*channels*(bit_depth//8)
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0)
    channels = {0:1, 2:3, 3:1, 4:2, 6:4}[color_type]
    stride = (w * channels * bit_depth + 7) // 8
    bpp = max(1, channels * (bit_depth // 8))
    body = bytearray()
    prev = None
    for r in rows:
        body.append(filter)
        body += _apply_filter(filter, bytes(r), prev, bpp, stride)
        prev = bytes(r)
    out = bytearray(sig + _chunk(b"IHDR", ihdr))
    if palette is not None:
        out += _chunk(b"PLTE", palette)
    if trns is not None:
        out += _chunk(b"tRNS", trns)
    out += _chunk(b"IDAT", zlib.compress(bytes(body)))
    out += _chunk(b"IEND", b"")
    return bytes(out)


# ---- Task 1 tests ----
def test_roundtrip_grayscale():
    rows = [bytearray([x for x in range(4)]), bytearray([4,5,6,7]), bytearray([8,9,10,11]), bytearray([12,13,14,15])]
    png = make_png(4, 4, 0, rows)
    w, h, ch, px = ha.decode_png(png)
    assert (w, h, ch) == (4, 4, 1)
    assert list(px[:8]) == [0,1,2,3,4,5,6,7]

def test_roundtrip_rgb():
    rows = [bytearray([255,0,0, 0,255,0, 0,0,255])]  # 1x1 x3 pixels... width=3
    png = make_png(3, 1, 2, rows)
    w, h, ch, px = ha.decode_png(png)
    assert (w, h, ch) == (3, 1, 3)
    assert list(px[:9]) == [255,0,0, 0,255,0, 0,0,255]

def test_roundtrip_rgba():
    rows = [bytearray([1,2,3,4, 5,6,7,8])]
    png = make_png(2, 1, 6, rows)
    w, h, ch, px = ha.decode_png(png)
    assert (w, h, ch) == (2, 1, 4)
    assert list(px[:8]) == [1,2,3,4,5,6,7,8]

def test_palette():
    palette = bytes([255,0,0, 0,255,0, 0,0,255])
    rows = [bytearray([0,1,2])]
    png = make_png(3, 1, 3, rows, palette=palette)
    w, h, ch, px = ha.decode_png(png)
    assert ch == 3
    assert list(px[:9]) == [255,0,0, 0,255,0, 0,0,255]

def test_16bit_reduced_to_8():
    # one 16-bit gray pixel value 0x8000 -> high byte 0x80
    rows = [bytearray([0x80, 0x00])]
    png = make_png(1, 1, 0, rows, bit_depth=16)
    w, h, ch, px = ha.decode_png(png)
    assert (w, h, ch) == (1, 1, 1)
    assert px[0] == 0x80

@pytest.mark.parametrize("f", [0,1,2,3,4])
def test_all_filters(f):
    rows = [bytearray([10,20,30,40, 50,60,70,80]), bytearray([90,100,110,120, 130,140,150,160])]
    png = make_png(8, 2, 0, rows, filter=f)
    w, h, ch, px = ha.decode_png(png)
    assert list(px) == [10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160]

def test_invalid_png_raises():
    with pytest.raises(ha.ImageDecodeError):
        ha.decode_png(b"not a png at all")

def test_grayscale_luma():
    # 1x1 RGB red -> luma ~ 0.299*255
    rows = [bytearray([255,0,0])]
    png = make_png(1, 1, 2, rows)
    w, h, ch, px = ha.decode_png(png)
    gray = ha.to_grayscale(w, h, ch, px)
    assert abs(gray[0][0] - 0.299*255) < 1.0

def test_resize_gray_downscale():
    src = [[float(x + y*4) for x in range(4)] for y in range(4)]
    out = ha.resize_gray(src, 4, 4, 2, 2)
    assert len(out) == 2 and len(out[0]) == 2
    assert out[0][0] == pytest.approx(2.5, abs=0.6)  # mean of top-left 2x2 ~ (0+1+4+5)/4=2.5


# ---- Task 2: pure horizon detector ----
def _line_image(w, h, angle_deg, vertical=False, thickness=2, base=40.0, line=220.0):
    """Synthetic image: uniform `base` with a thick line. angle_deg tilts the line.
    horizontal: y = yc + tan(a)*(x-xc); vertical-only: x = xc + tan(a)*(y-yc)."""
    img = [[base] * w for _ in range(h)]
    t = math.tan(math.radians(angle_deg))
    xc, yc = w / 2.0, h / 2.0
    if not vertical:
        for x in range(w):
            ycen = yc + t * (x - xc)
            for d in range(-thickness, thickness + 1):
                y = int(round(ycen)) + d
                if 0 <= y < h:
                    img[y][x] = line
    else:
        for y in range(h):
            xcen = xc + t * (y - yc)
            for d in range(-thickness, thickness + 1):
                x = int(round(xcen)) + d
                if 0 <= x < w:
                    img[y][x] = line
    return img

def test_level_line_zero():
    img = _line_image(200, 150, 0.0)
    r = ha.detect_horizon_pure(img, 200, 150, max_tilt=20.0)
    assert r.confidence > 0.0
    assert abs(r.angle_deg) < 0.5, r

def test_horizontal_positive_tilt():
    img = _line_image(200, 150, 6.0)
    r = ha.detect_horizon_pure(img, 200, 150, max_tilt=20.0)
    assert abs(r.angle_deg - 6.0) < 1.0, r

def test_horizontal_negative_tilt_symmetric():
    img = _line_image(200, 150, -6.0)
    r = ha.detect_horizon_pure(img, 200, 150, max_tilt=20.0)
    assert abs(r.angle_deg + 6.0) < 1.0, r

def test_vertical_only():
    img = _line_image(200, 150, 6.0, vertical=True)
    r = ha.detect_horizon_pure(img, 200, 150, max_tilt=20.0)
    assert r.confidence > 0.0
    assert abs(abs(r.angle_deg) - 6.0) < 1.0, r

def test_blank_zero_confidence():
    img = [[100.0] * 128 for _ in range(128)]
    r = ha.detect_horizon_pure(img, 128, 128)
    assert r.confidence == 0.0
    assert r.angle_deg == 0.0

def test_tiny_image_no_crash():
    img = [[0.0, 255.0], [255.0, 0.0]]
    r = ha.detect_horizon_pure(img, 2, 2)
    assert isinstance(r.angle_deg, float)

def test_random_noise_low_confidence():
    import random
    rnd = random.Random(0)
    img = [[rnd.uniform(0, 255) for _ in range(160)] for _ in range(120)]
    r = ha.detect_horizon_pure(img, 160, 120)
    assert r.confidence < 0.5, r

def test_result_fields():
    r = ha.detect_horizon_pure(_line_image(200,150,3.0), 200, 150)
    assert hasattr(r, "angle_deg") and hasattr(r, "confidence")
    assert hasattr(r, "tilt_h") and hasattr(r, "tilt_v") and hasattr(r, "n_edges")
    assert 0.0 <= r.confidence <= 1.0

# ---- C1 regression: sub-8-bit palette ----
def test_palette_sub8bit():
    palette=bytes([255,0,0, 0,255,0, 0,0,255, 255,255,0])
    # width=2 bit_depth=4 -> one packed byte 0x01 -> idx0,idx1
    png=make_png(2,1,3,[bytearray([0x01])],bit_depth=4,palette=palette)
    w,h,ch,px=ha.decode_png(png)
    assert list(px[:6])==[255,0,0, 0,255,0], list(px[:6])

def test_palette_bitdepth1():
    png=make_png(2,1,3,[bytearray([0x40])],bit_depth=1,palette=bytes([10,10,10, 20,20,20]))
    w,h,ch,px=ha.decode_png(png)
    assert list(px[:6])==[10,10,10, 20,20,20], list(px[:6])

# ---- I1 regression: malformed PNG ----
def test_truncated_chunk_raises():
    png=make_png(4,4,0,[bytearray(range(4))]*4)
    with pytest.raises(ha.ImageDecodeError):
        ha.decode_png(png[:len(png)//2])

def test_truncated_ihdr_raises():
    # valid sig + IHDR claiming len13 but short data
    bad=b"\x89PNG\r\n\x1a\n"+struct.pack(">I",13)+b"IHDR"+b"\x00\x00"
    with pytest.raises(ha.ImageDecodeError):
        ha.decode_png(bad)

def test_bad_crc_raises():
    png=bytearray(make_png(4,4,0,[bytearray(range(4))]*4))
    png[-1]^=0xff  # corrupt IEND CRC
    with pytest.raises(ha.ImageDecodeError):
        ha.decode_png(bytes(png))

def test_invalid_bitdepth_raises():
    # RGB color_type=2 with bit_depth=1 -> invalid combo
    sig=b"\x89PNG\r\n\x1a\n"
    ihdr=struct.pack(">IIBBBBB",1,1,1,2,0,0,0)
    c=b"IHDR"+ihdr
    chunk=struct.pack(">I",13)+c+struct.pack(">I",zlib.crc32(c)&0xffffffff)
    iend=struct.pack(">I",0)+b"IEND"+struct.pack(">I",zlib.crc32(b"IEND")&0xffffffff)
    idat_c=b"IDAT"+zlib.compress(b"\x00\x00\x00\x00")
    idat=struct.pack(">I",len(zlib.compress(b"\x00\x00\x00\x00")))+idat_c+struct.pack(">I",zlib.crc32(idat_c)&0xffffffff)
    with pytest.raises(ha.ImageDecodeError):
        ha.decode_png(sig+chunk+idat+iend)

def test_decode_export_frame_malformed_none():
    import base64
    res={"success":True,"data":base64.b64encode(b"\x89PNG\r\n\x1a\n"+b"\x00"*4).decode()}
    assert ha.decode_export_frame(res) is None

# ---- I12 regression: NaN clamp ----
def test_clamp_rotation_nan():
    assert ha.clamp_rotation(float("nan"))==0.0
    assert ha.clamp_rotation(float("inf"))==0.0
    assert ha.clamp_rotation(float("-inf"))==0.0
