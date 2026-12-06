import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import horizon_align as ha

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

def _line_image(w, h, angle_deg, vertical=False, thickness=3, base=40.0, line=230.0):
    img = [[base] * w for _ in range(h)]
    t = math.tan(math.radians(angle_deg)); xc, yc = w/2.0, h/2.0
    if not vertical:
        for x in range(w):
            ycen = yc + t*(x-xc)
            for d in range(-thickness, thickness+1):
                y = int(round(ycen))+d
                if 0 <= y < h: img[y][x]=line
    else:
        for y in range(h):
            xcen = xc + t*(y-yc)
            for d in range(-thickness, thickness+1):
                x = int(round(xcen))+d
                if 0 <= x < w: img[y][x]=line
    # LSD needs gradient regions (real-photo regime): add seeded texture noise
    # + slight blur. Assertions are unchanged (centre-line angle).
    arr = np.array(img, dtype=np.float32)
    rng = np.random.default_rng(0)
    arr = arr + rng.normal(0, 6, arr.shape).astype(np.float32)
    arr = cv2.GaussianBlur(arr, (3, 3), 0)
    return np.clip(arr, 0, 255)

def _texture(w=341, h=512):
    """Axis-aligned rectangles/lines on gray: a level 'facade' scene."""
    arr = np.full((h, w), 100, np.uint8)
    for y in range(40, h-30, 60):
        cv2.rectangle(arr, (20, y), (w-25, y+18), 220, -1)
    for x in range(30, w-30, 70):
        cv2.rectangle(arr, (x, 30), (x+14, h-35), 200, -1)
    cv2.line(arr, (0, h//2), (w-1, h//2), 240, 3)
    return arr

def test_lsd_level():
    r = ha.detect_horizon_lsd(_line_image(240,180,0.0), 240, 180)
    assert abs(r.angle_deg) < 0.75, r
    assert r.confidence > 0.0

def test_lsd_positive_tilt():
    r = ha.detect_horizon_lsd(_line_image(240,180,6.0), 240, 180)
    assert abs(r.angle_deg - 6.0) < 1.0, r

def test_lsd_negative_symmetric():
    r = ha.detect_horizon_lsd(_line_image(240,180,-6.0), 240, 180)
    assert abs(r.angle_deg + 6.0) < 1.0, r

def test_lsd_vertical_only():
    r = ha.detect_horizon_lsd(_line_image(240,180,6.0,vertical=True), 240, 180)
    assert abs(abs(r.angle_deg) - 6.0) < 1.0, r

def test_lsd_blank_zero():
    r = ha.detect_horizon_lsd([[100.0]*128 for _ in range(128)], 128, 128)
    assert r.confidence == 0.0 and r.angle_deg == 0.0

def test_lsd_deterministic():
    img = _line_image(240,180,4.0)
    a = ha.detect_horizon_lsd(img, 240, 180)
    b = ha.detect_horizon_lsd(img, 240, 180)
    assert a.angle_deg == b.angle_deg and a.confidence == b.confidence

def test_lsd_known_warp_delta():
    # Rotate a level textured scene by cv2 +3deg (CCW): measured tilt must shift by -3 (+-1).
    arr = _texture()
    h, w = arr.shape
    base = ha.detect_horizon_lsd(arr, w, h)
    M = cv2.getRotationMatrix2D((w/2.0, h/2.0), 3.0, 1.0)
    rot = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    r = ha.detect_horizon_lsd(rot, w, h)
    assert abs((r.angle_deg - base.angle_deg) - (-3.0)) < 1.0, (base, r)

def test_lsd_dispatch():
    img = _line_image(200,150,5.0)
    r = ha.detect_horizon(img, 200, 150, backend="lsd")
    assert abs(r.angle_deg - 5.0) < 1.0, r
    assert r.backend_used == "lsd"

def test_lsd_fallback_to_pure_when_no_cv2(monkeypatch):
    monkeypatch.setattr(ha, "cv2_available", lambda: False)
    r = ha.detect_horizon(_line_image(200,150,5.0), 200, 150, backend="lsd")
    assert abs(r.angle_deg - 5.0) < 1.0  # pure fallback (synthetic is clean)
    assert "pure" in (r.backend_used or "")

def _resolve_like_export(scene_tilt, border_tilt, vertical_only=False):
    """Synthetic Resolve export: scene lines at scene_tilt, photo border at
    border_tilt, frame-clip edges at 0. Returns (arr, w, h)."""
    tex = np.full((700, 500), 110, np.uint8)
    rng = np.random.default_rng(1)
    tex = np.clip(tex.astype(np.float32) + rng.normal(0, 5, tex.shape), 0, 255).astype(np.uint8)
    if vertical_only:
        for x in (120, 250, 380):
            cv2.rectangle(tex, (x, 40), (x+14, 660), 210, -1)
    else:
        for y in range(30, 660, 55):
            cv2.rectangle(tex, (15, y), (480, y+16), 215, -1)
        for x in range(25, 470, 65):
            cv2.rectangle(tex, (x, 20), (x+13, 675), 195, -1)
    t_pre = scene_tilt - border_tilt
    M1 = cv2.getRotationMatrix2D((250, 350), -t_pre, 1.0)
    t1 = cv2.warpAffine(tex, M1, (500, 700), flags=cv2.INTER_LINEAR, borderValue=90)
    crop = t1[120:580, 100:400]  # 300x460 axis-aligned centre crop
    M2 = cv2.getRotationMatrix2D((150, 230), -border_tilt, 1.0)
    M2[0, 2] += (341-300)/2; M2[1, 2] += (512-460)/2
    out = cv2.warpAffine(crop, M2, (341, 512), flags=cv2.INTER_LINEAR, borderValue=0)
    return out, 341, 512

def test_lsd_absolute_vs_border_tilt():
    # Scene residual +1deg with border at +9deg (previous correction): must
    # read the scene (+1), not the border (+9) or frame (0).
    arr, w, h = _resolve_like_export(1.0, 9.0)
    r = ha.detect_horizon_lsd(arr, w, h)
    assert abs(r.angle_deg - 1.0) < 0.75, r

def test_lsd_absolute_vertical_only_unrotated():
    # Tub-like regime: only vertical references (scene -9deg), border/frame at 0.
    # Frame-edge segments at 0 must not cancel the verticals.
    arr, w, h = _resolve_like_export(-9.0, 0.0, vertical_only=True)
    r = ha.detect_horizon_lsd(arr, w, h)
    assert abs(r.angle_deg - (-9.0)) < 0.75, r

def test_pure_absolute_vs_border_tilt():
    # Pure (in-Resolve) backend must also read the SCENE tilt, not the photo
    # border: scene +1deg with border at +9deg. Unmasked pure read the border.
    arr, w, h = _resolve_like_export(1.0, 9.0)
    r = ha.detect_horizon_pure(arr.astype(float).tolist(), w, h)
    assert abs(r.angle_deg - 1.0) < 1.5, r
    arr, w, h = _resolve_like_export(-9.0, 0.0, vertical_only=True)
    r = ha.detect_horizon_pure(arr.astype(float).tolist(), w, h)
    assert abs(r.angle_deg - (-9.0)) < 1.5, r

# NOTE: hand-labelled real-photo fixture tests (beach group photo ≈ -1.5deg,
# night-dance grid ≈ 0deg) were validated during development but are not
# shipped in this repo: the fixture frames are crops of a client's wedding
# photos and must not be published. The synthetic absolute-tilt tests above
# (known scene tilt vs known border tilt) cover the same failure modes.
