import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import horizon_align as ha

cv2 = pytest.importorskip("cv2")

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
    return img

def test_cv2_available():
    assert ha.cv2_available() is True

def test_opencv_level():
    r = ha.detect_horizon_opencv(_line_image(240,180,0.0), 240, 180, max_tilt=20.0)
    assert abs(r.angle_deg) < 0.75, r
    assert r.confidence > 0.0

def test_opencv_positive_tilt():
    r = ha.detect_horizon_opencv(_line_image(240,180,6.0), 240, 180, max_tilt=20.0)
    assert abs(r.angle_deg - 6.0) < 1.25, r

def test_opencv_negative_symmetric():
    r = ha.detect_horizon_opencv(_line_image(240,180,-6.0), 240, 180, max_tilt=20.0)
    assert abs(r.angle_deg + 6.0) < 1.25, r

def test_opencv_vertical_only():
    r = ha.detect_horizon_opencv(_line_image(240,180,6.0,vertical=True), 240, 180, max_tilt=20.0)
    assert abs(abs(r.angle_deg) - 6.0) < 1.25, r

def test_opencv_blank_zero():
    r = ha.detect_horizon_opencv([[100.0]*128 for _ in range(128)], 128, 128)
    assert r.confidence == 0.0 and r.angle_deg == 0.0

def test_dispatch_pure():
    img = _line_image(200,150,5.0)
    r = ha.detect_horizon(img, 200, 150, backend="pure")
    assert abs(r.angle_deg - 5.0) < 1.0

def test_dispatch_opencv():
    img = _line_image(200,150,5.0)
    r = ha.detect_horizon(img, 200, 150, backend="opencv")
    assert abs(r.angle_deg - 5.0) < 1.25

def test_dispatch_auto():
    r = ha.detect_horizon(_line_image(200,150,5.0), 200, 150, backend="auto")
    assert abs(r.angle_deg - 5.0) < 1.25

def test_fallback_to_pure_when_no_cv2(monkeypatch):
    monkeypatch.setattr(ha, "cv2_available", lambda: False)
    r = ha.detect_horizon(_line_image(200,150,5.0), 200, 150, backend="opencv")
    assert abs(r.angle_deg - 5.0) < 1.0  # pure fallback

def test_compare_backends():
    d = ha.compare_backends(_line_image(200,150,5.0), 200, 150)
    assert "pure" in d and "opencv" in d and "available" in d
    assert abs(d["pure"].angle_deg - 5.0) < 1.0
