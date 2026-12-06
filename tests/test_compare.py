import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import horizon_align as ha

def _line_image(w, h, angle_deg, thickness=3, base=40.0, line=230.0):
    img = [[base]*w for _ in range(h)]
    t=math.tan(math.radians(angle_deg)); xc,yc=w/2.0,h/2.0
    for x in range(w):
        ycen=yc+t*(x-xc)
        for d in range(-thickness,thickness+1):
            y=int(round(ycen))+d
            if 0<=y<h: img[y][x]=line
    return img

def test_run_comparison_synthetic():
    angles=[0.0,3.0,-4.0,7.0,-8.0,12.0]
    images=[(("synth_%g"%a), _line_image(200,150,a), 200,150, a) for a in angles]
    out=ha.run_comparison(images, backends=("pure","opencv"))
    assert "pure" in out and "opencv" in out
    assert out["pure"]["n"]==len(angles)
    assert out["pure"]["n_scored"]==len(angles)
    assert out["pure"]["mean_abs_err"] < 1.0, out["pure"]
    if out["opencv"]["available"]:
        assert out["opencv"]["mean_abs_err"] < 1.25, out["opencv"]

def test_run_comparison_no_expected():
    images=[("x", _line_image(200,150,3.0),200,150,None)]
    out=ha.run_comparison(images, backends=("pure",))
    assert out["pure"]["n_scored"]==0

def test_compare_backends_on_accepts_4_and_5_tuple():
    img=_line_image(200,150,5.0)
    a=ha.compare_backends_on([("x",img,200,150)])
    b=ha.compare_backends_on([("x",img,200,150,None)])
    assert a["pure"]["n"]==1 and b["pure"]["n"]==1
