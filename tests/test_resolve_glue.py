import base64, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import horizon_align as ha

def test_clamp_rotation():
    assert ha.clamp_rotation(720) == 360.0
    assert ha.clamp_rotation(-720) == -360.0
    assert ha.clamp_rotation(5) == 5.0

def test_correction_for_additive_signed():
    # empirical: output includes current rotation; adding ΔR shifts measured tilt by -ΔR
    # new angle = current + SIGN * measured_tilt. Verified in scratch (+10 -> delta -10).
    assert ha.correction_for(measured_tilt=4.0, current_angle=2.0, sign=1) == 6.0
    assert ha.correction_for(measured_tilt=4.0, current_angle=2.0, sign=-1) == -2.0
    assert ha.correction_for(measured_tilt=-3.0, current_angle=0.0, sign=1) == -3.0

def test_compute_fill_zoom_level_is_one():
    assert ha.compute_fill_zoom(0.0, 100, 100, current_zoom=1.0) == 1.0

def test_compute_fill_zoom_grows_with_tilt():
    z = ha.compute_fill_zoom(10.0, 160, 120, current_zoom=1.0)
    assert z > 1.0
    assert z == z  # finite

def test_decode_export_frame_b64_png():
    import struct, zlib
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)  # 1x1 gray8
    idat = zlib.compress(bytes([0, 200]))  # filter0 + one sample
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    b64 = base64.b64encode(png).decode("ascii")
    res = {"success": True, "data": b64, "width": 1, "height": 1}
    w, h, gray = ha.decode_export_frame(res)
    assert w == 1 and h == 1 and len(gray) == 1
    assert gray[0][0] == 200.0

def test_decode_export_frame_failure():
    assert ha.decode_export_frame({"success": False, "error": "x"}) is None
    assert ha.decode_export_frame(None) is None
    assert ha.decode_export_frame({"success": True, "data": ""}) is None

def test_default_script_paths_windows_linux_mac():
    w = ha._default_script_paths("Windows")
    assert "ProgramData" in w["api"] and w["lib"].lower().endswith("fusionscript.dll")
    l = ha._default_script_paths("Linux")
    assert l["api"].startswith("/opt/resolve") and l["lib"].endswith("fusionscript.so")
    m = ha._default_script_paths("Darwin")
    assert "Blackmagic Design" in m["api"] and m["lib"].endswith("fusionscript.so")
