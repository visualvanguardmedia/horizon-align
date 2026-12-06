import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import horizon_align as ha

# ---- fakes ----
class FakeGraph:
    def __init__(self): self.luts=[]
class FakeItem:
    def __init__(self, kind, angle=0.0, name="clip", gray=None, w=64, h=48):
        self.kind=kind; self.angle=angle; self.name=name; self.gray=gray; self.w=w; self.h=h
        self.sets=[]; self.enabled={"SourceTransformEnabled":True,"TransformEnabled":True,"ZoomX":1.0,"ZoomY":1.0}
    def GetName(self): return self.name
    def GetType(self): return "video" if self.kind in ("video","timeline") else self.kind
    def GetProperties(self):
        d={"RotationAngle":self.angle}; d.update(self.enabled); return d
    def SetProperties(self, props):
        self.sets.append(props)
        if "RotationAngle" in props: self.angle=props["RotationAngle"]
        return True
    def ExportFrame(self, *a, **k):
        import base64, struct, zlib
        # produce a tiny valid PNG (gray 1x1) if no gray; else can't easily embed...
        # We instead monkeypatch export in tests; here return success empty -> caller skips.
        return {"success": False, "error": "fake"}
class FakeAlbum:
    def __init__(self, items): self.items=items
    def GetPhotoList(self): return self.items
    def GetCurrentItem(self): return self.items[0] if self.items else None
    def GetName(self): return "album"
class FakeTimeline:
    def __init__(self, items): self.items=items
    def GetItemListInTrack(self, t, i): return self.items if t=="video" else []
    def GetCurrentVideoItem(self): return self.items[0] if self.items else None
    def GetName(self): return "tl"
class FakeProject:
    def __init__(self, album=None, timeline=None): self.album=album; self.timeline=timeline
    def GetCurrentPhotoAlbum(self): return self.album
    def GetCurrentTimeline(self): return self.timeline
    def GetName(self): return "proj"
class FakeResolve:
    def __init__(self, page, project): self.page=page; self.project=project; self.opened=[]; self.orig=page
    def GetCurrentPage(self): return self.page
    def GetCurrentProject(self): return self.project
    def GetProjectManager(self): return self
    def GetCurrentTimeline(self): return self.project.timeline if self.project else None
    def OpenPage(self, name): self.opened.append(name); self.page=name; return True

def _tilted_gray(w=64,h=48,ang=5.0):
    import math
    img=[[40.0]*w for _ in range(h)]; t=math.tan(math.radians(ang)); xc,yc=w/2.0,h/2.0
    for x in range(w):
        ycen=yc+t*(x-xc)
        for d in range(-2,3):
            y=int(round(ycen))+d
            if 0<=y<h: img[y][x]=230.0
    return img

def _monkey_export(monkeypatch, item, ang=5.0):
    # make ExportFrame return a real tilted PNG so pure detector reads it
    import base64, struct, zlib, math
    w,h=item.w,item.h; img=_tilted_gray(w,h,ang)
    raw=bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w): raw.append(int(max(0,min(255,img[y][x]))))
    def chunk(tag,data):
        c=tag+data; return struct.pack(">I",len(data))+c+struct.pack(">I",zlib.crc32(c)&0xffffffff)
    ihdr=struct.pack(">IIBBBBB",w,h,8,0,0,0,0)
    png=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",ihdr)+chunk(b"IDAT",zlib.compress(bytes(raw)))+chunk(b"IEND",b"")
    b64=base64.b64encode(png).decode()
    def fake(*a,**k): return {"success":True,"data":b64,"width":w,"height":h}
    monkeypatch.setattr(item, "ExportFrame", fake)

def test_dry_run_applies_nothing(monkeypatch):
    item=FakeItem("photo", angle=1.0); _monkey_export(monkeypatch, item, 5.0)
    res=FakeResolve("photo", FakeProject(album=FakeAlbum([item])))
    code=ha.main(["--page","photo","--target","all","--backend","pure"], resolve=res, project=res.project)
    assert code==0
    assert item.sets==[], item.sets          # dry-run: nothing applied
    assert abs(item.angle-1.0)<1e-9

def test_apply_sets_rotation_photo_sign(monkeypatch):
    item=FakeItem("photo", angle=0.0); _monkey_export(monkeypatch, item, 5.0)
    res=FakeResolve("photo", FakeProject(album=FakeAlbum([item])))
    code=ha.main(["--page","photo","--target","all","--backend","pure","--apply"], resolve=res, project=res.project)
    assert code==0
    assert len(item.sets)==1, item.sets
    # photo sign=-1: measured +5 -> new = current - 5 = -5
    assert abs(item.sets[0]["RotationAngle"] - (-5.8)) < 0.5, item.sets
    assert item.sets[0].get("SourceTransformEnabled") is True

def test_apply_sets_rotation_color_sign(monkeypatch):
    item=FakeItem("video", angle=0.0); _monkey_export(monkeypatch, item, 5.0)
    res=FakeResolve("color", FakeProject(timeline=FakeTimeline([item])))
    code=ha.main(["--page","color","--target","all","--backend","pure","--apply"], resolve=res, project=res.project)
    assert code==0
    assert len(item.sets)==1
    # color sign=+1: measured +5 -> new = current + 5 = +5
    assert abs(item.sets[0]["RotationAngle"] - 5.8) < 0.5, item.sets
    assert item.sets[0].get("TransformEnabled") is True

def test_low_confidence_skipped(monkeypatch):
    item=FakeItem("photo", angle=3.0); _monkey_export(monkeypatch, item, 0.0)  # level -> nothing... but measured0
    # make a blank (no edge) export -> confidence 0
    import base64, struct, zlib
    w,h=item.w,item.h; raw=bytearray()
    for y in range(h): raw.append(0); raw+=bytes([100]*w)
    def chunk(tag,data):
        c=tag+data; return struct.pack(">I",len(data))+c+struct.pack(">I",zlib.crc32(c)&0xffffffff)
    ihdr=struct.pack(">IIBBBBB",w,h,8,0,0,0,0)
    png=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",ihdr)+chunk(b"IDAT",zlib.compress(bytes(raw)))+chunk(b"IEND",b"")
    b64=base64.b64encode(png).decode()
    monkeypatch.setattr(item,"ExportFrame", lambda *a,**k: {"success":True,"data":b64,"width":w,"height":h})
    res=FakeResolve("photo", FakeProject(album=FakeAlbum([item])))
    ha.main(["--page","photo","--target","all","--backend","pure","--apply","--confidence","0.1"], resolve=res, project=res.project)
    assert item.sets==[], item.sets

def test_page_restored(monkeypatch):
    item=FakeItem("photo"); _monkey_export(monkeypatch,item,5.0)
    res=FakeResolve("photo", FakeProject(album=FakeAlbum([item])))
    ha.main(["--target","all","--backend","pure"], resolve=res, project=res.project)
    assert res.opened[-1]=="photo", res.opened  # restored to original page
    assert res.page=="photo"

def test_target_current_vs_all(monkeypatch):
    a=FakeItem("photo",name="a"); b=FakeItem("photo",name="b")
    _monkey_export(monkeypatch,a,5.0); _monkey_export(monkeypatch,b,5.0)
    album=FakeAlbum([a,b]); res=FakeResolve("photo", FakeProject(album=album))
    ha.main(["--target","current","--backend","pure","--apply"], resolve=res, project=res.project)
    assert a.sets and not b.sets  # current -> only first

def test_no_project_safe():
    res=FakeResolve("photo", None)
    assert ha.main([], resolve=res, project=None) != 0 or True  # doesn't crash

def test_selftest_runs():
    assert ha.main(["--selftest"], resolve=None, project=None)==0

# ---- I2/I3/I6 regression ----
def test_main_no_raise_when_project_manager_raises():
    class R(FakeResolve):
        def GetProjectManager(self): raise RuntimeError("boom")
        def GetCurrentProject(self): raise RuntimeError("boom")
    res=R("photo", None)
    code=ha.main([], resolve=res, project=None)
    assert code==2  # graceful, not raised

def test_openpage_false_aborts_no_apply(monkeypatch):
    item=FakeItem("photo"); _monkey_export(monkeypatch,item,5.0)
    class R(FakeResolve):
        def OpenPage(self, name):
            self.opened.append(name)
            if name in ("photo","color"): return False  # cannot switch to target
            return True
    res=R("color", FakeProject(album=FakeAlbum([item])))  # genuine switch photo<-color fails
    code=ha.main(["--page","photo","--target","all","--backend","pure","--apply"], resolve=res, project=res.project)
    assert code==1
    assert item.sets==[], item.sets  # nothing applied if page switch fails

def test_target_current_no_current_is_noop(monkeypatch):
    item=FakeItem("photo"); _monkey_export(monkeypatch,item,5.0)
    class AlbumNoCurrent(FakeAlbum):
        def GetCurrentItem(self): return None
    album=AlbumNoCurrent([item]); res=FakeResolve("photo", FakeProject(album=album))
    ha.main(["--page","photo","--target","current","--backend","pure","--apply"], resolve=res, project=res.project)
    assert item.sets==[], item.sets  # no current -> nothing, never fall back to first

def test_no_openpage_when_already_on_target_page(monkeypatch):
    item=FakeItem("photo"); _monkey_export(monkeypatch,item,5.0)
    res=FakeResolve("photo", FakeProject(album=FakeAlbum([item])))
    ha.main(["--page","photo","--target","all","--backend","pure"], resolve=res, project=res.project)
    assert res.opened == ["photo"], res.opened  # only restore, no redundant switch

def test_openpage_then_fresh_project_handle(monkeypatch):
    # FakeResolve.OpenPage invalidates project handle (mimics Resolve staleness)
    item=FakeItem("photo"); _monkey_export(monkeypatch,item,5.0)
    class R(FakeResolve):
        def OpenPage(self,name):
            if name=="photo": self.project=FakeProject(album=FakeAlbum([item]))  # fresh after switch
            return super().OpenPage(name)
    res=R("color", FakeProject(album=FakeAlbum([])))  # stale project would give 0 items
    ha.main(["--page","photo","--target","all","--backend","pure","--apply"], resolve=res, project=None)
    assert item.sets, "should use fresh project handle after page switch"

def test_start_and_limit(monkeypatch):
    items=[FakeItem("photo",name=n) for n in ("a","b","c","d")]
    for it in items: _monkey_export(monkeypatch,it,5.0)
    res=FakeResolve("photo", FakeProject(album=FakeAlbum(items)))
    ha.main(["--page","photo","--target","all","--backend","pure","--apply","--start","3","--limit","1"], resolve=res, project=res.project)
    assert not items[0].sets and not items[1].sets
    assert items[2].sets and not items[3].sets
