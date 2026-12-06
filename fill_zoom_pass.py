#!/usr/bin/env python3
"""Fill-zoom pass: after rotation leveling, zoom each rotated photo just
enough that no black corners remain in the frame.

For every photo with non-zero total RotationAngle R and displayed aspect
w:h, the minimal uniform scale covering the frame is
compute_fill_zoom(R, w, h, 1.0) from horizon_align. Desired zoom =
current zoom scaled up (never down) to at least that, times a safety
margin (default 1.015) to avoid hairline slivers from rounding.
Manual zooms larger than the minimum are preserved; anisotropic manual
zoom ratios are preserved (both axes scaled by the same factor).

Aspect: from the photo's media-pool Resolution, swapped when Resolve's
ImageOrientation indicates a quarter-turn (1 or 3). VERIFY against export
aspects on a sample before applying (see --probe).

Dry-run by default. --apply writes ZoomX/ZoomY (uniform scale factor only).
Run AFTER the rotation leveling run completes. Logs every change.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import horizon_align as ha

def displayed_aspect(item, props):
    """(w, h) displayed aspect from media-pool resolution.

    Verified by probe against actual exports: Resolve's Resolution property
    is already display-oriented (portrait photos report e.g. 4672x7008 with
    ImageOrientation=3), so NO orientation swap must be applied.
    """
    try:
        mpi = item.GetMediaPoolItem()
        res = mpi.GetClipProperty("Resolution") if mpi is not None else None
    except Exception:
        res = None
    if res and "x" in str(res):
        try:
            rw, rh = [float(v) for v in str(res).split("x")[:2]]
            if rw > 0 and rh > 0:
                return rw, rh
        except Exception:
            pass
    return None

def desired_zoom(rot, zx, zy, w, h, margin=1.015):
    """Return (new_zx, new_zy) or None if no change needed."""
    if not math.isfinite(rot) or abs(rot) < 1e-9:
        return None
    s_abs = ha.compute_fill_zoom(rot, w, h, 1.0) * margin
    zmin = min(zx, zy)
    if zmin <= 0 or not math.isfinite(zmin):
        return None
    if s_abs <= zmin * 1.001:
        return None
    f = s_abs / zmin
    return (zx * f, zy * f)

def probe():
    res = ha.get_resolve()
    proj = res.GetProjectManager().GetCurrentProject()
    lst = proj.GetCurrentPhotoAlbum().GetPhotoList() or []
    print("probe: comparing resolution-derived aspect vs export aspect")
    for idx in (0, 5, 143, 200, 1000, 2000, 3000, 4000):
        if idx >= len(lst):
            continue
        it = lst[idx]
        props = it.GetProperties() or {}
        asp = displayed_aspect(it, props)
        dec = ha.decode_export_frame(ha.export_frame_b64(it, "photo", 512))
        exp = (dec[0], dec[1]) if dec else None
        ok = None
        if asp and exp:
            ok = abs((asp[0]/asp[1]) - (exp[0]/exp[1])) < 0.02
        print("  pos %d %s orient=%s resolution-aspect=%s export=%s match=%s" % (
            idx+1, it.GetName(), props.get("ImageOrientation"), asp, exp, ok))
    return 0

def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="fill_zoom_pass")
    p.add_argument("--apply", action="store_true", help="write ZoomX/ZoomY (default dry-run)")
    p.add_argument("--margin", type=float, default=1.015)
    p.add_argument("--probe", action="store_true", help="compare aspect derivations, then exit")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)
    if args.probe:
        return probe()
    res = ha.get_resolve()
    proj = res.GetProjectManager().GetCurrentProject()
    lst = proj.GetCurrentPhotoAlbum().GetPhotoList() or []
    start = max(1, args.start)
    work = lst[start-1:]
    if args.limit > 0:
        work = work[:args.limit]
    print("fill-zoom pass: items=%d (from %d) margin=%.3f mode=%s" % (
        len(work), start, args.margin, "APPLY" if args.apply else "DRY-RUN"), flush=True)
    n_rot = n_changed = n_nochange = n_noasp = 0
    for i, it in enumerate(work, start):
        props = it.GetProperties() or {}
        rot = props.get("RotationAngle", 0.0) or 0.0
        if abs(float(rot)) < 1e-9:
            continue
        n_rot += 1
        zx = float(props.get("ZoomX", 1.0) or 1.0)
        zy = float(props.get("ZoomY", 1.0) or 1.0)
        asp = displayed_aspect(it, props)
        if asp is None:
            n_noasp += 1
            print("  [%d] %s NO-ASPECT rot=%+.3f" % (i, it.GetName(), rot), flush=True)
            continue
        dz = desired_zoom(float(rot), zx, zy, asp[0], asp[1], margin=args.margin)
        if dz is None:
            n_nochange += 1
            continue
        n_changed += 1
        print("  [%d] %s rot=%+.3f zoom=(%.3f,%.3f) -> (%.3f,%.3f) %s" % (
            i, it.GetName(), rot, zx, zy, dz[0], dz[1],
            "APPLIED" if args.apply else "would"), flush=True)
        if args.apply:
            ok = ha.set_zoom(it, dz[0], dz[1])
            if not ok:
                print("    WARNING set_zoom returned False", flush=True)
    print("-" * 60)
    print("summary: %d rotated, %d would-change/changed, %d already-filled, %d no-aspect" % (
        n_rot, n_changed, n_nochange, n_noasp))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
