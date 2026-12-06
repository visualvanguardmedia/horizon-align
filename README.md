# Horizon Align for DaVinci Resolve

**Magic horizon auto-leveling for DaVinci Resolve 21+ Photo + Color pages.**

Exports one in-memory frame per photo/clip, measures the dominant horizon
tilt (LSD line segments, pooled + robustly averaged, with the export frame /
rotated-photo border excluded), and writes a non-destructive `RotationAngle`
correction. A companion pass (`fill_zoom_pass.py`) then zooms each rotated
photo just enough that no black corners remain in the frame.

Developed and validated on a real 4,963-photo wedding album
(`Full Day Wedding Day Raw`, Resolve 21.2.1 Studio).

## Features

- **Photo page and Color page**, all items or current item only
- **Dry-run by default** — applying (`--apply`) is always explicit
- **Non-destructive**: only `RotationAngle` (and optionally `ZoomX/Y`) is
  written; undo with Cmd/Ctrl+Z or reset the angle
- **Resume support**: `--start N --limit M` for chunked runs over thousands
  of photos, with a per-item log you can re-check before resuming
- **Confidence gating**: frames with no reliable horizon (close-up portraits,
  busy/dark scenes, competing textures) are skipped and reported, never
  given a garbage rotation
- **Border-aware detection**: segments lying on the export frame edge or on
  the black-corner border of an already-rotated photo are excluded — without
  this, the detector measures the border (0° / the applied rotation) instead
  of the scene. This was the root cause of ~1.7° mean residuals in the
  original Hough-based version.
- **Fill zoom**: minimal cover scale per photo (from its *total* rotation and
  aspect) × 1.015 safety margin; manual zooms are never reduced

## Install

### Option A — Magic Script inside Resolve (quick, conservative)

No dependencies. Uses the built-in pure-Python backend (Resolve's embedded
Python has no OpenCV), which is accurate on clean images but conservatively
skips most busy real photos at the default confidence threshold — see
[Backends](#backends) below. Best for occasional single-photo straightening.

1. Copy `horizon_align.py` into Resolve's Utility scripts folder:
   - **Windows:** `%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Utility\`
   - **macOS:** `~/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Utility/`
   - **Linux:** `~/.local/share/DaVinciResolve/Fusion/Scripts/Utility/`
2. In Resolve: **Workspace → Scripts → horizon_align**
3. It runs dry-run with default settings inside Resolve (current page,
   current photo/clip set). Edit the `main()` call at the bottom of the file
   to tweak arguments for interactive use.

### Option B — Standalone CLI (recommended for batches)

Uses OpenCV's LSD detector (`--backend lsd`) — the path used for the
4,963-photo production run (~0.5–0.8 s/photo at 512 px analysis size).

```bash
python3 -m pip install -r requirements.txt   # or: pip install .
```

Then, with Resolve open on the correct project/page/album:

```bash
# 0. Resolve → Preferences → System → General → External scripting = Local (then restart Resolve)

# 1. Sanity checks (no Resolve needed for selftest)
python3 horizon_align.py --selftest

# 2. Dry-run a slice first and review the log
python3 horizon_align.py --page photo --target all --backend lsd --start 144 --limit 5 --verbose

# 3. Apply in chunks, saving the project between chunks
python3 horizon_align.py --page photo --target all --backend lsd --apply --start 144 --limit 500 >> run_144_643.txt 2>&1
# …in Resolve: File → Save Project… then continue with the next chunk

# 4. Fill the black corners (dry-run by default)
python3 fill_zoom_pass.py --probe     # verifies aspect derivation on your system
python3 fill_zoom_pass.py             # dry-run, review the log
python3 fill_zoom_pass.py --apply     # writes ZoomX/ZoomY only
```

> ⚠️ **Before any batch:** File → Save Project, open the intended
> project/page/album, and don't switch projects or albums mid-run.
> `--start N` is the 1-based position in the *current* album/timeline list —
> verify the boundary photo name in your dry-run log before resuming.

## Usage

```
horizon_align.py [--page auto|photo|color] [--target all|current]
                 [--backend auto|pure|opencv|lsd] [--apply]
                 [--start N] [--limit N] [--max-tilt DEG]
                 [--confidence F] [--min-angle DEG]
                 [--max-dimension PX] [--fill] [--compare [--sample N]]
                 [--verbose] [--json] [--selftest]
```

- `--page photo` — Photo page, current album (`--target all` = whole album)
- `--page color` — Color page, current timeline's video items
- `--confidence F` — minimum detector confidence to apply (default 0.15;
  backend-specific scale, see Backends)
- `--min-angle DEG` — treat |tilt| below this as already level (default 0.10)
- `--fill` — also scale up to hide black corners during the same pass
  (based on the measured correction; for multi-pass work prefer the
  dedicated `fill_zoom_pass.py`, which uses the *total* rotation)
- `--compare` — read-only backend comparison on a sample

`fill_zoom_pass.py [--apply] [--margin F] [--start N] [--limit N] [--probe]`
operates on the Photo page album: for every photo with non-zero rotation it
computes the minimal cover zoom and writes `ZoomX/ZoomY` (never zooming out,
preserving manual zoom ratios).

## Backends

| Backend | Where it runs | How it works | Notes |
|---|---|---|---|
| `lsd` | Standalone (needs OpenCV) | LSD segments → border/frame segments excluded → horiz+vert tilts pooled → length^1.5-weighted Huber mean; mode-agreement confidence penalty | **Recommended for batches.** Mean error 0.005° on synthetic Resolve-like exports with known scene/border tilts; 0.0–0.8° on hand-labelled real frames. Adversarial textures (e.g. diamond-tile walls) mostly skip at low confidence. |
| `opencv` | Standalone | Canny + probabilistic HoughLinesP, length-weighted mean of one orientation class | Legacy. Probabilistic sampling + frame/border bias: measured −9.9° on a near-level representative frame. Kept for comparison. |
| `pure` | Anywhere (zero deps) | Pure-Python PNG decode + Sobel + restricted Hough; black-background border edges excluded | The in-Resolve fallback. Confidence is a Hough-concentration scale that reads ~0.02–0.05 on busy real photos, so at the default threshold it safely skips most real frames; accurate on clean/synthetic images. |
| `auto` | — | OpenCV backend if importable, else pure | Does **not** auto-select LSD; pass `--backend lsd` explicitly. |

Full design notes, validation history, and the production runbook:
[`docs/horizon_align.md`](docs/horizon_align.md).

## Safety & limitations

- Dry-run is the default everywhere; the only writes are `RotationAngle`
  and (with `--fill` / in the zoom pass) `ZoomX/ZoomY` on the intended page.
- Rotation sign per page is verified empirically (Photo: `new = current −
  measured`; Color: `new = current + measured`) and exported frames include
  the current transform.
- Classical line detection has limits:±0.5° is achievable on typical frames
  with real horizontals/verticals; close-up portraits with no horizon,
  intentional dutch-angle/artistic tilts, and fine competing textures may be
  skipped (low confidence) or land ±2–5° off. Always review the dry-run log
  and keep a skip/outlier list for manual review on large batches.
- No rendering and no media files are written; logs only.

## Development

```bash
python3 -m pip install pytest opencv-python numpy
python3 -m pytest tests -q
python3 horizon_align.py --selftest
```

Single-file design is intentional: `horizon_align.py` has **zero required
third-party imports** (OpenCV/NumPy are imported lazily, only for the
`opencv`/`lsd` backends), so the identical file runs inside Resolve's
embedded Python and standalone. Tested with Python 3.11 + OpenCV 5.x
standalone; Resolve-side testing used Resolve 21.2.1.

Regression tests include synthetic Resolve-like exports with independently
known scene tilt and border tilt. Hand-labelled real-photo fixture tests
were used during development but are not shipped here — the fixture frames
are crops of a client's wedding photos and must not be published.

## License

MIT — see [LICENSE](LICENSE).
