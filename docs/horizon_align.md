# Magic Horizon Align — `horizon_align.py`

Auto-levels photos to the horizon in **DaVinci Resolve 21+** on the **Photo page** and **Color page**.
One self-contained Python file. **No external dependencies** for the built-in backend; optional **OpenCV** for a faster, more accurate backend on big batches. **Dry-run by default. Non-destructive.**

## What it does
For each photo / clip it exports one in-memory frame, measures dominant horizon tilt, and sets
`RotationAngle` (+ keeps transform enabled). It's a normal **undoable transform** — `Cmd+Z`, or reset
Rotation Angle to 0, reverts. Nothing is rendered; no media is written to disk. Already-level shots are
skipped; shots with no confident horizon are skipped. Page you were on is restored.

**No built-in Straighten exists in Resolve's scripting API**, so tilt is measured here. (An installed
`Auto Horizon.dctle` was tested: it applies as a node but does **not** reduce horizon tilt — it's a
per-pixel color transform. See `docs/superpowers`.)

## Two ways to run

### A. Inside Resolve (zero install, pure-Python backend)
Put `horizon_align.py` in Resolve's Scripts folder, e.g. macOS:
`~/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Utility/`
Then **Workspace → Scripts → horizon_align**. Inside Resolve there's no cv2, so it uses pure-Python.
Run `--selftest` to sanity-check. *(Inside Resolve, args are limited; see "Inside Resolve" note.)*

### B. Standalone external Python (RECOMMENDED for hundreds of shots; OpenCV)
- **Preferences → System → General → External scripting using = Local** (restart Resolve).
- Use a Python that has OpenCV: `python3 -m pip install opencv-python numpy` (system Python).
- `python3 horizon_align.py ...` (it finds Resolve + `DaVinciResolveScript` automatically; override
  `RESOLVE_SCRIPT_API` / `RESOLVE_SCRIPT_LIB` if needed).

## Recommended run for a large batch (hundreds of shots)
```bash
# 0. back up / save your project first. External scripting = Local.

# 1. (optional) which backend wins on YOUR shots? read-only:
python3 horizon_align.py --page photo --target all --compare --sample 20

# 2. DRY-RUN everything (read-only). Review angles, confidence, SKIP list:
python3 horizon_align.py --page photo --target all --backend opencv > dryrun.txt

# 3. APPLY (writes RotationAngle only). Skipped shots untouched:
python3 horizon_align.py --page photo --target all --backend opencv --apply
```
**For hundreds, use `--backend opencv` standalone.** On real photos it was ~24× faster and gave higher
confidence + sensible angles vs pure-Python in testing. `--backend auto` uses OpenCV if importable,
else pure. `--backend pure` forces zero-dependency.

## Flags
- `--page auto|photo|color` (default auto → current page; `photo`=Photo page, `color`=Color page)
- `--target all|current` (all photos in album / all video clips across video tracks; or current item)
- `--apply` (write; **default is dry-run**)
- `--backend auto|pure|opencv|lsd` (use `lsd` for large batches)
- `--compare` + `--sample N` (read-only accuracy/speed table, nothing applied)
- `--max-tilt DEG` (search range; default 20)
- `--confidence F` (min confidence to apply; default 0.15)
- `--min-angle DEG` (treat |tilt| below as already level; default 0.10)
- `--max-dimension PX` (analysis frame cap; default 512)
- `--fill` (scale up slightly to hide black corners; default off)
- `--verbose`, `--json`, `--selftest`

## Backends ("give both a shot")
- **pure** — pure-Python PNG decode + restricted-Hough horizon. Zero deps. Runs inside Resolve.
  Great on clean images; slower + lower-confidence on busy photos. 
- **opencv** — `cv2.Canny` + `cv2.HoughLinesP`, length-weighted. Fast + robust. Needs `opencv-python`.
  ⚠️ Superseded for batch work: HoughLinesP is probabilistic, and its segments along the
  export frame edges / rotated-photo border bias readings (see the LSD notes below). On a
  representative wedding frame it read −9.9° where the scene is ≈ −1.5°.
- **lsd** (recommended for large batches, added 2026-12-06) — `cv2.createLineSegmentDetector`
  (deterministic), segments pooled across horizontal + vertical tilts and combined with a
  length^1.5-weighted Huber mean (c=3°). Segments lying along the export frame edge or the
  black-corner photo border are excluded first — those sit at exactly 0° / exactly the
  already-applied rotation and otherwise dominate the pooled length (measured bias up to
  ~13° on a frame whose only scene reference is a vertical wall corner). If the histogram
  mode and the Huber mean disagree by >3° (multimodal/junky, e.g. diamond-tile patterns),
  confidence is penalised ×0.25 so the frame is skipped instead of mis-rotated.
  Confidence = inlier (<3°) segment length / (3 × image diagonal).
  Validation: synthetic Resolve-like exports with known scene/border tilts → mean error
  0.005°; hand-labelled representative frames → errors 0.0–0.8°; adversarial diamond-tile
  tub frames mostly skip at low confidence (listed in the run log for manual review).
- `--compare` prints a table (n, scored, mean_err, max_err, %within 0.5°/1°, skipped) for both.
- Falls back to pure if OpenCV is unavailable; never crashes a batch.
- `--backend auto` still means OpenCV-if-present; pass `--backend lsd` explicitly for batches.

## Rotation sign (verified empirically in throwaway projects)
Output frames already include current rotation. Adding ΔR shifts measured tilt oppositely:
- **Color page:** `new = current + measured` (`COLOR_CORRECTION_SIGN=+1`)
- **Photo page:** `new = current − measured` (`PHOTO_CORRECTION_SIGN=-1`)
One application converges (re-measured ≈ 0 on both pages). `RotationAngle` clamped [-360, 360].

## Inside Resolve note
Run as `main()` with no args (uses injected `resolve`/`project`, current page; dry-run; pure backend;
`--apply`/flags are for standalone mode). For the full flag set, use standalone external mode.

## Safety
Non-destructive `SetProperties`; checks every return; per-item try/except; never raises in a batch;
reads current values first; restores page; dry-run default; no rendering; no file output by default.
