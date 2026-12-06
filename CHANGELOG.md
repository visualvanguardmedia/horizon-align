# Changelog

## 1.1.0 — 2026-12-06

Validated on a real 4,963-photo wedding album (Resolve 21.2.1).

- **New `lsd` backend** (standalone, OpenCV): LSD segments pooled across
  horizontal/vertical tilts, length^1.5-weighted Huber mean, histogram-mode
  agreement penalty on confidence. Mean error 0.005° on synthetic
  Resolve-like exports with known scene/border tilts; 0.0–0.8° on
  hand-labelled representative frames.
- **Border/frame exclusion** in both the LSD and pure backends: segments or
  edges lying on the export frame edge or the black-corner photo border are
  excluded. Previously the dominant long straight edges in an export are
  exactly those borders (at 0° / at the already-applied rotation), biasing
  readings by up to ~13° on frames whose only scene reference is vertical.
- **New `fill_zoom_pass.py`**: computes the minimal cover zoom from each
  photo's *total* rotation and aspect (×1.015 margin), never zooms out,
  preserves manual zoom ratios. Includes an aspect `--probe`.
- Fixed missing `import platform` in `get_resolve()` (broke external
  scripting on Windows).
- Root-cause write-up of the original backend's ~1.7° mean residual
  (0/12 within 0.5° on the post-apply sample): probabilistic Hough sampling
  plus border/frame contamination plus single-class averaging.
- 78 tests.

## 1.0.0 — 2026-12-06 (initial)

- Pure-Python backend (in-Resolve, zero deps), OpenCV Hough backend,
  Photo + Color page glue, dry-run default, `--start/--limit` resume,
  `--compare` harness. Verified rotation signs and transform-included
  exports in throwaway scratch projects; first 143 of 4,963 photos leveled
  on macOS before the Windows continuation above.
