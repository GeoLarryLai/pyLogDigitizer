# pyLogDigitizer

pyLogDigitizer is a machine-learning-assisted digitizer that turns well-log image scans (TIFF, PNG, JPEG or a scanned PDF) and digital-print PDFs into LAS (Log ASCII Standard) files. A bundled U-Net classifies each scan pixel as paper, grid, curve, or text, and deep-learning optical character recognition (OCR) reads curve names and scales from the header. It finds the tracks, grid and depth numbers, tells the curves apart (by ink colour on colour raster scans, by line style or by following each stroke on black-and-white scans) and traces each one. Off-scale values are read on the backup scale where the overflow wraps back in from the opposite edge, and written as null otherwise. A distorted scan can be straightened so the depth lines sit level and the grid is squared up, and the printed grid can then be cleared. It first tells whether a file is an image scan, a vector PDF or a mixed file; digital-print PDFs that still carry vector curves are read exactly, without tracing (experimental).

Line-style recognition (solid, dashed, dotted) is on by default and can be turned off. Hybrid tracing is the default: it keeps sharp spikes but not jumps onto a neighbouring curve. Gaps can be left empty, re-traced on the grid-removed image (the default), or also estimated, and every LAS log gets a source-flag curve. An off-scale stretch is read on the backup scale only when the header prints one and the wrapped piece joins the main curve. Curves are named with common industry mnemonics (for example GR, SP, SN, LN, RLAT, ILD); the names can be edited and extra aliases added.

A local browser app in seven tabs (Open / Project, Prepare, Tracks & depth, Curves & scales, Trace, Trace & fix, Check & save) supports review and correction with anchors that each keep their own settings, before LAS 2.0 export at 0.5 ft by default, or any depth step you type. It is meant for quick assessments and reasonably good LAS output, not as a replacement for professional digitization services on critical, complex, or poor-quality sheets. It works best on colour scans; black-ink scans carry higher uncertainty. Each well keeps its work and fixes in one project file (.pld), and a command-line project mode runs a whole well in resumable stages. A batch command digitizes a folder of scans, and a separate curve editor checks and corrects each traced curve. All processing remains on the user's own computer.

**Caution:** The package is under active development. Many parts are experimental and not fully validated; review overlays and exported curves before using the results.

Installation details, examples, and notebooks are in the [GitHub repository](https://github.com/GeoLarryLai/pyLogDigitizer).

Citation: Lai, L. S.-H. (2026). pyLogDigitizer. [Zenodo](https://doi.org/10.5281/zenodo.23832013).

License: AGPL-3.0-or-later. You are free to use, modify, and share it; anyone distributing modified code or running a modified version as a network service must share its source under the same license.

Third-party credits are recorded in NOTICE.
