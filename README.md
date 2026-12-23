<p align="center"><img src="image/logo.png" alt="pyLogDigitizer" width="220"></p>
<p align="center">
<a href="https://doi.org/10.5281/zenodo.23832013"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23832013-blue" alt="DOI"></a> <a href="https://github.com/GeoLarryLai/pyLogDigitizer/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-lightgrey" alt="License"></a>
<br>
<a href="https://pypi.org/project/pylogdigitizer/"><img src="https://img.shields.io/badge/python-3.10%2B-lightgrey" alt="Python versions"></a> <a href="https://pypi.org/project/pylogdigitizer/"><img src="https://img.shields.io/pypi/v/pylogdigitizer?color=orange" alt="PyPI version"></a> <a href="https://pepy.tech/projects/pylogdigitizer"><img src="https://img.shields.io/pepy/dt/pylogdigitizer?label=pypi%20downloads&color=orange" alt="PyPI downloads"></a> <a href="https://anaconda.org/conda-forge/pylogdigitizer"><img src="https://img.shields.io/conda/vn/conda-forge/pylogdigitizer?label=conda-forge&color=green" alt="conda-forge version"></a> <a href="https://anaconda.org/conda-forge/pylogdigitizer"><img src="https://img.shields.io/conda/dn/conda-forge/pylogdigitizer?label=conda%20downloads&color=green" alt="conda downloads"></a>
</p>

# pyLogDigitizer

> [!WARNING]
> **pyLogDigitizer** is under active development, and many parts are still experimental and not fully validated. Please use with caution. It is meant for quick assessments and reasonably good LAS output. It is not a replacement for professional digitization services on critical, complex, or poor-quality sheets.

**pyLogDigitizer** is a machine-learning-assisted digitizer that turns well-log image scans and digital-print Portable Document Format (PDF) files into Log ASCII Standard (LAS) files. It finds the tracks, grid and depth numbers, reads the curve header, tells the curves apart (by ink colour on colour scans, by line style or by following each stroke on black-and-white scans) and traces each one. A distorted scan can be straightened so the depth lines sit level and the grid is squared up, and the printed grid can then be cleared. A local browser app lets you check and fix every step, and each well keeps its work in one project file (`<well>.pld`), so a run can be stopped and picked up again. Everything runs on your own computer; nothing is uploaded.

## Installation

Requires Python 3.10 or newer (3.10–3.14 on Windows, Apple Silicon and Intel Macs, and Linux). On Intel Macs running Python 3.14, optical character recognition (OCR) is skipped automatically during install because no `onnxruntime` wheel is published for that combination; the rest of the package works normally and OCR can be added with `pip install onnxruntime rapidocr` once available.

**From PyPI**

```bash
pip install pylogdigitizer
```

or from `conda-forge` repository with `conda`:

```bash
conda install pylogdigitizer
```

**From GitHub** (latest development version)

```bash
pip install git+https://github.com/GeoLarryLai/pyLogDigitizer
```

or, from a local clone:

```bash
git clone https://github.com/GeoLarryLai/pyLogDigitizer
cd pyLogDigitizer
pip install -e .
```

Installing from source builds the Rust tracer and needs a Rust toolchain. Without the Rust part everything still works, only slower.

## Supported input files

The app opens Tagged Image File Format (TIFF), Portable Network Graphics (PNG), Joint Photographic Experts Group (JPEG) and PDF files, plus an optional LAS file as a reference. The Python application programming interface (API) loads TIFF, PNG and JPEG, or any other still image Pillow can open. A scanned (raster) PDF is read from the image on the first page. A digital-print PDF that still has vector curves is read straight from its line drawings (experimental). Multi-page files use only the first page, except vector PDFs, where the page with the curves is found on its own.

Scans from 200 to 400 dots per inch (dpi) are read as they are. Other resolutions (100–1200 dpi) are resampled to 300 dpi automatically, using the dpi stored in the image file or the page size of a scanned PDF. If a file has no usable dpi, 300 dpi is assumed and the app shows a short note.

## What it can do

- Machine-learning assisted: a bundled U-Net (a small neural network) sorts every pixel of a scan into paper, grid, curve or text so tracing follows only curve ink, and deep-learning optical character recognition (OCR) reads curve names and scales from the header. Both are pretrained, run on an ordinary computer with no training per file, and can be retrained on your own scans.
- Read colour image scans and tell the curves apart by ink colour.
- Read black-and-white scans and tell the curves apart by line style (solid, dashed, dotted; thin or thick), or by following more than one stroke in the same track. Line-style recognition looks at width, dash pattern, colour, position and direction together. It is on by default and can be turned off.
- Follow each curve along its own ink. Dashed and dotted lines are followed piece by piece, jumping the small gaps to the next dash or dot of the same line.
- Hybrid tracing (the default): a stiff trace keeps the line on its own curve, and a trace that follows the ink closely takes over where they agree, so sharp spikes are kept but jumps onto a neighbouring curve are not. Only the stretches the first pass is unsure of are traced again.
- Choose how gaps are filled, in three levels: the confident trace only; plus a re-trace of short gaps on the grid-removed image between confident ends (the default); plus an estimated fill (off by default). The LAS gets a source-flag curve for every log that tells which level each sample came from.
- Fix a trace with anchors. Each anchor keeps its own settings (how far it reaches, re-trace or drag, point spacing), so changing one never moves another. Fixes are saved as you go in the well's project file, with undo and redo, and come back when the scan is opened again.
- Find tracks, grid lines and depth numbers on their own, and read curve names and scales from the header.
- Straighten a crooked, sheared or bent raster scan so the depth lines sit level and the grid is squared up (a straight scan can skip this), and even the depth-line spacing.
- On a straightened black-and-white scan, clear the printed grid, including a grid that shears slowly down the hole, without treating a near-vertical curve as a grid line. Curve ink that crosses or runs along a grid line is kept.
- Trace every curve and read off-scale stretches on the backup scale where they wrap back in from the other edge. This happens only when a backup scale is printed in the header, and only when the wrapped piece joins the main curve within half a small grid division (adjustable).
- Name the curves with common industry mnemonics (GR, SP, CALI, SN, LN, RLAT, ILD and others). Names can be edited in the app and in Python, and extra aliases can be added.
- Check and fix everything in a local browser app. If you open a reference LAS, you can check a trace against it (correlation r and root-mean-square error, RMSE) in Check & save before you save. The LAS is used only for that check, not to pick a depth section or to guide the trace.
- Write LAS 2.0 (0.5 ft step by default, or any step you type) with per-curve source-flag curves (`<CURVE>_SRC`), scan Secure Hash Algorithm 256-bit (SHA-256) hash, and tool version in `~Other`, plus figures and an optional comma-separated values (CSV) file. Traces are dense and never smoothed.
- Vector PDFs (curves stored as lines, not pixels) are detected automatically and read straight from the file, with no tracing; mixed PDFs take the header from the PDF text and trace the curves (experimental).

**Limitations**

- Meant for quick assessments and reasonably good LAS output, not as a replacement for professional digitization services on critical, complex, or poor-quality sheets.
- Works best on colour scans, where the ink colour tells the curves apart.
- Black-ink scans have higher uncertainty: there is no colour to guide which stroke belongs to which curve.
- Line style is soft evidence. Where two curves touch or overlap for a long stretch, the trace can follow the wrong line there. Check those places in the app.
- On some black-and-white scans both line styles are found, but a faint dotted curve is still traced along the solid one, or a thick track border is taken for a curve. Check each trace in the app.
- Dashed and dotted curves have more empty samples, because the gaps between dashes or dots are not filled in unless you choose the estimated fill level.
- Gridline removal can leave small bits of a grid line, or remove a short piece of a curve that runs exactly along a grid line.
- Where a curve runs flat along a track edge (clipped, with no backup scale to read it), those depths are written as null.
- Needs a readable header and printed scales; otherwise names and scales are typed in the app.
- Tested on Kansas Geological Survey (KGS) style sheets so far.

## Straightening a skewed scan

**SHUMWAY 4 (KGS).** The lower part of the original scan leans about 1.3°. The app finds the printed grid, straightens the sheet, evens the depth-line spacing (largest move 22.3 px), and clears the grid. A walkthrough of these stages, then the same stages on a second well (EWY Dan 5), then a trace checked against the official LAS, is in the Interactive app section below.

*Data: SHUMWAY 4, Ben C. W. Hyde, Jr. & Isern-Wells, API 15-159-72403, Rice County, Kansas; scan 62975.tif and its LAS, from the [KGS well page](https://chasm.kgs.ku.edu/ords/qualified.well_page.DisplayWell?f_kid=1001280184).*

![SHUMWAY 4 through the straighten stages](image/app_step1_stages_shumway.jpg)
*SHUMWAY 4 (KGS): on a log interval (left), the original sheet, the detected grid (blue depth lines, orange track lines), the sheet straightened with the corrected grid, and depth-line spacing evened; then (centre) the whole original sheet and the whole straightened sheet side by side, with only a few grid lines drawn so the scan stays visible; and (right) a closer look after the printed grid is removed.*

## Examples

**STONE 5-19 (KGS), colour raster.** A triple combo printed by plotting software and stored as pixels only, so every curve is recovered from its coloured ink.

*Data: STONE 5-19, BEREXCO, LLC., API 15-055-22611, Finney County, Kansas; a crop of the colour log scan 600699.tif and its LAS, from the [KGS well page](https://chasm.kgs.ku.edu/ords/qualified.well_page.DisplayWell?f_kid=1054891848).*

![STONE 5-19 auto-detected tracks, grids and traces](image/ex_color_stone_detect.png)
*STONE 5-19 (KGS), 4600–4700 ft: what pyLogDigitizer found on its own — three tracks and the depth column, grid lines, OCR'd header scales, one row per curve (GR 0–150, SP −100 to 100, CALI 6–16; ILD, ILM, SFL 0.2–200 log; NPHI, DPHI 30 to −10; PE 0–20) and eight traced curves in their print colours, next to the raw crop.*

![STONE 5-19 pre-traced vs traced curves](image/ex_color_stone_trace.png)
*STONE 5-19 (KGS): pre-traced ink (the curve's own stroke, cropped to its track) next to the trace for GR, RILD, CNPOR and DPOR, on the same track extent, printed-scale ticks and depth range.*

**Challenging examples: black-and-white ink scans.** The package also does its best on older black-and-white scans, with higher uncertainty, since there is no colour to tell crossing or touching curves apart. Where one curve's dashes are hidden under another curve's stroke, those depths are written as null, never as the other curve's values.

*Data: Chitwood 12, Lion Oil Co., API 15-151-10469, Pratt County, Kansas; scan 260245.tif and its LAS, from the [KGS well page](https://chasm.kgs.ku.edu/ords/qualified.well_page.DisplayWell?f_kid=1001272599).*

| Chitwood 12 (KGS): traced GR on the scan | Chitwood 12 (KGS): digitized GR vs the KGS LAS |
|---|---|
| ![Chitwood 12 scan overlay](image/overlay_scan_chitwood.png) | ![Chitwood 12 QC vs KGS LAS](image/ex_qc_chitwood.png) |

*Chitwood 12 (KGS): traced GR and snapped grid lines drawn on the original scan (left), and the digitized GR against the paired KGS LAS, with a depth plot and a cross-plot (right).*

*Data: USA 'A' 16, Helmerich and Payne, Inc., API 15-055-20536, Finney County, Kansas; a crop of scan 4342.tif and its LAS, from the [KGS well page](https://chasm.kgs.ku.edu/ords/qualified.well_page.DisplayWell?f_kid=1006052147).*

![USA 'A' 16 line styles](image/ex_linestyle_usa.png)
*USA 'A' 16 (KGS), 3900–3960 ft: the 1-bit scan, the curve ink labelled by line style, and the per-curve traces drawn back in their style.*

![USA 'A' 16 line-style traces vs the KGS LAS](image/ex_qc_usa.png)
*USA 'A' 16 (KGS): GR, density porosity and neutron porosity traced by line style (colour) against the KGS LAS (grey), with r and RMSE over the whole log. It works, but less exactly than on a colour scan.*

All example scans and LAS files are from the [Kansas Geological Survey](https://www.kgs.ku.edu/) (details in `example_data/SOURCES.txt`). The source of this material is the Kansas Geological Survey website at http://www.kgs.ku.edu/. All Rights Reserved. Notebook 06 downloads its vector PDF and LAS on demand from the Illinois Basin – Decatur Project (credit: Illinois State Geological Survey, IBDP, U.S. Department of Energy; [doi:10.18141/1854144](https://doi.org/10.18141/1854144); [IBDP dataset license](https://co2datashare.org/view/license/e27b2b34-a3fc-463f-adbf-bd14c83640f4)); they are not stored in the repository, and that example data is for non-commercial use only.

## Interactive app

```bash
pylogdigitizer-app
```

Run it in a folder with your scans (the bundled examples are listed when it is run from a clone of this repository). It opens a local browser app that walks a scan through seven tabs:

1. **Open / Project**: choose a scan and, optionally, a reference LAS. The well's project file (`projects/<well>.pld`) is opened or made here, and fixes saved before come back.
2. **Prepare**: straighten a crooked raster (optional), even the depth-line spacing and clear the printed grid.
3. **Tracks & depth**: check the track borders, grid and depth numbers.
4. **Curves & scales**: the curves found by colour or line style, and the OCR'd header and scales, which can be corrected in place. The curve list is confirmed once per well before tracing.
5. **Trace**: every curve is traced with the hybrid tracer; open *Advanced* only if a curve follows the wrong ink.
6. **Fix**: place anchors, draw along the curve, mark wrapped or empty depths, and pick the gap-fill level. Every fix keeps its own settings and is saved in the project file.
7. **Check & save**: the scan beside the digitized logs at the same depth; save figures, a CSV and the LAS file.

A vector PDF is recognised automatically; the tracing steps are hidden and the app goes to **Check & save**.

![STONE 5-19 colour raster in the local browser app](image/app_demo_stone_color.gif)
*STONE 5-19 (KGS) colour raster in the app: open the scan, check tracks and depth, look at the greyscale scan and switch on the grid and the traced curves, pick GR, check the OCR'd header and scales, trace, then check and save one LAS with every curve at a typed depth step. The analysis wait is sped up.*

![IBDP CCS1 vector PDF in the local browser app](image/app_demo_vector_ccs1.gif)
*IBDP CCS1 vector PDF in the app: the file is recognised as a vector PDF, so tracing is skipped and it goes straight to checking and saving, here against the LAS it was plotted from. The loading wait is sped up.*

![A 0.5.0 walkthrough of the local browser app](image/pyLogDigitizer_0.5.0_app.gif)
*A 0.5.0 walkthrough (captions only, about 57 s): SHUMWAY 4 from the distorted scan to the straightened sheet with the grid corrected, the printed grid removed, the trace along the curve's own ink with its curve anchors turned on, and the check against the official LAS; then the same stages on EWY Dan 5, the two scales of track 2 in the header, two curves in that track told apart by line style, and the LAS file saved; last, a third scan where the app finds a solid line and a dotted line in one track and marks the ink of each. The [walkthrough video](image/pyLogDigitizer_0.5.0_app_720p.mp4) is also in the repository.*

## Project mode

A whole well can also be run from the command line, in stages that can be stopped and resumed (finished stages are not redone):

```bash
pylogdigitizer project W1.pld --scan W1_run1.tif --proposal curves.json   # find tracks, depth and curves; write the proposed curve list
pylogdigitizer project W1.pld --curves curves.json                         # trace, fill gaps, merge and write W1.las with a quality check
pylogdigitizer project W1.pld --status
```

Review and edit the proposed curve list (names and scales) before passing it back; tracing starts only after it is confirmed (or add `--confirm` to accept it as it is). Each curve gets a quality-control (QC) score and grade, with the worst places listed first for review in the app. Settings, hand-edited curve lists and review flags saved by an older notebook editor next to the traces are carried into the project file when the scan is added.

## Batch and curve editor

To digitize many wells in one go, point the batch command at a folder of scans (one scan per well, the file name is the well name):

```bash
pylogdigitizer batch <scan-folder> [--wells …] [--out …] [--redo] [--recursive]
```

Each well gets its own project file and LAS file in `<scan-folder>/digitized` (or the `--out` folder). Wells run one at a time, a well that fails is logged and the run goes on, and wells that are already done are skipped unless you add `--redo`. `--recursive` also looks in sub-folders.

Then check and correct the traced curves in the curve editor, a separate local browser app:

```bash
pylogdigitizer-editor <data-folder>
```

It lists every well project (`.pld`) in the folder and shows one curve at a time over the scan. Choose the layer underneath (the scan as printed, straightened, or grid removed), add dots, voids or wraps where the trace is wrong, and press **Save and update LAS**. Every edit is kept in the project file, and the edited LAS file is written to `edited_las/` in the data folder. The main app's **Fix** tab uses the same view. Text written on a curve is left out of the first automatic trace (blue marks where the trace joins across it), and your own dots may trace through it.

## Notebooks

| Notebook | What it shows |
|---|---|
| [01 · Conventional vs assisted](notebooks/01_conventional_vs_assisted.ipynb) | Black-and-white scans traced fully automatically, then with a few saved clicks. |
| [02 · Kansas ML batch](notebooks/02_kansas_ml_train_batch.ipynb) | Train the optional U-Net cost map on paired KGS wells, batch-digitize and validate. |
| [03 · Train the scan segmenter](notebooks/03_train_scan_segmenter.ipynb) | Optional retraining of the bundled ink segmenter into your own folder. |
| [04 · Colour scan to LAS](notebooks/04_color_scan_to_las.ipynb) | STONE 5-19: ink palette, layout, header, one trace per curve, LAS. |
| [05 · Line styles to LAS](notebooks/05_line_styles_to_las.ipynb) | USA 'A' 16: curves told apart by line style on a black-and-white scan, LAS. |
| [06 · Vector PDF to LAS](notebooks/06_vector_pdf_to_las.ipynb) | IBDP CCS1: a 12-curve vector PDF read without tracing, checked against its LAS. |

## Citation

Lai, L.S.-H. (2026) pyLogDigitizer. *Zenodo*, [https://doi.org/10.5281/zenodo.23832013](https://doi.org/10.5281/zenodo.23832013)

## References

- CIE (2004). *Colorimetry*, 3rd ed. CIE Publication 15.
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability* 1, 281–297.
- Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press.

## License

Code: **AGPL-3.0-or-later**. You are free to use, modify, and share it; anyone distributing modified code or running a modified version as a network service must share its source under the same license.

Third-party notices and data credits: [`NOTICE`](NOTICE).
