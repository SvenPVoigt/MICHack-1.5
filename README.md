# Sub-diffraction photoluminescence prediction from correlated AFM / tr-EFM / SKPM maps (MICHack task 1.5)

Team: `Maximal Intelligence`

**Headline (nested protocol: registration and model selection use training PL pixels only; real data, 5-fold buffered spatial cross-validation at PL resolution, one field, no ground truth at AFM resolution):** linear regression on topography predicts held-out PL with R² 0.42 / RMSE 81.2 counts. **Our MLP ensemble shows no clear improvement over it:** R² 0.44 / RMSE 80.1, difference +0.016 (95 % spatial block-bootstrap interval on fixed predictions −0.047 to +0.073; it wins 2 of 5 folds). Adding the tr-EFM features, or all ten channels, lowers pooled ridge R² from 0.43 to 0.23, largely in the last stripe. The earlier figure of 0.52 vs 0.47 came from a protocol that fitted the registration on all pixels and tuned the model on the scored folds; it is kept below only as a labelled comparison.

## Problem
Challenge by **Rajiv Giridharagopal** (University of Washington): predict a photoluminescence (PL) map of a halide-perovskite film at AFM resolution from co-located AFM topography, time-resolved electrostatic force microscopy (tr-EFM), scanning Kelvin probe microscopy (SKPM) and phase maps. The measured PL is diffraction-limited (0.5 µm pixels, PSF σ about 0.6 µm). The challenge's Expected output: registered PL and AFM data, predicted sub-diffraction PL maps, ideally with uncertainty. The challenge text also hopes that the time-dependent AFM data help (a motivation, not a listed output).

## Data (not shipped)
- Zenodo record **10.5281/zenodo.24968106**, "Time-Resolved Electrostatic Force Microscopy and Photoluminescence Data" (Giridharagopal, Breshears, Ginger), licence **CC BY 4.0**, about 14 GB. Derived from Breshears et al., *ACS Nano* 19, 27395–27405 (2025), doi:10.1021/acsnano.5c05425.
- Download the record and point `DATA_DIR` at the folder that contains `topo.npy`, `tfp.npy`, `shift.npy`, `wrinkle_region_kpfm.ibw`, `instfreq.npy`, `wrinkle705_00.h5`, the PL files and the TRPL histograms.
- None of the source files is in this repository. `predictions/` and `cache/` hold arrays derived from the CC BY 4.0 data above (https://creativecommons.org/licenses/by/4.0/; credit: the dataset authors). Two of them contain measured values unchanged: `PL_measured` in `pl_pixels_oof_predictions.csv` and `pl_pixels_leakfree_oof.csv` (668 and 669 raw PL pixel values) and `raw_shift` in `afm_registered_channels.npz` (equal to `shift.npy`). These extracts stay under CC BY 4.0, not under this repository's MIT licence.

## Method
1. **Registration.** KPFM scan → tr-EFM grid by template matching on topography (NCC 0.979). PL → AFM by a similarity transform (rotation, scale, offset) plus a Gaussian PSF, fitted by maximising R² of PL against PSF-blurred topography + a linear illumination plane (R² 0.61). Starting frame: the organiser's convention (flip + 95° rotation, ROI crop). Details and the alternative-channel check: [`predictions/REGISTRATION.md`](predictions/REGISTRATION.md).
2. **Features** on the 64 × 128 grid (156 nm px): topography, its gradient, its Laplacian-of-Gaussian; tFP, frequency shift, two tr-EFM transient summaries (PCA score, recovery time); SKPM potential; phase; amplitude.
3. **Forward model.** A per-pixel model f(features) gives a map at AFM resolution; it is blurred with the fitted PSF (convolved with the 0.5 µm pixel box) and sampled at the PL pixel centres. Models are trained *through* this forward model against measured PL. Primary model: ensemble of small MLPs on the 3 topography features (8 members per cross-validation fold, which is what the scores below measure; 16 members fitted on all PL pixels for the shipped maps, whose blurred version is therefore in-sample). Baselines: constant mean, linear regression on topography, ridge, all-channel linear/ridge/MLP/3×3 CNN, interpolated measured PL.
4. **Evaluation.** 5-fold spatial cross-validation: the 20 µm field is cut into five 4 µm stripes along x; training pixels are > 1.5 µm from the test stripe; 668 PL pixels in total. R² and RMSE (raw counts) pooled over held-out pixels.

## Results
**Evaluated on: real data, 5-fold spatial cross-validation at PL (diffraction-limited) resolution through the PSF forward model; no ground truth at AFM resolution.**

### Headline: nested protocol (`src/leakfree_cv.py` → `results/leakfree_cv.json`, `predictions/pl_pixels_leakfree_oof.csv`)
Folds are assigned from a prior geometry that uses no PL values (organiser frame, nominal 0.5 µm per PL pixel). For each fold the registration and PSF width are re-fitted on the training PL pixels only. MLP width (4, 8 or 32 hidden units) and training steps (100, 300 or 1000) are chosen per fold by an inner leave-one-stripe-out cross-validation over the training stripes, with the registration re-fitted for every inner split as well. The grid was fixed for this re-analysis, after exploratory work on the same field had settled on 8 hidden units / 300 steps, so it is not a pre-registered choice. AFM features are standardised over the whole AFM field (no PL values involved). 669 held-out PL pixels (128 / 140 / 138 / 138 / 125 per fold); a pixel is scored if it lies in the stripe in the prior geometry and at least 0.6 µm inside the field under that fold's registration.

| Method | R² ↑ | RMSE (counts) ↓ | R² per fold |
|---|---|---|---|
| Ridge, 3 topography features | 0.43 | 80.3 | −0.36 / 0.38 / 0.56 / 0.08 / 0.19 |
| **Linear regression, topography (baseline)** | **0.42** | **81.2** | −0.83 / 0.28 / 0.58 / 0.22 / 0.43 |
| **MLP ensemble, 3 topography features, nested selection (our model)** | **0.44** | **80.1** | −0.53 / 0.38 / 0.58 / 0.10 / 0.31 |
| Ridge, topography + tr-EFM | 0.23 | 93.7 | −0.28 / 0.19 / 0.48 / 0.12 / −1.01 |
| Ridge, all 10 channels | 0.23 | 93.7 | −0.16 / 0.20 / 0.48 / 0.03 / −1.04 |
| MLP ensemble, all channels (fixed 8 hidden, 300 steps; not nested) | 0.15 | 98.2 | −0.75 / 0.24 / 0.51 / −0.07 / −1.13 |
| Constant train mean | −0.22 | 117.8 | |

Paired differences in pooled R² with 95 % spatial block-bootstrap intervals (2 × 2 µm blocks, fixed predictions, one field; no retraining uncertainty, and the five folds are not independent replicates):

| Comparison | ΔR² | ΔRMSE (counts) | 95 % interval of ΔR² | folds won |
|---|---|---|---|---|
| MLP (nested) − linear topography | +0.016 | −1.1 | −0.047 to +0.073 | 2 of 5 |
| MLP (nested) − ridge topography | +0.004 | −0.3 | −0.018 to +0.027 | 3 of 5 |
| Ridge all channels − ridge topography | −0.204 | +13.3 | −0.413 to −0.070 | 1 of 5 |
| Ridge topography + tr-EFM − ridge topography | −0.204 | +13.3 | −0.413 to −0.066 | 2 of 5 |

**No clear improvement of the MLP over linear regression on topography in this field:** both intervals include zero. The nested selection picked 8 hidden units / 300 steps in two folds and 32 hidden units / 100 steps in three. The MLP with the fixed setting (8 hidden, 300 steps) scores 0.44 / 79.5 under per-fold registration, but that setting was tuned on the scored folds. The first stripe is negative for every method. What remains imperfect: the buffer is 1.5 µm in the prior geometry (1.30 to 1.55 µm in x after per-fold registration), and the Gaussian optical footprints of nearby training and test pixels still overlap (statistical dependence, not use of test PL values); the registration search has no physical bounds.

### Comparison only: non-nested protocol (`src/main.py` → `results/results.json`), optimistic
Registration and PSF width fitted once on all 668 PL pixels (including test stripes); MLP size (8 hidden, 300 steps) chosen on these same folds.

| Method | R² | RMSE (counts) |
|---|---|---|
| MLP ensemble, 3 topography features | 0.52 | 73.1 |
| Ridge, 3 topography features | 0.49 | 75.4 |
| Linear regression, topography | 0.47 | 77.1 |
| Linear OLS, all 10 channels | 0.38 | 83.3 |
| Ridge, all 10 channels | 0.35 | 85.1 |
| MLP ensemble, all channels | 0.29 | 89.2 |
| Constant train mean | −0.22 | 116.8 |
| Interpolated measured PL | −0.33 | 121.9 |
| 3×3 CNN ensemble, all channels | −1.29 | 159.6 |

Per-fold R², MLP vs linear topography: −0.34 / 0.46 / 0.62 / 0.32 / 0.43 vs −0.76 / 0.42 / 0.61 / 0.29 / 0.44.

What this does and does not show:
- **No clear gain from the MLP.** Under the nested protocol the MLP is level with linear regression (difference +0.016, interval −0.047 to +0.073). Under the non-nested protocol it appeared ahead by +0.054 (interval −0.001 to +0.107, `results/extra_checks.json`); that apparent gain did not persist. All scores are within one field of one sample.
- **The time-dependent AFM data did not help.** The challenge hoped they would; here they did not. Under the nested protocol, adding only the tr-EFM features to topography lowers pooled ridge R² from 0.43 to 0.23 (interval of the difference −0.413 to −0.066), and all ten channels (tr-EFM, SKPM potential, phase, amplitude) also give 0.23 (−0.413 to −0.070). Most of the loss is in the last stripe (per-fold R² about −1.0 against 0.19), and each addition wins only 1 or 2 of 5 folds, so we cannot attribute separate harm to SKPM or phase. Earlier protocol: all-channel MLP 0.29, ridge 0.35, topography + tr-EFM ridge 0.34 against 0.49 (`results/extra_checks.json`). The tr-EFM maps show an excursion at the right edge of the scan (x > 17.5 µm), but it does not account for the loss: in a separate 4-fold ridge test on the field cropped to x < 16 µm, all channels still score 0.42 against 0.58 for topography. The cause is not identified.
- **tr-EFM provenance.** The two processed tFP maps supplied with the dataset disagree: `tfp.npy` against the tFP stored in the HDF5 gives r ≈ 0 (`results/source_trefm_provenance.json`). Dip depths correlate (r = 0.995) although they differ about sixfold in scale. We did not re-derive tFP from the raw deflection. So the negative result holds for the organiser-processed files only; it is **not established** whether it reflects physics or processing.
- **The AFM-resolution map** (`predictions/PL_pred_highres_mean.npy`) is **model output, unvalidated**. Its "sub-diffraction" detail is inherited from topography; it is checked only after blurring back to PL resolution, and that check was made on separately fitted fold models, not on the shipped full-fit map. The shipped map uses the global registration and the 8-hidden / 300-step setting (16 members, all PL pixels); `fullfit_mlp_forward` in `pl_pixels_oof_predictions.csv` is its in-sample forward projection.
- **Uncertainty is unreliable** (same evaluation label; exact per-fold intervals, each with its own fold's noise term). Nested protocol: held-out coverage 39 / 55 / 80 / 88 % at nominal 50 / 68 / 90 / 95 %; at nominal 90 % the five stripes cover 64 / 84 / 86 / 82 / 85 %; the ensemble std does not rank errors (Spearman 0.00). Earlier protocol: 42 / 60 / 85 / 91 % pooled and 70 / 90 / 89 / 88 / 85 % per stripe at nominal 90 % (Spearman 0.00). These intervals were tested at PL resolution only. The AFM-resolution std map is the spread of the full-fit members without the noise term and is not calibrated.
- **TRPL / lifetime.** The six time-resolved PL traces were used only descriptively: stretched-exponential ⟨τ⟩ 12.3–15.0 ns; no significant correlation at n = 6 (tFP Pearson 0.69, p = 0.13, resting on one spot; spot coordinates from the support-repository CSV, which differ from those in the dataset description). PL lifetime was **not** predicted; there is no lifetime map.

Figures: `figures/model_schematic.png`, `model_registered_channels.png`, `model_prediction_maps.png`, `model_cv_comparison.png`, `model_heldout_errors.png`, `model_limitations.png`, `model_lifetime.png`, `source_trefm_provenance.png`.

## Expected output: met / partly / unmet
| Item | Status | Note |
|---|---|---|
| Registered PL and AFM data | **partly met** | Fitted and shipped with metadata (`predictions/REGISTRATION.md`, `registration.json`). No fiducials, so absolute geometric accuracy is unknown. Stability of the fitted offsets over five training-fold refits: SD 0.30 µm in x, 0.40 µm in y, 1.0° in rotation, 1.6 % in scale (`results/leakfree_cv.json`). |
| Predicted sub-diffraction PL maps | **partly met** | AFM-resolution map exists (156 nm px), but is checked only after blurring to PL resolution, where it shows no clear improvement over linear regression on topography; only separately fitted fold models were scored, not the shipped map. Fine structure unvalidated. |
| Uncertainty estimates ("ideally") | **partly met, unreliable** | Ensemble std + residual noise; under-covers; std does not rank errors. |
| Use of time-dependent AFM (tr-EFM) | tried, **did not help** | Makes held-out prediction worse. |
| PL lifetime / TRPL at a few pixels | used descriptively only | 6 traces fitted; no lifetime map. |

## Repository contents
- `src/` – `common.py` (loaders, registration, forward model), `leakfree_cv.py` (**headline protocol**: per-fold registration, nested model selection, exact coverage → `results/leakfree_cv.json`), `main.py` (global registration, features, non-nested-protocol CV, shipped maps, `results/results.json`), `extra_checks.py`, `reregister_channels.py` (alternative-channel registration check), `make_figures.py`.
- `predictions/` – Expected-output artefacts: `afm_registered_channels.npz`, `PL_registered_on_AFM_grid.npy`, `REGISTRATION.md`, `registration.json`; predicted maps `PL_pred_highres_mean.npy` / `_std.npy` / `_members.npy` (16 members) / `_ridge.npy` / `_mean_allchannels_mlp.npy` (all 64 × 128, raw PL counts, same grid); `pl_pixels_leakfree_oof.csv` (headline held-out predictions per PL pixel), `pl_pixels_oof_predictions.csv` (non-nested protocol); `trpl_lifetimes.csv`.
- `results/` – `leakfree_cv.json` (headline), `results.json` (non-nested protocol, registration, TRPL), `extra_checks.json` and the sidecars `model_extra_numbers.json`, `source_trefm_provenance.json`.
- `cache/trefm.npz` – tr-EFM transient features (derived from `instfreq.npy`); lets `./run.sh figures` work without the data.

## How to run
Tested with Python 3.11.
```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
DATA_DIR=/path/to/zenodo_24968106 ./run.sh      # main.py -> reregister_channels.py -> extra_checks.py -> leakfree_cv.py -> make_figures.py (about 3.5 min on one GPU)
./run.sh figures                                 # redraw model_* figures from shipped predictions/ and results/ only
```
`DATA_DIR` defaults to `./data/zenodo_24968106`. Without data, `./run.sh figures` skips the `source_*` figures (they read the raw files and single rows of the 14 GB HDF5). Note: the full run overwrites `predictions/` and `results/`.

### What was re-run for this deliverable
- The full `DATA_DIR=... ./run.sh` was run from this folder on the real data (exit 0): `main.py` (reproduces 0.5209 / 73.08 and 0.4670 / 77.08), `reregister_channels.py`, `extra_checks.py`, `leakfree_cv.py` (about 2.5 min) and `make_figures.py`. All files in `results/`, `predictions/` and `figures/` come from that run.
- `leakfree_cv.py` was then extended (registration re-fitted inside the inner folds too) and re-run on its own; `results/leakfree_cv.json` and `predictions/pl_pixels_leakfree_oof.csv` come from that last run. The independent reviewer's separate implementation of the same change gave the same MLP score (0.436).
- `predictions/registration.json` and `REGISTRATION.md` are written by hand from `results/`, not by the pipeline.
- **All figures show the non-nested protocol** (`results/results.json`, global registration, 8 hidden / 300 steps); there is no figure of the nested-protocol scores.

## Limitations
No ground truth at AFM resolution; no clear gain over linear regression on topography; the shipped maps use a registration fitted on all pixels with the predicting channel and a model size first chosen on the scoring folds; train and test optical footprints overlap slightly at the 1.5 µm buffer; uncertainty unreliable; tr-EFM conclusions tied to the organiser's processed files; single sample, single 20 × 10 µm field.

## Additional robustness checks (non-nested protocol, global registration)
`src/extra_checks.py` → `results/extra_checks.json` (linear models only, about 2 s on CPU; needs only `PL_brightness_raw.txt` from the dataset; it reproduces the linear-topography 0.467 and ridge-topography 0.490 scores exactly). **Evaluated on: real data, held-out PL pixels at PL (diffraction-limited) resolution through the PSF forward model; item 3 is model output.** Checks 1–5 are keys A, B, C, D+F, E of the json; check 6 is key G.

1. **Is the non-nested gain real?** Primary MLP minus linear regression on topography: pooled ΔR² = +0.054; per fold +0.42, +0.04, +0.01, +0.03, −0.01 (the mean of 0.10 is carried by the first stripe, SD 0.18). A bootstrap over 2 × 2 µm spatial blocks gives a 95 % interval of −0.001 to +0.107. **The gain is not distinguishable from zero at the 95 % level.** Against ridge on the topography features the interval is +0.013 to +0.054, but the MLP size was chosen on this same cross-validation.
2. **How much does the score depend on the registration?** Displacing the fitted PL→AFM transform and repeating the cross-validation (linear regression on topography, fitted value 0.467):

   | Displacement | held-out R² (range over ±x, ±y) | registration objective R² (fitted: 0.614) |
   |---|---|---|
   | 0.156 µm (1 AFM pixel) | 0.418 to 0.471 | 0.594 to 0.597 |
   | 0.312 µm (2 AFM pixels) | 0.328 to 0.441 | 0.542 to 0.581 |
   | 0.5 µm (1 PL pixel) | 0.208 to 0.422 | 0.436 to 0.561 |
   | 1.0 µm | −0.133 to 0.297 | 0.140 to 0.443 |

   Rotating by ±1° gives 0.437 to 0.454, and changing the scale by ±2 % gives 0.353 to 0.427. The objective and the score both fall off within one or two AFM pixels, but this is sensitivity, not a measured registration accuracy (the displacement also changes which PL pixels are scored: 662 to 666 instead of 668 for one-AFM-pixel shifts, 638 to 691 over all displacements; one shift direction raises the score slightly, to 0.471): the same topography drives both the registration and the prediction, and there are no fiducials. A one-AFM-pixel shift changes the score by about as much as the MLP-versus-linear gain.
3. **Is the predicted fine structure more than re-scaled topography?** No. A linear function of topography explains 90 % of the variance of the AFM-resolution prediction, and the three topography features explain 96 %. The part of the prediction below the PSF scale correlates at r = 0.96 with the same part of the topography. Blurring the prediction with the PSF and comparing it with measured PL is the training and scoring loss itself, so it is not an independent test.
4. **Do the spatial folds prevent leakage?** Not completely. The 1.5 µm buffer is about 2.5 PSF sigma, which reduces optical overlap but does not remove it: the Gaussian footprints (truncated at 2.1 µm in the forward model) of the closest training and test PL pixels still share AFM pixels. Widening the buffer to 2.1, 3.0 and 4.2 µm (no shared AFM pixel at 4.2 µm) gives 0.461, 0.437 and 0.393 for linear regression on topography (0.467 at 1.5 µm) and 0.485, 0.478 and 0.473 for ridge on topography features (0.490). A wider buffer also removes training data, so the drop cannot be assigned to overlap alone. The topography autocorrelation falls to 1/e within 0.63 µm along x; the registered PL falls to 1/e at 1.41 µm and is still correlated at 0.24 across 1.5 µm. All folds come from one field of one sample.
5. **Is the right-edge artefact why the extra channels hurt?** It does not account for it. With the field cut at x < 16 µm (524 PL pixels, 4 stripes, linear models), ridge on topography features scores 0.576, ridge on all channels 0.424, ridge on topography plus tr-EFM 0.492, and tr-EFM alone −0.539. The extra channels still make held-out prediction worse without the edge region. The MLP was not re-run for this check.
6. **Registration fitted on training pixels only.** For each fold the transform and PSF width were re-fitted on the training PL pixels (the 668 pixels and their folds kept from the global fit). Linear regression on topography scores 0.431 (0.467 with the global registration) and ridge on topography features 0.405 (0.490). The five fold-wise fits differ from the global one by −0.38 to +0.10 µm in x, −0.30 to +0.25 µm in y, and their rotations span −0.4° to +2.3°, PSF sigma 0.48 to 0.64 µm. This spread is a measure of stability, not of geometric accuracy. The MLP under per-fold registration is now covered by the nested protocol above.

## AI-use disclosure
Developed with AI coding agents (Claude and GPT models) under human direction, and reviewed by independent agent reviewers.

## Acknowledgements
Challenge and data: Rajiv Giridharagopal; dataset by Giridharagopal, Breshears and Ginger (CC BY 4.0). Helper repository github.com/rajgiriUW/Hackathon2026_Support: our copy has no licence file, so we copy none of its files; we reuse only its frame convention (flip + 95° rotation, ROI crop) and the spot-coordinate values from its CSV.

## Licence
Code: MIT (see `LICENSE`). Derived arrays in `predictions/`: derived from CC BY 4.0 data; credit the dataset above.
