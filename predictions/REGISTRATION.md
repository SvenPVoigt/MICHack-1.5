# Registered PL and AFM data (Expected-output artefact)

Derived products on the AFM grid, made from the CC BY 4.0 dataset Zenodo 10.5281/zenodo.24968106 (Giridharagopal, Breshears, Ginger). Machine-readable version: `registration.json`. All numbers below are copied from `../results/results.json` → `registration`.

## Grid
- 64 rows × 128 columns, 20 × 10 µm, 0.15625 µm (156 nm) per pixel.
- Axis order `array[row, col] = [y, x]`; row 0 is y = 0 (plot with `origin='lower'`, `extent=(0, 20, 0, 10)`).

## Files
| File | Array | Shape / dtype | Units |
|---|---|---|---|
| `afm_registered_channels.npz` | `names` | (10,) str | feature names, order of `stack` |
| | `stack` | (10, 64, 128) float32 | z-scored model inputs: topo, topo_grad, topo_lap, tfp, shift, trEFM_pc2, trEFM_trecover, skpm_potential, phase, amplitude |
| | `raw_topo` | (64, 128) float32 | nm, line-flattened |
| | `raw_tfp` | (64, 128) float32 | µs (organiser `tfp.npy`) |
| | `raw_shift` | (64, 128) float32 | Hz (organiser `shift.npy`) |
| | `raw_kpfm_height` | (64, 128) float32 | nm, line-flattened, KPFM scan resampled to this grid |
| | `raw_amplitude` | (64, 128) float32 | file units |
| | `raw_phase` | (64, 128) float32 | file units (deg), line-flattened |
| | `raw_potential` | (64, 128) float32 | mV (SKPM), line-flattened |
| `PL_registered_on_AFM_grid.npy` | – | (64, 128) float32 | raw PL counts, measured PL resampled to this grid; still diffraction-limited |

Read with `numpy.load` (open formats, no pickle needed).

## Transforms (fitted)
- **KPFM → tr-EFM grid**: translation by template matching on topography + ECC refinement; offset (-0.26, 32.30) px on the 128-grid; height-vs-topography NCC 0.979 after alignment.
- **PL → AFM**: similarity transform from the organiser's frame (raw PL flipped, rotated 95°): extra rotation θ = +1.27°, scale 0.499 µm per PL pixel (nominal 0.5), x0 = 0.25 µm, y0 = -1.51 µm; Gaussian PSF σ = 0.58 µm. Objective: R² of PL vs PSF-blurred topography + linear illumination plane = 0.61.

## How accurate is it?
**Absolute geometric accuracy is unknown: there are no fiducials or independent landmarks.** What was measured is stability and sensitivity (real data):
- Residual of the fit: PL vs PSF-blurred topography + plane leaves 39 % of the PL variance unexplained (R² 0.61).
- Refitting on five training subsets (each without one 4 µm stripe and its buffer; `results/leakfree_cv.json` → `registration_spread_over_training_folds`): SD 0.30 µm in x0, 0.40 µm in y0, 1.0° in rotation, 0.008 µm per PL pixel in scale (1.6 %), 0.08 µm in PSF σ. Ranges: x0 −0.14 to +0.52 µm, y0 −1.96 to −0.96 µm, θ −0.7° to +2.0°, σ 0.46 to 0.64 µm. These are SDs of the fitted parameters (x0, y0 are offsets at the ROI origin) over five overlapping training sets, not a spatial error bound; across the scored PL positions two fold-wise fits can differ by up to about 1.1 µm (independent reviewer's computation, not in the results files).
- Sensitivity of the held-out score to a displacement of the global fit (`results/extra_checks.json` → B; linear regression on topography, 0.467 at the fit): 1 AFM pixel (0.156 µm) 0.418–0.471; 2 AFM pixels (0.312 µm) 0.328–0.441; 1 PL pixel (0.5 µm) 0.208–0.422.
- The arrays in this folder use the single global fit described above (0.979 is the KPFM NCC after ECC refinement). `pl_pixels_leakfree_oof.csv` and the headline scores in the README use per-fold registrations instead.

The only evidence about the registration is **this intensity-based fit**. There are no fiducials and no independent residual. The fit uses topography, which is also the main predictor afterwards (circular). The transform and PSF width were fitted on **all** PL pixels, including the cross-validation test stripes.

Side check: the same objective fitted with each channel alone (nominal scale 0.5 µm/px). Only topography gives a physical scale; channels with higher R² give implausible scales/PSF widths.

| channel | θ (°) | µm / PL px | x0 (µm) | y0 (µm) | PSF σ (µm) | R² |
|---|---|---|---|---|---|---|
| topo | +1.27 | 0.499 | +0.25 | -1.51 | 0.58 | 0.61 |
| tfp | -1.02 | 0.459 | -0.10 | -0.54 | 0.78 | 0.55 |
| shift | -11.92 | 1.051 | -2.68 | -0.65 | 3.94 | 0.71 |
| trEFM_pc2 | +11.58 | 0.900 | -1.26 | +4.63 | 5.10 | 0.70 |
| skpm_potential | +15.30 | 0.863 | -0.40 | -0.62 | 1.26 | 0.69 |
| phase | -2.85 | 0.528 | +0.17 | -0.99 | 0.82 | 0.52 |
| amplitude | -1.71 | 0.509 | -1.73 | -0.78 | 1.30 | 0.46 |
