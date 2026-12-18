---
title: "Sub-diffraction PL prediction from correlated AFM / tr-EFM / SKPM maps (MICHack 1.5)"
author: "Maximal Intelligence"
---

**Abstract.** Predict a photoluminescence map of a perovskite film at AFM resolution from co-located AFM data. We register PL to the AFM grid and train a small neural-network ensemble through the optical blur. We deliver the registered data and an AFM-resolution PL map with uncertainty; in spatial cross-validation the blurred map explains 44 % of PL variance, but the sharp map cannot be validated, and the time-resolved AFM data did not help.


**Challenge** (Rajiv Giridharagopal, UW): predict a photoluminescence (PL) map of a halide-perovskite film at AFM resolution from co-located topography, tr-EFM, SKPM and phase maps. Expected outputs: registered PL/AFM data and sub-diffraction PL maps (intensity or lifetime), ideally with uncertainty, using the correlated AFM data including the time-resolved data. **Data:** Zenodo 10.5281/zenodo.24968106 (Giridharagopal, Breshears, Ginger; CC BY 4.0), from Breshears et al., *ACS Nano* 19, 27395 (2025).

**Approach.** The PL image is registered to the AFM grid with a similarity transform and a fitted Gaussian PSF (σ 0.58 µm). Three topography-derived features per pixel on a 64 × 128 grid (156 nm px) feed an ensemble of small neural networks (8 per validation fold, 16 for the final map), trained *through* the PSF forward model: the AFM-resolution prediction is blurred and compared with measured PL. No PL measurement exists at AFM resolution, so the sharp map is learned without direct labels; the blurred PL is the only supervision. Output: a PL intensity map at AFM resolution with an ensemble spread (intensity rather than lifetime, because only six lifetime traces were supplied).

![Measured PL, AFM-resolution prediction (model output, unvalidated) and its blurred version (in-sample).](figures/model_prediction_maps.png){width=95%}

**Result.** *Evaluated on real data, 5-fold spatial cross-validation (stripes with buffer) at PL (diffraction-limited) resolution; no ground truth exists at AFM resolution.*

| Asked for | Delivered | Status |
|---|---|---|
| Registered PL and AFM data | PL on the AFM grid (similarity transform + fitted PSF) | partly met: no fiducials |
| Sub-diffraction PL map | PL intensity at AFM resolution; blurred to PL resolution it gives R² **0.44** (RMSE 80.1 counts) on held-out regions | partly met: unvalidated at AFM resolution |
| Uncertainty estimate | ensemble spread per pixel | partly met: not calibrated (see below) |
| Use of the time-resolved AFM data | tr-EFM features tested | did not help |

**What was not met, and why.**

- **The time-resolved AFM data did not help.** The tr-EFM maps carry a slow spatial trend that does not carry over to held-out regions; with the trend removed they still add nothing beyond topography.
- **The sharp map and its uncertainty cannot be validated, which follows from the task.** With no PL measured at AFM resolution, this is close to an unsupervised problem: many sharp maps blur to the same measured image. The ensemble spread shows where equally good models disagree at fine scale. It is not a calibrated error bar: checked at PL resolution on held-out regions, it understates the error.

**Limits.**

- One field of one sample; the AFM-resolution map is model output whose fine detail is inherited from topography.
- Registration has no fiducials, so its absolute accuracy is unknown.

*Code, data, AI use:* code MIT; derived arrays credit the CC BY 4.0 dataset. Developed with AI coding agents (Claude and GPT models) under human direction.
