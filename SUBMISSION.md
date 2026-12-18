# Submission checklist (task 1.5)

- [ ] **Confirm team name / LICENSE holder**: replace `Maximal Intelligence` in `LICENSE`, `README.md`, `SUMMARY.md`, `video/slides.json` (then rebuild PDF and video).
- [ ] **Create the public repository** from this folder and paste its URL: `<public repo URL — to create>`.
- [ ] **Upload `video/video.mp4`** (about 2 min, 8 slides) and paste the link: `<video URL — to create>`. The video is **silent captioned slides**; `video/script.md` holds the narration to record if a voice-over is wanted.
- [ ] Attach / link `SUMMARY.pdf` (2 pages).
- [ ] Title to paste: "Sub-diffraction PL prediction from correlated AFM / tr-EFM / SKPM maps".
- [ ] Short abstract to paste: "We register PL to AFM (similarity transform + PSF) and train per-pixel models through a PSF forward model. On real data, under a nested 5-fold buffered spatial cross-validation at PL resolution in one field (registration and model selection on training pixels only; no ground truth at AFM resolution), linear regression on topography reaches R² 0.42 / RMSE 81.2 counts and our MLP ensemble 0.44 / 80.1: no clear improvement (difference +0.016, 95 % spatial block-bootstrap interval −0.047 to +0.073). Adding the tr-EFM features or all ten channels lowered pooled ridge R² from 0.43 to 0.23; uncertainty is unreliable; the AFM-resolution map is unvalidated model output; PL lifetime was not predicted."
- [ ] Data link: https://doi.org/10.5281/zenodo.24968106 (CC BY 4.0). No source files in the repo; `predictions/` contains small extracts of measured values (CC BY 4.0, credited in README).
- [ ] AI-use disclosure (paste): "Developed with AI coding agents (Claude and GPT models) under human direction, and reviewed by independent agent reviewers."
- [x] README section "Additional robustness checks" reports `results/extra_checks.json` (present).
