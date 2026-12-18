"""Cheap robustness checks for task 1.5 (no GPU, no model re-training of the MLP; linear models only).
Reads the shipped registered channels, the out-of-fold predictions, results.json and the raw PL text file.
Writes results/extra_checks.json. Needs DATA_DIR only for PL_brightness_raw.txt (98 kB).

A. Is the gain of the primary model over the linear baselines within fold / spatial-block spread?
B. Sensitivity of the held-out score (linear models on topography) to a registration error.
C. Is the predicted AFM-resolution map more than re-scaled topography?
D. Autocorrelation length of the topography vs the CV buffer.
E. Does tr-EFM / SKPM / phase still hurt when the right-edge artefact (x > 17.5 um) is excluded?

Usage: python -I extra_checks.py [PRED_DIR] [RESULTS_JSON] [OUT_JSON]
"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.linear_model import LinearRegression, RidgeCV
from common import (OUT, load_pl_raw, raw_to_rotframe, rotframe_to_afm, forward_matrix, blur, sample, PX, NX, NY)

PRED = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, 'predictions')
RES = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, 'results', 'results.json')
OUTJ = sys.argv[3] if len(sys.argv) > 3 else os.path.join(OUT, 'results', 'extra_checks.json')
MARGIN, BUFFER = 0.6, 1.5
rng = np.random.default_rng(0)
out = {'evaluated_on': 'real data; held-out PL pixels at PL (diffraction-limited) resolution through the PSF forward '
                       'model; no ground truth at AFM resolution',
       'note': 'linear models only (OLS / RidgeCV as in main.py); the MLP ensemble was not re-trained here'}


def r2(y, p): return float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))


# ---------------------------------------------------------------- A. fold / block spread of the headline gain
df = pd.read_csv(os.path.join(PRED, 'pl_pixels_oof_predictions.csv'))
y = df.PL_measured.values
P, L, R = 'oof_mlp_ensemble_topography_group', 'oof_b_linear_topography', 'oof_ridge_topography_group'
A_ = {}
for other, tag in [(L, 'primary_minus_linear_topography'), (R, 'primary_minus_ridge_topography')]:
    pf = [r2(y[df.fold == k], df[P][df.fold == k]) - r2(y[df.fold == k], df[other][df.fold == k]) for k in range(5)]
    blk = (df.x_um // 2).astype(int) * 10 + (df.y_um // 2).astype(int)      # 2 x 2 um spatial blocks
    ids = np.unique(blk); idx = [np.nonzero(blk.values == b)[0] for b in ids]
    d = []
    for _ in range(4000):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(ids), len(ids))])
        d.append(r2(y[s], df[P].values[s]) - r2(y[s], df[other].values[s]))
    d = np.array(d)
    A_[tag] = dict(pooled_delta_R2=r2(y, df[P]) - r2(y, df[other]), per_fold_delta_R2=pf,
                   per_fold_mean=float(np.mean(pf)), per_fold_sd=float(np.std(pf, ddof=1)),
                   folds_won=int(np.sum(np.array(pf) > 0)),
                   block_bootstrap_95ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                   block_bootstrap_frac_positive=float(np.mean(d > 0)), n_blocks=int(len(ids)))
A_['method'] = 'paired differences of held-out R2; bootstrap resamples 2 x 2 um spatial blocks of PL pixels (4000 draws)'
out['A_gain_vs_spread'] = A_

# ---------------------------------------------------------------- shared: features + CV with linear models
z = np.load(os.path.join(PRED, 'afm_registered_channels.npz'))
names = [str(n) for n in z['names']]; X = z['stack'].astype(np.float64)
TG = [names.index(c) for c in ('topo', 'topo_grad', 'topo_lap')]; TOPO = [names.index('topo')]; ALL = list(range(len(names)))
reg = json.load(open(RES))['registration']['pl_to_afm']
REG = np.array([reg['theta_deg_rel_organiser_rot95'], reg['um_per_pl_px'], reg['x0_um'], reg['y0_um']])
SIG = reg['psf_sigma_um']
raw = load_pl_raw(); xp, yp = raw_to_rotframe(raw.shape)
topo_raw = z['raw_topo'].astype(np.float64)


def cv_linear(q, sig, colsets, xmax=20.0, nfold=5, BUFFER=BUFFER):
    """5-fold spatial CV (stripes along x + buffer) with registration q; returns pooled held-out R2 per column set."""
    xa, ya = rotframe_to_afm(xp, yp, q)
    ins = (xa > MARGIN) & (xa < xmax - MARGIN) & (ya > MARGIN) & (ya < 10 - MARGIN)
    xo, yo, Y = xa[ins], ya[ins], raw[ins]
    A = forward_matrix(xo, yo, sig)
    BX = np.stack([A @ X[c].ravel() for c in range(len(names))], 1)
    edges = np.linspace(0, xmax, nfold + 1)
    fold = np.clip(np.digitize(xo, edges) - 1, 0, nfold - 1)
    res = {}
    for tag, cols, ridge in colsets:
        p = np.full(len(Y), np.nan)
        for k in range(nfold):
            te = fold == k; tr = (xo < edges[k] - BUFFER) | (xo > edges[k + 1] + BUFFER)
            m = (RidgeCV(alphas=np.logspace(-3, 3, 13)) if ridge else LinearRegression()).fit(BX[tr][:, cols], Y[tr])
            p[te] = m.predict(BX[te][:, cols])
        res[tag] = r2(Y, p)
    f = sample(blur(topo_raw, sig), xo, yo)
    D = np.c_[np.ones_like(f), f, xo, yo]; c = np.linalg.lstsq(D, Y, rcond=None)[0]
    res['registration_objective_R2'] = float(1 - np.var(Y - D @ c) / np.var(Y)); res['n_pl_pixels'] = int(len(Y))
    return res


SETS = [('linear_topography', TOPO, False), ('ridge_topography_group', TG, True)]
base = cv_linear(REG, SIG, SETS)
B_ = {'fitted_registration': base, 'shifts': [], 'rotation_scale': [],
      'method': 'PL->AFM transform displaced by the stated amount (PSF sigma fixed), the set of PL pixels inside the '
                'field recomputed, then the same 5-fold spatial CV with the linear models. 0.156 um = 1 AFM px, 0.5 um = 1 PL px.'}
for d in (0.156, 0.312, 0.5, 1.0):
    for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
        q = REG.copy(); q[2] += dx; q[3] += dy
        B_['shifts'].append(dict(dx_um=dx, dy_um=dy, **cv_linear(q, SIG, SETS)))
for dth, ds in ((1, 0), (-1, 0), (3, 0), (-3, 0), (0, 0.02), (0, -0.02)):
    q = REG.copy(); q[0] += dth; q[1] *= 1 + ds
    B_['rotation_scale'].append(dict(dtheta_deg=dth, dscale_frac=ds, **cv_linear(q, SIG, SETS)))
for d in (0.156, 0.312, 0.5, 1.0):
    v = [s for s in B_['shifts'] if abs(abs(s['dx_um']) + abs(s['dy_um']) - d) < 1e-9]
    B_[f'summary_shift_{d}um'] = {k: [min(s[k] for s in v), max(s[k] for s in v)]
                                  for k in ('linear_topography', 'ridge_topography_group', 'registration_objective_R2')}
out['B_registration_sensitivity'] = B_

# ---------------------------------------------------------------- C. is the high-res prediction re-scaled topography?
hr = np.load(os.path.join(PRED, 'PL_pred_highres_mean.npy')).astype(np.float64)
rd = np.load(os.path.join(PRED, 'PL_pred_highres_ridge.npy')).astype(np.float64)
Xt = X[TG].reshape(3, -1).T
hp = lambda a: a - blur(a, SIG)                       # sub-PSF (high-pass) part of a map
C_ = dict(
    pearson_pred_vs_topography=float(np.corrcoef(hr.ravel(), X[TOPO[0]].ravel())[0, 1]),
    R2_pred_explained_by_topography_linear=float(LinearRegression().fit(Xt[:, :1], hr.ravel()).score(Xt[:, :1], hr.ravel())),
    R2_pred_explained_by_3_topography_features_linear=float(LinearRegression().fit(Xt, hr.ravel()).score(Xt, hr.ravel())),
    pearson_subPSF_part_pred_vs_subPSF_part_topography=float(np.corrcoef(hp(hr).ravel(), hp(X[TOPO[0]]).ravel())[0, 1]),
    pearson_mlp_map_vs_ridge_all_channel_map=float(np.corrcoef(hr.ravel(), rd.ravel())[0, 1]),
    std_subPSF_part_counts=float(hp(hr).std()), std_pred_counts=float(hr.std()),
    note='model output only: the primary model is a pixel-wise function of 3 topography features, so by construction '
         'its fine structure is a (mildly non-linear) transform of topography. Blurring the map with the PSF and '
         'comparing with measured PL is the training/CV loss itself and adds no independent validation.')
out['C_prediction_vs_topography'] = C_


# ---------------------------------------------------------------- D. autocorrelation length vs CV buffer
def acf_len(img, axis):
    a = img - img.mean(axis=axis, keepdims=True)
    n = img.shape[axis]; r = []
    for lag in range(n // 2):
        s1 = [slice(None)] * 2; s2 = [slice(None)] * 2
        s1[axis] = slice(0, n - lag); s2[axis] = slice(lag, n)
        r.append(np.mean(a[tuple(s1)] * a[tuple(s2)]) / np.mean(a * a))
    r = np.array(r); below = np.nonzero(r < 1 / np.e)[0]
    return float(below[0] * PX) if len(below) else None, [float(v) for v in r[[int(round(l / PX)) for l in (0.5, 1.5, 3.0, 4.0)]]]


lx, rx = acf_len(X[TOPO[0]], 1); ly, ry = acf_len(X[TOPO[0]], 0)
pl_on = np.load(os.path.join(PRED, 'PL_registered_on_AFM_grid.npy')).astype(np.float64)
plx, prx = acf_len(pl_on, 1)
out['D_autocorrelation'] = dict(
    topography_1_over_e_length_x_um=lx, topography_1_over_e_length_y_um=ly, registered_PL_1_over_e_length_x_um=plx,
    topography_acf_x_at_0p5_1p5_3_4_um=rx, registered_PL_acf_x_at_0p5_1p5_3_4_um=prx,
    cv_buffer_um=BUFFER, stripe_width_um=4.0, psf_sigma_um=SIG,
    note='The buffer (1.5 um) is about 2.5 effective PSF sigma, which reduces but does not remove optical overlap: '
         'Gaussian footprints (truncated at 3.5 sigma = 2.1 um in the forward model) of the closest train and test '
         'PL pixels still share AFM pixels. Measured PL is also still correlated across the buffer. See F for wider '
         'buffers. All folds come from one field of one sample.')

# ---------------------------------------------------------------- E. tr-EFM without the right-edge artefact
SETS_E = [('linear_topography', TOPO, False), ('ols_topography_group', TG, False), ('ridge_topography_group', TG, True),
          ('ols_all_channels', ALL, False), ('ridge_all_channels', ALL, True),
          ('ridge_topography_plus_trEFM', TG + [names.index(c) for c in ('tfp', 'shift', 'trEFM_pc2', 'trEFM_trecover')], True),
          ('ridge_trEFM_only', [names.index(c) for c in ('tfp', 'shift', 'trEFM_pc2', 'trEFM_trecover')], True)]
out['E_trEFM_without_right_edge'] = dict(
    full_field_5_stripes=cv_linear(REG, SIG, SETS_E),
    x_below_16um_4_stripes=cv_linear(REG, SIG, SETS_E, xmax=16.0, nfold=4),
    note='Second row: only PL pixels with x < 15.4 um (field cut at 16 um, i.e. > 2.5 PSF sigma from the x > 17.5 um '
         'edge excursion), 4 stripes of 4 um, same buffer. Linear models only. tr-EFM features are the organiser-processed '
         'tfp.npy / shift.npy / instfreq.npy products, not a re-processing of the raw HDF5.')

# ---------------------------------------------------------------- F. wider buffers (optical overlap between train and test)
out['F_buffer_sensitivity'] = dict(
    rows=[dict(buffer_um=b, **cv_linear(REG, SIG, SETS, BUFFER=b)) for b in (1.5, 2.1, 3.0, 4.2)],
    note='Same folds and test pixels; only the gap between the test stripe and the training pixels changes. 4.2 um = two '
         'truncated kernel radii (no shared AFM pixel between any train and test footprint). A wider buffer also removes '
         'training data, so a drop cannot be assigned to overlap alone.')

# ---------------------------------------------------------------- G. registration + PSF fitted on training pixels only
from scipy.optimize import minimize
xa0, ya0 = rotframe_to_afm(xp, yp, REG)
INS = (xa0 > MARGIN) & (xa0 < 20 - MARGIN) & (ya0 > MARGIN) & (ya0 < 10 - MARGIN)      # fixed 668 PL pixels and folds
xo0, Yg = xa0[INS], raw[INS]
edges = np.linspace(0, 20, 6); fold0 = np.clip(np.digitize(xo0, edges) - 1, 0, 4)
pred = {t: np.full(len(Yg), np.nan) for t, _, _ in SETS}; fits = []
for k in range(5):
    te = fold0 == k; trn = (xo0 < edges[k] - BUFFER) | (xo0 > edges[k + 1] + BUFFER)

    def obj(q):
        x, yv_ = rotframe_to_afm(xp[INS][trn], yp[INS][trn], q[:4])
        f = sample(blur(topo_raw, abs(q[4])), x, yv_)
        D = np.c_[np.ones_like(f), f, x, yv_]; c = np.linalg.lstsq(D, Yg[trn], rcond=None)[0]
        return 1 - np.var(Yg[trn] - D @ c) / np.var(Yg[trn])
    best = None
    for th in np.arange(-4, 4.01, 1.0):
        for x0, y0 in [(0, -1), (0.5, -1.5), (-0.5, -0.5)]:
            s0 = np.array([th, 0.5, x0, y0, 0.6])
            r = minimize(lambda q: -obj(q), s0, method='Nelder-Mead',
                         options=dict(initial_simplex=s0 + np.vstack([np.zeros(5), np.diag([1.0, 0.02, 0.4, 0.4, 0.2])]),
                                      xatol=1e-4, fatol=1e-7, maxiter=3000))
            if best is None or r.fun < best.fun:
                best = r
    q = best.x; sg = abs(q[4])
    x, yv_ = rotframe_to_afm(xp[INS], yp[INS], q[:4])
    Ak = forward_matrix(x, yv_, sg)
    BXk = np.stack([Ak @ X[c].ravel() for c in range(len(names))], 1)
    for tag, cols, ridge in SETS:
        m = (RidgeCV(alphas=np.logspace(-3, 3, 13)) if ridge else LinearRegression()).fit(BXk[trn][:, cols], Yg[trn])
        pred[tag][te] = m.predict(BXk[te][:, cols])
    fits.append(dict(fold=k, theta_deg=float(q[0]), um_per_pl_px=float(q[1]), x0_um=float(q[2]), y0_um=float(q[3]),
                     psf_sigma_um=float(sg), dx_vs_global_um=float(q[2] - REG[2]), dy_vs_global_um=float(q[3] - REG[3])))
out['G_registration_on_training_pixels_only'] = dict(
    R2={t: r2(Yg, p) for t, p in pred.items()}, R2_global_registration={t: base[t] for t, _, _ in SETS},
    per_fold_registration=fits,
    note='For each fold the similarity transform and PSF sigma are re-fitted (same objective and multi-start search) on '
         'the training PL pixels only; the 668 pixels and their fold membership are kept from the global registration '
         '(so the pixel selection still uses all data). Linear models only; the MLP was not re-run.')

json.dump(out, open(OUTJ, 'w'), indent=1)
print(json.dumps(out, indent=1))
