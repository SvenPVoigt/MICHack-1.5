"""Task 1.5 - sub-diffraction PL prediction from AFM channels.
Run:  DATA_DIR=/path/to/zenodo_24968106 python -I src/main.py   (or ./run.sh)
"""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage, sparse, stats
from scipy.optimize import minimize, curve_fit
from scipy.special import gamma
from scipy.interpolate import griddata
from sklearn.linear_model import LinearRegression, RidgeCV
import cv2
import torch

from common import *

torch.set_num_threads(4)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEV == 'cuda':
    torch.cuda.set_per_process_memory_fraction(0.14)
PRED = os.path.join(OUT, 'predictions'); FIG = os.path.join(OUT, 'figures')
os.makedirs(PRED, exist_ok=True); os.makedirs(FIG, exist_ok=True)
MARGIN = 0.6          # um: PL pixels must lie this far inside the AFM field
BUFFER = 1.5          # um: gap between test stripe and training pixels (~2.5 x PSF sigma)
NFOLD = 5
M_ENS = 8
STEPS = 300          # short training = implicit regularisation (chosen on CV, see REPORT)
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)


# ============================================================ 1. AFM channels on a common grid
afm, kinfo = load_afm()
tr = trefm_features(cache=os.path.join(OUT, 'cache', 'trefm.npz'))
log('KPFM->trEFM registration', kinfo)

topo_s = ndimage.gaussian_filter(afm['topo'], 2)
gy, gx = np.gradient(topo_s, PX)
chan = {
    'topo': afm['topo'],
    'topo_grad': np.hypot(gx, gy),
    'topo_lap': -ndimage.gaussian_laplace(afm['topo'], 3),
    'tfp': ndimage.median_filter(afm['tfp'], 3),
    'shift': afm['shift'],
    'trEFM_pc2': tr['pc2'],
    'trEFM_trecover': ndimage.median_filter(tr['t_recover'], 3),
    'skpm_potential': afm['potential'],
    'phase': afm['phase'],
    'amplitude': afm['amplitude'],
}
GROUPS = {'topography': ['topo', 'topo_grad', 'topo_lap'],
          'trEFM': ['tfp', 'shift', 'trEFM_pc2', 'trEFM_trecover'],
          'SKPM': ['skpm_potential'],
          'phase_amp': ['phase', 'amplitude']}
FNAMES = list(chan)
X = np.stack([zscore(chan[k]) for k in FNAMES])          # (C, 64, 128)
np.savez_compressed(os.path.join(PRED, 'afm_registered_channels.npz'),
                    names=np.array(FNAMES), stack=X.astype(np.float32),
                    **{'raw_' + k: v.astype(np.float32) for k, v in afm.items()})

# ============================================================ 2. register PL to AFM
raw = load_pl_raw()
xp, yp = raw_to_rotframe(raw.shape)


def reg_obj(q):
    x, y = rotframe_to_afm(xp, yp, q[:4])
    ins = (x > MARGIN) & (x < 20 - MARGIN) & (y > MARGIN) & (y < 10 - MARGIN)
    xi, yi = x[ins], y[ins]
    f = sample(blur(afm['topo'], abs(q[4])), xi, yi)
    A = np.c_[np.ones_like(f), f, xi, yi]          # topo + illumination plane (nuisance)
    yv = raw[ins]; c = np.linalg.lstsq(A, yv, rcond=None)[0]
    return 1 - np.var(yv - A @ c) / np.var(yv)


best = None
for th in np.arange(-4, 4.01, 1.0):
    for x0, y0 in [(0, -1), (0.5, -1.5), (-0.5, -0.5)]:
        s0 = np.array([th, 0.5, x0, y0, 0.6])
        r = minimize(lambda q: -reg_obj(q), s0, method='Nelder-Mead',
                     options=dict(initial_simplex=s0 + np.vstack([np.zeros(5), np.diag([1.0, 0.02, 0.4, 0.4, 0.2])]),
                                  xatol=1e-4, fatol=1e-7, maxiter=3000))
        if best is None or r.fun < best.fun:
            best = r
REG = best.x.copy(); REG[4] = abs(REG[4])
SIG = REG[4]
log('PL registration (theta deg, um/px, x0, y0, PSF sigma um):', np.round(REG, 3), 'R2 topo+plane', -best.fun)

xa, ya = rotframe_to_afm(xp, yp, REG[:4])
ins = (xa > MARGIN) & (xa < 20 - MARGIN) & (ya > MARGIN) & (ya < 10 - MARGIN)
xo, yo, Y = xa[ins], ya[ins], raw[ins]
rows_raw, cols_raw = np.nonzero(ins)
NOBS = len(Y)
A = forward_matrix(xo, yo, SIG)                      # (NOBS, 8192)
log('observed PL pixels inside AFM field:', NOBS)

# measured PL resampled (bilinear) onto the AFM grid = "registered PL" (still diffraction limited)
Minv = cv2.invertAffineTransform(organiser_rot_matrix(raw.shape))
yy, xx = np.mgrid[:NY, :NX]
xg, yg = (xx + 0.5) * PX, (yy + 0.5) * PX
th = np.deg2rad(REG[0]); s = REG[1]
u = (np.cos(th) * (xg - REG[2]) + np.sin(th) * (yg - REG[3])) / s
v = (-np.sin(th) * (xg - REG[2]) + np.cos(th) * (yg - REG[3])) / s
xr, yr = u + 25.0, v + 30.0                           # rot frame
cr = Minv[0, 0] * xr + Minv[0, 1] * yr + Minv[0, 2]   # raw col
rf = Minv[1, 0] * xr + Minv[1, 1] * yr + Minv[1, 2]   # flipped raw row
rr = (raw.shape[0] - 1) - rf
PL_on_afm = ndimage.map_coordinates(raw, [rr, cr], order=1)
np.save(os.path.join(PRED, 'PL_registered_on_AFM_grid.npy'), PL_on_afm.astype(np.float32))

# ============================================================ 3. models
BX = np.stack([A @ X[c].ravel() for c in range(len(FNAMES))], 1)   # blurred+sampled features (NOBS, C)


def r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2)
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))


def lin_fit(cols, tr_idx, ridge=False):
    m = RidgeCV(alphas=np.logspace(-3, 3, 13)) if ridge else LinearRegression()
    m.fit(BX[tr_idx][:, cols], Y[tr_idx])
    hr = m.intercept_ + np.tensordot(m.coef_, X[cols], 1)        # high-res map (forward-consistent, linear)
    return m, hr


def make_net(cin, M, k=1, h=8):
    """M independent small conv nets packed into one module with grouped convolutions."""
    p = k // 2
    return torch.nn.Sequential(
        torch.nn.Conv2d(cin * M, h * M, k, padding=p, padding_mode='reflect', groups=M), torch.nn.GELU(),
        torch.nn.Conv2d(h * M, h * M, k, padding=p, padding_mode='reflect', groups=M), torch.nn.GELU(),
        torch.nn.Conv2d(h * M, M, 1, groups=M))


def fit_ensemble(cols, tr_idx, k=1, M=M_ENS, steps=STEPS, seed0=0):
    """Deep ensemble of small conv nets trained THROUGH the forward model: loss = ||A f(X) - PL||^2 on
    training PL pixels only (each member sees Poisson-bootstrap weights). Returns high-res predictions
    of each member (M, 64, 128) in PL counts."""
    At = torch.tensor(A[tr_idx].toarray(), dtype=torch.float32, device=DEV)
    mu, sd = Y[tr_idx].mean(), Y[tr_idx].std()
    yt = torch.tensor((Y[tr_idx] - mu) / sd, dtype=torch.float32, device=DEV)
    xt = torch.tensor(np.tile(X[cols], (M, 1, 1))[None], dtype=torch.float32, device=DEV)
    torch.manual_seed(seed0); rng = np.random.default_rng(seed0)
    w = torch.tensor(rng.poisson(1.0, (M, len(tr_idx))), dtype=torch.float32, device=DEV)
    net = make_net(len(cols), M, k).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        f = net(xt)[0].reshape(M, -1)
        pred = f @ At.T                                  # (M, n)
        loss = ((w * (pred - yt) ** 2).sum(1) / w.sum(1)).sum()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        return net(xt)[0].cpu().numpy() * sd + mu


def griddata_interp(tr_idx, te_idx):
    """baseline (d): interpolate measured PL from training pixels into the held-out stripe."""
    p = griddata(np.c_[xo[tr_idx], yo[tr_idx]], Y[tr_idx], np.c_[xo[te_idx], yo[te_idx]], method='linear')
    n = griddata(np.c_[xo[tr_idx], yo[tr_idx]], Y[tr_idx], np.c_[xo[te_idx], yo[te_idx]], method='nearest')
    return np.where(np.isfinite(p), p, n)


edges = np.linspace(0, 20, NFOLD + 1)
fold_of = np.clip(np.digitize(xo, edges) - 1, 0, NFOLD - 1)
ALL = list(range(len(FNAMES)))
TOPO = [FNAMES.index('topo')]
TG = [FNAMES.index(c) for c in GROUPS['topography']]
PRIMARY = 'mlp_ensemble_topography_group'
methods = ['a_constant_mean', 'b_linear_topography', 'c_linear_all_channels', 'c2_ridge_all_channels',
           'd_interpolated_measured_PL', 'ridge_topography_group', PRIMARY, 'mlp_ensemble_all_channels',
           'cnn3x3_ensemble_all_channels']
oof = {m: np.full(NOBS, np.nan) for m in methods}
oof_std = np.full(NOBS, np.nan)
oof_noise = np.full(NOBS, np.nan)
ablation = {}            # tag -> oof preds (MLP ensemble with / without channel group)
lin_ablation = {}
for k in range(NFOLD):
    te = np.nonzero(fold_of == k)[0]
    tr_ = np.nonzero((xo < edges[k] - BUFFER) | (xo > edges[k + 1] + BUFFER))[0]
    log(f'fold {k}: train {len(tr_)}  test {len(te)}')
    oof['a_constant_mean'][te] = Y[tr_].mean()
    for name, cols, rdg in [('b_linear_topography', TOPO, False), ('c_linear_all_channels', ALL, False),
                            ('c2_ridge_all_channels', ALL, True), ('ridge_topography_group', TG, True)]:
        _, hr = lin_fit(cols, tr_, rdg)
        oof[name][te] = A[te] @ hr.ravel()
    oof['d_interpolated_measured_PL'][te] = griddata_interp(tr_, te)
    ens = fit_ensemble(TG, tr_, k=1, seed0=100 * k)
    fw = np.stack([A @ e.ravel() for e in ens])                  # forward-projected members
    oof[PRIMARY][te] = fw.mean(0)[te]
    oof_std[te] = fw.std(0)[te]
    oof_noise[te] = np.sqrt(np.mean((fw.mean(0)[tr_] - Y[tr_]) ** 2))   # aleatoric: train residual RMS
    ensm = fit_ensemble(ALL, tr_, k=1, seed0=100 * k + 50)
    oof['mlp_ensemble_all_channels'][te] = np.stack([A @ e.ravel() for e in ensm]).mean(0)[te]
    ensc = fit_ensemble(ALL, tr_, k=3, seed0=100 * k + 60)
    oof['cnn3x3_ensemble_all_channels'][te] = np.stack([A @ e.ravel() for e in ensc]).mean(0)[te]
    for g, gc in GROUPS.items():
        drop = [FNAMES.index(c) for c in FNAMES if c not in gc]
        only = [FNAMES.index(c) for c in gc]
        for tag, cols in [('drop_' + g, drop), ('only_' + g, only)]:
            ablation.setdefault(tag, np.full(NOBS, np.nan))
            lin_ablation.setdefault(tag, np.full(NOBS, np.nan))
            e = fit_ensemble(cols, tr_, k=1, M=4, seed0=100 * k + 7)
            ablation[tag][te] = np.stack([A @ q.ravel() for q in e]).mean(0)[te]
            _, hr = lin_fit(cols, tr_, True)
            lin_ablation[tag][te] = A[te] @ hr.ravel()


def centred_scores(p):
    """offset-free 'contrast' score: remove the mean of measurement AND prediction within each held-out
    stripe, then pool -> R2 of the spatial pattern only (ignores the large-scale illumination offset)."""
    yc = np.concatenate([Y[fold_of == k] - Y[fold_of == k].mean() for k in range(NFOLD)])
    pc = np.concatenate([p[fold_of == k] - p[fold_of == k].mean() for k in range(NFOLD)])
    return float(1 - np.sum((yc - pc) ** 2) / np.sum(yc ** 2)), \
        float(np.mean([np.corrcoef(Y[fold_of == k], p[fold_of == k])[0, 1] for k in range(NFOLD)]))


res_tab = {}
for m in methods:
    cr2, fr = centred_scores(oof[m])
    res_tab[m] = dict(R2=float(r2(Y, oof[m])), RMSE_counts=rmse(Y, oof[m]),
                      R2_centred_per_stripe=cr2, mean_within_stripe_pearson_r=fr,
                      R2_per_fold=[float(r2(Y[fold_of == k], oof[m][fold_of == k])) for k in range(NFOLD)],
                      pearson_r_pooled=float(np.corrcoef(Y, oof[m])[0, 1]))
    log(f'{m:32s} R2={res_tab[m]["R2"]:.3f} RMSE={res_tab[m]["RMSE_counts"]:.1f} R2c={cr2:.3f} r_in={fr:.3f}')

# uncertainty calibration (PL-resolution, held-out)
tot = np.sqrt(oof_std ** 2 + oof_noise ** 2)
z = (Y - oof[PRIMARY]) / tot
calib = {f'coverage_{int(q * 100)}': float(np.mean(np.abs(z) < stats.norm.ppf(0.5 + q / 2))) for q in (0.5, 0.68, 0.9, 0.95)}
calib['spearman_abs_err_vs_ens_std'] = float(stats.spearmanr(np.abs(Y - oof[PRIMARY]), oof_std)[0])
calib['mean_ens_std_counts'] = float(np.mean(oof_std)); calib['mean_noise_counts'] = float(np.mean(oof_noise))
calib['coverage_per_stripe_exact'] = {f'stripe{k + 1}': {f'coverage_{int(q * 100)}': float(np.mean(np.abs(z[fold_of == k]) < stats.norm.ppf(0.5 + q / 2))) for q in (0.5, 0.68, 0.9, 0.95)} for k in range(NFOLD)}
calib['noise_term_per_fold_counts'] = [float(oof_noise[fold_of == k][0]) for k in range(NFOLD)]
calib['definition'] = 'interval = forward-projected ensemble mean +/- z*sqrt(ens_std^2 + train-residual RMS^2), held-out PL pixels'
log('calibration', calib)

full_mlp_r2 = res_tab['mlp_ensemble_all_channels']['R2']
full_lin_r2 = res_tab['c2_ridge_all_channels']['R2']
imp = {}
for g in GROUPS:
    imp[g] = dict(mlp_R2_without_group=float(r2(Y, ablation['drop_' + g])), mlp_R2_only_group=float(r2(Y, ablation['only_' + g])),
                  mlp_deltaR2_when_dropped=float(full_mlp_r2 - r2(Y, ablation['drop_' + g])),
                  mlp_R2c_only_group=centred_scores(ablation['only_' + g])[0],
                  ridge_R2_without_group=float(r2(Y, lin_ablation['drop_' + g])), ridge_R2_only_group=float(r2(Y, lin_ablation['only_' + g])),
                  ridge_deltaR2_when_dropped=float(full_lin_r2 - r2(Y, lin_ablation['drop_' + g])),
                  ridge_R2c_only_group=centred_scores(lin_ablation['only_' + g])[0])
    log('importance', g, {k: round(v, 3) for k, v in imp[g].items()})
# standardized ridge coefficients on all data (blurred features)
mr, hr_ridge = lin_fit(ALL, np.arange(NOBS), True)
coef = {n: float(c) for n, c in zip(FNAMES, mr.coef_)}

# ============================================================ 4. final model on all PL pixels -> high-res maps
ens_full = fit_ensemble(TG, np.arange(NOBS), k=1, M=16, seed0=999)
ens_all = fit_ensemble(ALL, np.arange(NOBS), k=1, M=16, seed0=998)
np.save(os.path.join(PRED, 'PL_pred_highres_mean_allchannels_mlp.npy'), ens_all.mean(0).astype(np.float32))
hr_mean, hr_std = ens_full.mean(0), ens_full.std(0)
fw_full = A @ hr_mean.ravel()
np.save(os.path.join(PRED, 'PL_pred_highres_mean.npy'), hr_mean.astype(np.float32))
np.save(os.path.join(PRED, 'PL_pred_highres_std.npy'), hr_std.astype(np.float32))
np.save(os.path.join(PRED, 'PL_pred_highres_ridge.npy'), hr_ridge.astype(np.float32))
np.save(os.path.join(PRED, 'PL_pred_highres_members.npy'), ens_full.astype(np.float32))
import pandas as pd
pd.DataFrame(dict(raw_row=rows_raw, raw_col=cols_raw, x_um=xo, y_um=yo, fold=fold_of, PL_measured=Y,
                  **{'oof_' + m: oof[m] for m in methods}, oof_primary_ens_std=oof_std,
                  oof_primary_noise_term=oof_noise, fullfit_mlp_forward=fw_full)).to_csv(os.path.join(PRED, 'pl_pixels_oof_predictions.csv'), index=False)

# ============================================================ 5. TRPL lifetimes vs tr-EFM
def stretched(t, a, tau, beta, b): return a * np.exp(-(t / tau) ** beta) + b
coords = [('A', 'peak', 1, 14, 13), ('B', 'peak', 2, 14, 24), ('C', 'peak', 3, 17, 32),
          ('D', 'valley', 1, 18, 15), ('E', 'valley', 2, 7, 18), ('F', 'valley', 3, 12, 31)]
life = []
def gauss_avg(img, x, y):   # PSF-weighted average of an AFM-grid map at a PL location
    return float(sample(blur(img, SIG), np.array([x]), np.array([y]))[0])
for lab, typ, i, r_, c_ in coords:
    d = np.loadtxt(D + f'{typ}{i}_640nm_histogram_data.txt')
    t = d[:, 0] / 1000.0; h = d[:, 1]                     # time column in ps -> ns
    k0 = int(np.argmax(h)); sel = slice(k0, k0 + int(800 / (t[1] - t[0])))
    tt, hh = t[sel] - t[k0], h[sel]
    p, _ = curve_fit(stretched, tt, hh, p0=(hh[0], 50, 0.6, hh[-50:].mean()),
                     bounds=((0, 1, 0.1, 0), (np.inf, 2000, 1, np.inf)), maxfev=20000)
    tau_avg = p[1] / p[2] * gamma(1 / p[2])
    xr_, yr_ = rotframe_to_afm(np.array([25.0 + c_]), np.array([30.0 + r_]), REG[:4])
    x_, y_ = float(xr_[0]), float(yr_[0])
    inside = 0 <= x_ <= 20 and 0 <= y_ <= 10
    row = dict(label=lab, type=typ, x_um=x_, y_um=y_, inside_afm=bool(inside), tau_stretch_ns=float(p[1]),
               beta=float(p[2]), tau_avg_ns=float(tau_avg), counts_peak=float(h[k0]))
    if inside:
        for n in ['tfp', 'shift']:
            row[n + '_psfavg'] = gauss_avg(afm[n], x_, y_)
        row['trEFM_trecover_psfavg'] = gauss_avg(tr['t_recover'], x_, y_)
        row['topo_psfavg'] = gauss_avg(afm['topo'], x_, y_)
        row['PL_measured_interp'] = float(ndimage.map_coordinates(PL_on_afm, [[y_ / PX - .5], [x_ / PX - .5]], order=1)[0])
        row['PL_pred_psfavg'] = gauss_avg(hr_mean, x_, y_)
    life.append(row)
lt = pd.DataFrame(life); lt.to_csv(os.path.join(PRED, 'trpl_lifetimes.csv'), index=False)
log('\n' + lt.round(3).to_string())
lcorr = {}
li = lt[lt.inside_afm]
for n in ['tfp_psfavg', 'shift_psfavg', 'trEFM_trecover_psfavg', 'topo_psfavg', 'PL_measured_interp', 'PL_pred_psfavg']:
    if n in li and len(li) >= 4:
        rho, pv = stats.spearmanr(li['tau_avg_ns'], li[n]); pr = stats.pearsonr(li['tau_avg_ns'], li[n])
        lcorr[n] = dict(spearman=float(rho), spearman_p=float(pv), pearson=float(pr[0]), pearson_p=float(pr[1]), n=int(len(li)))
log('lifetime correlations', lcorr)

# pixel-level relation tFP vs registered PL (both blurred to PL resolution)
fx_corr = {n: float(np.corrcoef(X[i].ravel(), xg.ravel())[0, 1]) for i, n in enumerate(FNAMES)}
fx_corr['PL_measured'] = float(np.corrcoef(Y, xo)[0, 1])
pix_corr = {n: float(stats.spearmanr(BX[:, FNAMES.index(n)], Y)[0]) for n in FNAMES}

# ============================================================ 6. figures
# all report figures are drawn by make_figures.py from the saved outputs (run by run.sh after this script)

# ============================================================ 7. results.json
out = dict(
    task='MICHack 1.5 sub-diffraction PL prediction',
    evaluation=dict(
        split=f'{NFOLD}-fold spatial CV: AFM field (20x10 um) cut into {NFOLD} vertical stripes of 4 um along x; '
              f'test = PL pixels whose centre lies in the stripe; train = PL pixels > {BUFFER} um away from the stripe '
              f'(buffer > 2.5x PSF sigma). PL pixels kept only if > {MARGIN} um inside the AFM field.',
        forward_model=f'high-res AFM-grid prediction (156 nm px) -> Gaussian PSF sigma={SIG:.3f} um (fitted during registration) '
                      f'convolved with 0.5 um pixel box -> sampled at registered raw PL pixel centres',
        metrics='R2 = 1 - SSE/SST over all held-out PL pixels pooled across folds (SST about the pooled measured mean); '
                'RMSE in raw PL counts; pearson_r_pooled between measured and held-out forward-projected prediction; '
                'R2_centred_per_stripe = R2 after subtracting, within each held-out stripe, the mean of measured and of predicted PL '
                '(scores only the spatial pattern, not the stripe-level offset caused by the illumination gradient); '
                'mean_within_stripe_pearson_r = average over the 5 stripes of Pearson r',
        ground_truth='No sub-diffraction PL ground truth exists: all scores are at PL (diffraction-limited) resolution after the forward model.',
        n_pl_pixels=int(NOBS)),
    registration=dict(kpfm_to_trEFM=kinfo,
                      pl_to_afm=dict(theta_deg_rel_organiser_rot95=float(REG[0]), um_per_pl_px=float(REG[1]),
                                     x0_um=float(REG[2]), y0_um=float(REG[3]), psf_sigma_um=float(SIG),
                                     R2_topography_plus_plane=float(-best.fun),
                                     note='similarity transform from the organiser rotated frame (raw[::-1] rotated 95 deg) '
                                          'to AFM um; fitted on ALL PL pixels using topography only (+linear illumination plane)')),
    results=res_tab, primary_method=PRIMARY,
    uncertainty_calibration_heldout=calib,
    feature_importance_groups=imp, ridge_standardized_coefficients_alldata=coef,
    pixel_spearman_blurred_feature_vs_PL=pix_corr,
    feature_pearson_with_x_position=fx_corr,
    trpl_lifetimes=life, lifetime_correlations=lcorr,
    features=FNAMES, groups=GROUPS)
def _nonan(o):      # strict JSON: undefined values (e.g. Pearson r of a constant prediction) become null
    if isinstance(o, dict): return {k: _nonan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_nonan(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o): return None
    return o


json.dump(_nonan(out), open(os.path.join(OUT, 'results', 'results.json'), 'w'), indent=2, allow_nan=False)
log('done')
