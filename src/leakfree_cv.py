"""Leak-free evaluation protocol for task 1.5 (this is the headline protocol).

Differences from main.py (whose scores are kept only as a labelled comparison):
 1. FOLDS ARE LABEL-FREE: a PL pixel's stripe is set by its x position in a PRIOR geometry that uses no PL values
    (organiser frame = flip + 95 deg rotation, nominal 0.5 um per PL pixel, ROI origin at the AFM field corner).
 2. REGISTRATION PER FOLD: the similarity transform and the PSF width are re-fitted for every fold on the
    training PL pixels only (same objective and multi-start search as main.py).
 3. NESTED MODEL SELECTION: MLP width and number of training steps are chosen per outer fold by an inner
    leave-one-stripe-out cross-validation over the training stripes only, with the registration re-fitted for
    every inner split on its inner-training pixels. The grid below was fixed for this re-analysis, after earlier
    exploratory work on the same field (which had settled on 8 hidden units / 300 steps).
 4. Exact per-fold interval coverage (fold-specific noise term).
Everything else (features, forward model, buffer, margin, ensemble of 8, Poisson bootstrap, optimiser) is as in main.py.

Usage: DATA_DIR=... python -I src/leakfree_cv.py      -> results/leakfree_cv.json, predictions/pl_pixels_leakfree_oof.csv
"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression, RidgeCV
from common import OUT, load_pl_raw, raw_to_rotframe, rotframe_to_afm, forward_matrix, blur, sample

torch.set_num_threads(4)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
MARGIN, BUFFER, NFOLD, M_ENS = 0.6, 1.5, 5, 8
GRID = [(h, s) for h in (4, 8, 32) for s in (100, 300, 1000)]       # (hidden units, training steps); fixed in advance
PRIOR = np.array([0.0, 0.5, 0.25, -0.25])                           # theta, um/px, x0, y0: nominal, no PL values used
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)
def r2(y, p): return float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))

z = np.load(os.path.join(OUT, 'predictions', 'afm_registered_channels.npz'))
names = [str(n) for n in z['names']]; X = z['stack'].astype(np.float64); topo = z['raw_topo'].astype(np.float64)
TOPO = [names.index('topo')]; TG = [names.index(c) for c in ('topo', 'topo_grad', 'topo_lap')]; ALL = list(range(len(names)))
TE = TG + [names.index(c) for c in ('tfp', 'shift', 'trEFM_pc2', 'trEFM_trecover')]
raw = load_pl_raw(); xp, yp = raw_to_rotframe(raw.shape)
xprior, yprior = rotframe_to_afm(xp, yp, PRIOR)
edges = np.linspace(0, 20, NFOLD + 1)


def inside(x, y): return (x > MARGIN) & (x < 20 - MARGIN) & (y > MARGIN) & (y < 10 - MARGIN)


def register(mask):
    """fit (theta, scale, x0, y0, sigma) on the raw PL pixels in `mask` only."""
    def obj(q):
        x, y = rotframe_to_afm(xp[mask], yp[mask], q[:4]); ins = inside(x, y)
        if ins.sum() < 50: return 0.0
        f = sample(blur(topo, abs(q[4])), x[ins], y[ins])
        D = np.c_[np.ones_like(f), f, x[ins], y[ins]]; yv = raw[mask][ins]
        c = np.linalg.lstsq(D, yv, rcond=None)[0]
        return 1 - np.var(yv - D @ c) / np.var(yv)
    best = None
    for th in np.arange(-4, 4.01, 1.0):
        for x0, y0 in [(0, -1), (0.5, -1.5), (-0.5, -0.5)]:
            s0 = np.array([th, 0.5, x0, y0, 0.6])
            r = minimize(lambda q: -obj(q), s0, method='Nelder-Mead',
                         options=dict(initial_simplex=s0 + np.vstack([np.zeros(5), np.diag([1.0, 0.02, 0.4, 0.4, 0.2])]),
                                      xatol=1e-4, fatol=1e-7, maxiter=3000))
            if best is None or r.fun < best.fun: best = r
    q = best.x.copy(); q[4] = abs(q[4])
    return q, float(-best.fun)


def fit_ensemble(A, Y, cols, tr_idx, h, steps, M=M_ENS, seed0=0):
    """as main.fit_ensemble (pixel-wise MLP ensemble trained through the forward operator A), with width h."""
    At = torch.tensor(A[tr_idx].toarray(), dtype=torch.float32, device=DEV)
    mu, sd = Y[tr_idx].mean(), Y[tr_idx].std()
    yt = torch.tensor((Y[tr_idx] - mu) / sd, dtype=torch.float32, device=DEV)
    xt = torch.tensor(np.tile(X[cols], (M, 1, 1))[None], dtype=torch.float32, device=DEV)
    torch.manual_seed(seed0); rng = np.random.default_rng(seed0)
    w = torch.tensor(rng.poisson(1.0, (M, len(tr_idx))), dtype=torch.float32, device=DEV)
    cin = len(cols)
    net = torch.nn.Sequential(torch.nn.Conv2d(cin * M, h * M, 1, groups=M), torch.nn.GELU(),
                              torch.nn.Conv2d(h * M, h * M, 1, groups=M), torch.nn.GELU(),
                              torch.nn.Conv2d(h * M, M, 1, groups=M)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        pred = net(xt)[0].reshape(M, -1) @ At.T
        loss = ((w * (pred - yt) ** 2).sum(1) / w.sum(1)).sum()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        return net(xt)[0].cpu().numpy().reshape(M, -1) * sd + mu          # (M, 8192) in PL counts


rows = []; folds = []
for k in range(NFOLD):
    cand_tr = (xprior < edges[k] - BUFFER) | (xprior > edges[k + 1] + BUFFER)          # label-free
    cand_te = (xprior >= edges[k]) & (xprior < edges[k + 1])
    q, obj_tr = register(cand_tr)
    xa, ya = rotframe_to_afm(xp, yp, q[:4]); ins = inside(xa, ya)
    use = ins & (cand_tr | cand_te)
    rr, cc = np.nonzero(use); x, y, Y = xa[use], ya[use], raw[use]
    is_te = cand_te[use]; tr = np.nonzero(~is_te)[0]; te = np.nonzero(is_te)[0]
    gap = float(np.min(np.abs(x[tr][:, None] - x[te][None, :])))                       # actual train-test distance in x
    A = forward_matrix(x, y, q[4])
    BX = np.stack([A @ X[c].ravel() for c in range(len(names))], 1)
    P = {}
    P['constant_mean'] = np.full(len(te), Y[tr].mean())
    for tag, cols, rdg in [('linear_topography', TOPO, False), ('ridge_topography_group', TG, True),
                           ('ridge_all_channels', ALL, True), ('ridge_topography_plus_trEFM', TE, True)]:
        m = (RidgeCV(alphas=np.logspace(-3, 3, 13)) if rdg else LinearRegression()).fit(BX[tr][:, cols], Y[tr])
        P[tag] = m.predict(BX[te][:, cols])
    # ---- nested selection of (h, steps): inner leave-one-stripe-out over the training stripes (prior x), same buffer
    xpr = xprior[use]
    # The registration is re-fitted for every inner split too (on the inner-training pixels only), so that the inner
    # validation stripe is never seen by the registration that is used to score it.
    inner = []
    for j in range(NFOLD):
        if j == k: continue
        m_it = cand_tr & ((xprior < edges[j] - BUFFER) | (xprior > edges[j + 1] + BUFFER))
        m_va = cand_tr & (xprior >= edges[j]) & (xprior < edges[j + 1])
        if m_va.sum() < 20 or m_it.sum() < 80: continue
        qi, _ = register(m_it)
        xi, yi = rotframe_to_afm(xp, yp, qi[:4]); ini = inside(xi, yi)
        ui = ini & (m_it | m_va)
        if (ini & m_va).sum() < 20 or (ini & m_it).sum() < 50: continue
        Ai = forward_matrix(xi[ui], yi[ui], qi[4]); Yi = raw[ui]; va_i = m_va[ui]
        inner.append((j, Ai, Yi, np.nonzero(~va_i)[0], np.nonzero(va_i)[0]))
    score = {}
    for (h, s) in GRID:
        yy_, pp_ = [], []
        for (j, Ai, Yi, it, va) in inner:
            e = fit_ensemble(Ai, Yi, TG, it, h, s, seed0=1000 * k + 10 * j)
            pp_.append((Ai[va] @ e.T).mean(1)); yy_.append(Yi[va])
        score[(h, s)] = r2(np.concatenate(yy_), np.concatenate(pp_))
    hb, sb = max(score, key=score.get)
    e = fit_ensemble(A, Y, TG, tr, hb, sb, seed0=100 * k)
    fw = (A @ e.T)                                                                      # (n, M)
    P['mlp_topography_nested'] = fw.mean(1)[te]
    ens_std = fw.std(1)[te]; noise = float(np.sqrt(np.mean((fw.mean(1)[tr] - Y[tr]) ** 2)))
    e0 = fit_ensemble(A, Y, TG, tr, 8, 300, seed0=100 * k)                              # the earlier, CV-tuned setting
    P['mlp_topography_h8_300steps_as_in_main'] = (A @ e0.T).mean(1)[te]
    ea = fit_ensemble(A, Y, ALL, tr, 8, 300, seed0=100 * k + 50)
    P['mlp_all_channels_h8_300steps'] = (A @ ea.T).mean(1)[te]
    for i, t in enumerate(te):
        rows.append(dict(raw_row=int(rr[t]), raw_col=int(cc[t]), fold=k, x_prior_um=float(xpr[t]), x_um=float(x[t]), y_um=float(y[t]),
                         PL_measured=float(Y[t]), ens_std=float(ens_std[i]), noise_term=noise, **{'oof_' + n: float(p[i]) for n, p in P.items()}))
    folds.append(dict(fold=k, n_train=int(len(tr)), n_test=int(len(te)), min_train_test_gap_x_um=gap,
                      theta_deg=float(q[0]), um_per_pl_px=float(q[1]), x0_um=float(q[2]), y0_um=float(q[3]), psf_sigma_um=float(q[4]),
                      registration_objective_R2_train=obj_tr, selected_hidden=int(hb), selected_steps=int(sb),
                      inner_cv_R2={f'h{h}_s{s}': v for (h, s), v in score.items()}, noise_term_counts=noise))
    log(f'fold {k}: train {len(tr)} test {len(te)} gap {gap:.2f} reg {np.round(q, 3)} selected h={hb} steps={sb}')

df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'predictions', 'pl_pixels_leakfree_oof.csv'), index=False)
y = df.PL_measured.values; meths = [c[4:] for c in df.columns if c.startswith('oof_')]
res = {m: dict(R2=r2(y, df['oof_' + m].values), RMSE_counts=rmse(y, df['oof_' + m].values),
               R2_per_fold=[r2(y[df.fold == k], df['oof_' + m].values[df.fold == k]) for k in range(NFOLD)]) for m in meths}


def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    blk = (df.x_um // 2).astype(int).values * 10 + (df.y_um // 2).astype(int).values            # 2 x 2 um blocks, fitted coordinates
    idx = [np.nonzero(blk == u)[0] for u in np.unique(blk)]; d = []
    for _ in range(n):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        d.append(r2(y[s], df['oof_' + a].values[s]) - r2(y[s], df['oof_' + b].values[s]))
    d = np.array(d)
    pf = [res[a]['R2_per_fold'][k] - res[b]['R2_per_fold'][k] for k in range(NFOLD)]
    return dict(pooled_delta_R2=res[a]['R2'] - res[b]['R2'], delta_RMSE_counts=res[a]['RMSE_counts'] - res[b]['RMSE_counts'],
                block_bootstrap_95ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                frac_positive=float(np.mean(d > 0)), per_fold_delta_R2=pf, folds_won=int(np.sum(np.array(pf) > 0)), n_blocks=len(idx))


P_ = 'mlp_topography_nested'
tot = np.sqrt(df.ens_std.values ** 2 + df.noise_term.values ** 2); zz = (y - df['oof_' + P_].values) / tot
cov = lambda m: {f'coverage_{int(q * 100)}': float(np.mean(np.abs(zz[m]) < stats.norm.ppf(0.5 + q / 2))) for q in (0.5, 0.68, 0.9, 0.95)}
par = np.array([[f[k] for k in ('theta_deg', 'um_per_pl_px', 'x0_um', 'y0_um', 'psf_sigma_um')] for f in folds])
out = dict(
    evaluated_on='real data; 5-fold spatial cross-validation at PL (diffraction-limited) resolution through the PSF forward '
                 'model; no ground truth at AFM resolution',
    protocol='folds from a label-free prior geometry; registration and PSF width fitted per fold on training PL pixels only; '
             'MLP width and steps chosen per fold by inner leave-one-stripe-out CV on the training stripes, registration re-fitted per inner split; grid fixed for this re-analysis: '
             + str(GRID) + '; buffer 1.5 um (optical footprints of the closest train/test pixels still overlap slightly)',
    n_pl_pixels=int(len(y)), primary_method=P_, results=res,
    differences={'nested_mlp_minus_linear_topography': boot(P_, 'linear_topography'),
                 'nested_mlp_minus_ridge_topography_group': boot(P_, 'ridge_topography_group'),
                 'ridge_topography_group_minus_linear_topography': boot('ridge_topography_group', 'linear_topography'),
                 'ridge_all_channels_minus_ridge_topography_group': boot('ridge_all_channels', 'ridge_topography_group'),
                 'ridge_topography_plus_trEFM_minus_ridge_topography_group': boot('ridge_topography_plus_trEFM', 'ridge_topography_group'),
                 'method': 'paired difference of pooled held-out R2; 95% spatial block bootstrap (2 x 2 um blocks, 4000 draws) on fixed predictions in one field; no retraining uncertainty'},
    uncertainty=dict(pooled=cov(np.ones(len(y), bool)), per_stripe={f'stripe{k + 1}': cov((df.fold == k).values) for k in range(NFOLD)},
                     spearman_abs_err_vs_ens_std=float(stats.spearmanr(np.abs(y - df['oof_' + P_].values), df.ens_std.values)[0]),
                     mean_ens_std_counts=float(df.ens_std.mean()), noise_term_per_fold_counts=[f['noise_term_counts'] for f in folds],
                     definition='interval = held-out forward-projected ensemble mean +/- z*sqrt(ens_std^2 + that fold\'s training-residual RMS^2); exact per fold'),
    folds=folds,
    registration_spread_over_training_folds=dict(
        parameters=['theta_deg', 'um_per_pl_px', 'x0_um', 'y0_um', 'psf_sigma_um'],
        mean=[float(v) for v in par.mean(0)], sd=[float(v) for v in par.std(0, ddof=1)],
        min=[float(v) for v in par.min(0)], max=[float(v) for v in par.max(0)],
        note='five fits, each without one 4 um stripe (+ buffer), on overlapping training sets; stability of the fitted parameters '
             '(x0, y0 = offsets at the ROI origin), not a geometric accuracy: absolute accuracy is unknown (no landmarks)'))
json.dump(out, open(os.path.join(OUT, 'results', 'leakfree_cv.json'), 'w'), indent=1, allow_nan=False)
for m in meths: log(f'{m:42s} R2={res[m]["R2"]:.3f} RMSE={res[m]["RMSE_counts"]:.1f}', np.round(res[m]['R2_per_fold'], 2))
log(json.dumps(out['differences'], indent=0)[:1500]); log(out['uncertainty']); log(out['registration_spread_over_training_folds'])
