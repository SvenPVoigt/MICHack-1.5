"""Side-check for the registration limitation: re-fit the PL->AFM similarity transform + PSF sigma using each
AFM channel alone (same objective and multi-start Nelder-Mead as main.py, which uses topography).
No model training. Writes results.json -> registration.alternative_channels (run after main.py).
"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from common import *

MARGIN = 0.6
z = np.load(os.path.join(OUT, 'predictions', 'afm_registered_channels.npz'))
tr = np.load(os.path.join(OUT, 'cache', 'trefm.npz'))
chan = {'topo': z['raw_topo'], 'tfp': ndimage.median_filter(z['raw_tfp'], 3), 'shift': z['raw_shift'],
        'trEFM_pc2': tr['pc2'], 'skpm_potential': z['raw_potential'], 'phase': z['raw_phase'],
        'amplitude': z['raw_amplitude']}
raw = load_pl_raw()
xp, yp = raw_to_rotframe(raw.shape)


def fit(img):
    def obj(q):
        x, y = rotframe_to_afm(xp, yp, q[:4])
        ins = (x > MARGIN) & (x < 20 - MARGIN) & (y > MARGIN) & (y < 10 - MARGIN)
        if ins.sum() < 50:
            return 0.0
        xi, yi = x[ins], y[ins]
        f = sample(blur(img, abs(q[4])), xi, yi)
        A = np.c_[np.ones_like(f), f, xi, yi]
        yv = raw[ins]; c = np.linalg.lstsq(A, yv, rcond=None)[0]
        return 1 - np.var(yv - A @ c) / np.var(yv)
    best = None
    for th in np.arange(-4, 4.01, 1.0):
        for x0, y0 in [(0, -1), (0.5, -1.5), (-0.5, -0.5)]:
            s0 = np.array([th, 0.5, x0, y0, 0.6])
            r = minimize(lambda q: -obj(q), s0, method='Nelder-Mead',
                         options=dict(initial_simplex=s0 + np.vstack([np.zeros(5), np.diag([1.0, 0.02, 0.4, 0.4, 0.2])]),
                                      xatol=1e-4, fatol=1e-7, maxiter=3000))
            if best is None or r.fun < best.fun:
                best = r
    q = best.x
    return dict(theta_deg=float(q[0]), um_per_pl_px=float(q[1]), x0_um=float(q[2]), y0_um=float(q[3]),
                psf_sigma_um=float(abs(q[4])), R2_channel_plus_plane=float(-best.fun))


out = {}
for n, im in chan.items():
    out[n] = fit(im.astype(np.float64))
    print(n, {k: round(v, 3) for k, v in out[n].items()}, flush=True)
p = os.path.join(OUT, 'results', 'results.json')
R = json.load(open(p))
R['registration']['alternative_channels'] = dict(
    note='side-check: same objective as the topography registration (R2 of PL vs PSF-blurred channel + linear plane, '
         'multi-start Nelder-Mead over theta, scale, x0, y0, sigma), fitted with each channel alone; nominal scale 0.5 um/px',
    **out)
json.dump(R, open(p, 'w'), indent=2)
