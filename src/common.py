"""Shared loaders, registration and forward model for task 1.5 (sub-diffraction PL prediction)."""
import os
import numpy as np
import cv2
import igor2.binarywave as bw
from scipy import ndimage

D = os.path.join(os.environ.get('DATA_DIR', './data/zenodo_24968106'), '')
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (src/..)

NY, NX = 64, 128                      # tr-EFM grid (rows = y, cols = x)
PX = 20.0 / 128                       # AFM pixel size in um (20 um / 128 px, sfA=20/127 ~ same)
PL_PX = 0.5                           # raw PL pixel (45 um / 90 px)


def line_flatten(a, order=1):
    x = np.arange(a.shape[1])
    return np.array([r - np.polyval(np.polyfit(x, r, order), x) for r in a])


def zscore(a):
    return (a - np.nanmean(a)) / np.nanstd(a)


# ---------------------------------------------------------------- AFM channels
def load_afm():
    """Return dict of 64x128 AFM channel maps on the tr-EFM grid + KPFM offset info."""
    topo = np.load(D + 'topo.npy').astype(np.float64)
    tfp = np.load(D + 'tfp.npy').astype(np.float64)
    shift = np.load(D + 'shift.npy').astype(np.float64)
    k = bw.load(D + 'wrinkle_region_kpfm.ibw')['wave']['wData']  # (256,256,4) x,y,ch
    kp = {n: k[:, :, i].T.astype(np.float64) for i, n in
          enumerate(['kpfm_height', 'amplitude', 'phase', 'potential'])}
    topo_f = line_flatten(topo)
    # --- register KPFM (20x20 um, 256^2) to tr-EFM (20x10 um, 128x64) via topography
    kh = line_flatten(kp['kpfm_height'])
    kh2 = cv2.resize(kh.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA)
    T = topo_f[4:-4, 4:-4].astype(np.float32)
    r = cv2.matchTemplate(kh2, T, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    dx0, dy0 = loc[0] - 4, loc[1] - 4
    # sub-pixel refinement with ECC (translation only) on the 128-grid
    warp = np.array([[1, 0, dx0], [0, 1, dy0]], np.float32)
    tmpl = topo_f.astype(np.float32)
    try:
        _, warp = cv2.findTransformECC(tmpl, kh2, warp, cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 1)
    except cv2.error:
        pass
    dx, dy = float(warp[0, 2]), float(warp[1, 2])
    out = dict(topo=topo_f * 1e9, tfp=tfp * 1e6, shift=shift)   # nm, us, Hz
    for n, im in kp.items():
        im = line_flatten(im) if n in ('kpfm_height', 'potential', 'phase') else im
        im2 = cv2.resize(im.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA)
        M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        out[n] = cv2.warpAffine(im2, M, (NX, NY), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REFLECT).astype(np.float64)
    out['kpfm_height'] *= 1e9
    out['potential'] *= 1e3  # mV
    info = dict(kpfm_template_ncc=float(mx), kpfm_offset_px_128grid=[dx, dy],
                kpfm_ncc_after=float(np.corrcoef(out['kpfm_height'].ravel(), out['topo'].ravel())[0, 1]))
    return out, info


def trefm_features(nbin=100, ncomp=3, cache=None):
    """Stream instfreq.npy (64x128x40000, memmap) row by row, bin the transient window 4000:20000
    (1.6 ms at 10 MHz) and return PCA scores + a simple recovery time constant per pixel."""
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    m = np.load(D + 'instfreq.npy', mmap_mode='r')
    t0, t1 = 3900, 19900
    L = (t1 - t0) // nbin
    B = np.empty((NY, NX, L), np.float32)
    for i in range(NY):
        row = np.asarray(m[i, :, t0:t1], dtype=np.float32)
        B[i] = row.reshape(NX, L, nbin).mean(-1)
    pre = np.asarray(m[:, :, 2000:3900]).mean(-1)          # pre-trigger baseline per pixel
    B = B - pre[..., None]
    X = B.reshape(-1, L)
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    scores = (U[:, :ncomp] * S[:ncomp]).reshape(NY, NX, ncomp)
    # orient PC1 so that it correlates positively with dip depth
    depth = -B.min(-1)
    for c in range(ncomp):
        if np.corrcoef(scores[..., c].ravel(), depth.ravel())[0, 1] < 0:
            scores[..., c] *= -1
            Vt[c] *= -1
    # recovery time: time after the minimum at which the signal recovers 63 % back to baseline
    tbin = nbin / 10e6 * 1e6   # us per bin
    imin = B.argmin(-1)
    rec = np.zeros((NY, NX))
    for i in range(NY):
        for j in range(NX):
            tr = ndimage.uniform_filter1d(B[i, j], 3)
            k0 = imin[i, j]
            thr = tr[k0] * (1 - 0.632)
            idx = np.nonzero(tr[k0:] > thr)[0]
            rec[i, j] = (idx[0] if len(idx) else L - k0) * tbin
    res = dict(pc1=scores[..., 0], pc2=scores[..., 1], pc3=scores[..., 2], dip_depth=depth,
               t_recover=rec, mean_trace=mu, comps=Vt[:ncomp], sv=S[:10],
               time_us=(np.arange(L) * nbin + t0 - 4000) / 10.0)
    if cache:
        np.savez(cache, **res)
    return res


# ---------------------------------------------------------------- PL + registration
def load_pl_raw():
    return np.loadtxt(D + 'PL_brightness_raw.txt')


def organiser_rot_matrix(shape=(90, 90), angle=95):
    h, w = shape
    return cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)


def raw_to_rotframe(shape=(90, 90)):
    """(row,col) of raw PL pixel -> (x', y') in the organiser's rotated frame
    (rot = warpAffine(raw[::-1], R95)); PL_brightness_ROI = rot[30:52, 25:65]."""
    h, w = shape
    r, c = np.mgrid[:h, :w]
    rf = (h - 1) - r
    M = organiser_rot_matrix(shape)
    xp = M[0, 0] * c + M[0, 1] * rf + M[0, 2]
    yp = M[1, 0] * c + M[1, 1] * rf + M[1, 2]
    return xp, yp


def rotframe_to_afm(xp, yp, p):
    """similarity transform rot-frame (px) -> AFM (um). p = (theta_deg, scale_um_per_px, x0, y0).
    Reference point is the organiser ROI origin (x'=25, y'=30)."""
    th = np.deg2rad(p[0]); s = p[1]
    u, v = xp - 25.0, yp - 30.0
    x = s * (np.cos(th) * u - np.sin(th) * v) + p[2]
    y = s * (np.sin(th) * u + np.cos(th) * v) + p[3]
    return x, y


def blur(img, sigma_um):
    """Forward PSF: Gaussian (sigma_um) convolved with the 0.5 um PL pixel box (approx. Gaussian)."""
    s = np.sqrt(sigma_um ** 2 + PL_PX ** 2 / 12.0) / PX
    return ndimage.gaussian_filter(img, s, mode='nearest')


def sample(img, x_um, y_um):
    """bilinear sampling of an AFM-grid image at AFM coordinates (um; pixel centres at (i+0.5)*PX)."""
    return ndimage.map_coordinates(img, [y_um / PX - 0.5, x_um / PX - 0.5], order=1, mode='nearest')


def forward_matrix(x_um, y_um, sigma_um, trunc=3.5):
    """Sparse linear operator A (n_obs x NY*NX): each PL pixel = Gaussian-weighted mean of AFM pixels
    (same model as blur()+sample() but written explicitly so models can be trained through it)."""
    from scipy import sparse
    s = np.sqrt(sigma_um ** 2 + PL_PX ** 2 / 12.0)
    yy, xx = np.mgrid[:NY, :NX]
    xc = (xx.ravel() + 0.5) * PX
    yc = (yy.ravel() + 0.5) * PX
    rows, cols, vals = [], [], []
    for i, (x, y) in enumerate(zip(x_um, y_um)):
        d2 = (xc - x) ** 2 + (yc - y) ** 2
        idx = np.nonzero(d2 < (trunc * s) ** 2)[0]
        w = np.exp(-0.5 * d2[idx] / s ** 2)
        rows.append(np.full(len(idx), i)); cols.append(idx); vals.append(w / w.sum())
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(x_um), NY * NX))
