"""Report figures for task 1.5 from the raw data and saved predictions only (no training).

Source figures:  figures/source_afm_channels.png, source_pl_optical.png, source_trefm_curves.png,
                 source_trefm_provenance.png (instfreq.npy vs wrinkle705_00.h5, single rows read with h5py)
Model figures:   figures/model_schematic.png, model_registered_channels.png, model_prediction_maps.png,
                 model_cv_comparison.png, model_heldout_errors.png, model_limitations.png, model_lifetime.png
(the last four model figures replace fig1-fig4 that main.py used to draw).
Usage: DATA_DIR=/path/to/zenodo_24968106 python -I src/make_figures.py   (or ./run.sh figures)
"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
from matplotlib.lines import Line2D
from scipy import ndimage, stats
from scipy.optimize import curve_fit
import igor2.binarywave as bw
import h5py
from common import *

FIG = os.path.join(OUT, 'figures'); PRED = os.path.join(OUT, 'predictions')
os.makedirs(FIG, exist_ok=True)
DPI = 120
R = json.load(open(os.path.join(OUT, 'results', 'results.json')))
REGd = R['registration']['pl_to_afm']
REG = [REGd['theta_deg_rel_organiser_rot95'], REGd['um_per_pl_px'], REGd['x0_um'], REGd['y0_um']]
SIG = REGd['psf_sigma_um']
EXT = (0, 20, 0, 10)
NICE = {'topo': 'topography (nm, line-flattened)', 'topo_grad': '|grad topography| (nm/um)',
        'topo_lap': '-LoG(topography) (a.u.)', 'tfp': 'tFP (us, 3x3 median)', 'shift': 'frequency shift (Hz)',
        'trEFM_pc2': 'tr-EFM PC2 score (a.u.)', 'trEFM_trecover': 'tr-EFM 63% recovery time (us; quantised to 10 us bins)',
        'skpm_potential': 'SKPM potential (mV, line-flattened)', 'phase': 'phase (deg, line-flattened)',
        'amplitude': 'amplitude (file units)'}
MNAME = {'a_constant_mean': '(a) constant train mean', 'b_linear_topography': '(b) linear, topography',
         'c_linear_all_channels': '(c) linear OLS, all 10 channels', 'c2_ridge_all_channels': "(c') ridge, all 10 channels",
         'd_interpolated_measured_PL': '(d) interpolated measured PL', 'ridge_topography_group': 'ridge, 3 topography features',
         'mlp_ensemble_topography_group': 'MLP ensemble, 3 topo features (primary)',
         'mlp_ensemble_all_channels': 'MLP ensemble, all channels', 'cnn3x3_ensemble_all_channels': '3x3 CNN ensemble, all channels'}
GNAME = {'topography': 'topography', 'trEFM': 'tr-EFM', 'SKPM': 'SKPM', 'phase_amp': 'phase/amplitude'}
PRIMARY = R['primary_method']


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=DPI, bbox_inches='tight'); plt.close(fig)
    if os.path.getsize(p) > 450e3:      # noisy maps compress badly: re-save as 256-colour palette PNG
        from PIL import Image
        Image.open(p).convert('RGB').quantize(256, method=Image.Quantize.MEDIANCUT).save(p, optimize=True)
    print('wrote', name, f'{os.path.getsize(p) / 1e3:.0f} kB')


def show(ax, a, title, cmap='viridis', lo=1, hi=99, extent=EXT, cbl=None, sym=False, **kw):
    v0, v1 = np.nanpercentile(a, [lo, hi])
    if sym:
        v1 = max(abs(v0), abs(v1)); v0 = -v1
    h = ax.imshow(a, origin='lower', cmap=cmap, vmin=v0, vmax=v1, extent=extent, **kw)
    ax.set_title(title, fontsize=9)
    cb = plt.colorbar(h, ax=ax, fraction=0.025 if extent[1] - extent[0] > 1.5 * (extent[3] - extent[2]) else 0.046, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    if cbl: cb.set_label(cbl, fontsize=7)
    ax.tick_params(labelsize=7)
    return h


HAVE_DATA = os.path.exists(D + 'topo.npy')
if not HAVE_DATA:
    print('DATA_DIR not found (%s): skipping source_* figures that need the raw data / HDF5' % D)
if HAVE_DATA:
    # ======================================================================= raw data
    topo_raw = np.load(D + 'topo.npy') * 1e9
    tfp_raw = np.load(D + 'tfp.npy') * 1e6
    shift_raw = np.load(D + 'shift.npy')
    kw = bw.load(D + 'wrinkle_region_kpfm.ibw')['wave']['wData']
    kp = {n: kw[:, :, i].T for i, n in enumerate(['height', 'amplitude', 'phase', 'potential'])}
    pl_raw = load_pl_raw()
    pl_roi = np.load(D + 'PL_brightness_ROI.npy')
    z = np.load(os.path.join(PRED, 'afm_registered_channels.npz'))
    dyk = R['registration']['kpfm_to_trEFM']['kpfm_offset_px_128grid'][1] * PX   # um, strip offset in KPFM frame

    # ---------------------------------------------------------------- source: AFM
    fig, ax = plt.subplots(3, 3, figsize=(15, 10.5), gridspec_kw=dict(height_ratios=[1, 1.6, 1.6]))
    show(ax[0, 0], topo_raw, 'topo.npy: height, raw/unflattened (nm)\n128x64 px, 156 nm/px', 'afmhot')
    show(ax[0, 1], tfp_raw, 'tfp.npy: time to frequency peak (us)', 'viridis')
    show(ax[0, 2], shift_raw, 'shift.npy: frequency shift (Hz)', 'viridis')
    for a_ in ax[0]: a_.set_xlabel('x (um)', fontsize=7); a_.set_ylabel('y (um)', fontsize=7)
    kext = (0, 20, 0, 20)
    items = [('height', line_flatten(kp['height']) * 1e9, 'height, line-flattened (nm)', 'afmhot'),
             ('amplitude', kp['amplitude'] * 1e9, 'amplitude (nm, if file unit is m)', 'viridis'),
             ('phase', line_flatten(kp['phase']), 'phase (deg), line-flattened', 'viridis'),
             ('potential', line_flatten(kp['potential']) * 1e3, 'nap (SKPM) potential (mV), line-flattened', 'viridis')]
    slots = [ax[1, 0], ax[1, 1], ax[2, 0], ax[2, 1]]
    for a_, (n, im_, t, cm) in zip(slots, items):
        show(a_, im_, 'wrinkle_region_kpfm.ibw: ' + t, cm, extent=kext)
        a_.add_patch(Rectangle((0, dyk), 20, 10, fill=False, ec='cyan', lw=1.2, ls='--'))
        a_.set_xlabel('x (um)', fontsize=7); a_.set_ylabel('y (um)', fontsize=7)
    ax[1, 0].text(0.3, dyk - 0.9, 'dashed: tr-EFM field (registered)', color='cyan', fontsize=7, weight='bold')
    for a_ in (ax[1, 2], ax[2, 2]): a_.axis('off')
    summ = ("Dataset summary (zenodo 24968106)\n\n"
            "tr-EFM image (wrinkle705):\n  20 x 10 um, 128 x 64 px (156 nm/px)\n"
            "  topo.npy, tfp.npy, shift.npy: 64x128 maps\n"
            "  instfreq.npy: 64x128x40000 inst. frequency,\n    10 MHz, 4 ms/pixel, trigger at sample 4000\n"
            "  wrinkle705.ibw: 4 channels; HeightTrace is\n    identical to topo.npy, the other three are\n    constant (inf / 0 / 0) -> not used, not shown\n"
            "  wrinkle705_00.h5 (14 GB): raw averaged\n    deflection + its own processing (Fig. 4)\n\n"
            "SKPM image (wrinkle_region_kpfm.ibw):\n  20 x 20 um, 256 x 256 px (78 nm/px),\n  AC mode, 2024-06-26; the tr-EFM field is its\n"
            f"  vertical centre (offset {dyk:.2f} um, NCC "
            f"{R['registration']['kpfm_to_trEFM']['kpfm_ncc_after']:.3f})\n\n"
            "PL: 90 x 90 px raw (0.5 um/px), 22 x 40 ROI,\n  6 TRPL traces (Fig. 2)")
    ax[1, 2].text(0, 1, summ, va='top', family='monospace', fontsize=8, transform=ax[1, 2].transAxes)
    fig.suptitle('Source AFM data (images shown as stored, origin lower-left; only line-flattening applied where stated)', fontsize=10)
    plt.tight_layout(); save(fig, 'source_afm_channels.png')

    # ---------------------------------------------------------------- source: PL + TRPL
    xp, yp = raw_to_rotframe(pl_raw.shape)
    xa, ya = rotframe_to_afm(xp, yp, REG)
    roi_mask = ((xp >= 24.5) & (xp < 64.5) & (yp >= 29.5) & (yp < 51.5)).astype(float)
    afm_mask = ((xa >= 0) & (xa <= 20) & (ya >= 0) & (ya <= 10)).astype(float)
    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.35, 1.2])
    a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1]); a2 = fig.add_subplot(gs[2])
    v0, v1 = np.percentile(pl_raw[pl_raw > 0], [1, 99.5])
    h = a0.imshow(pl_raw, origin='lower', cmap='inferno', vmin=v0, vmax=v1, extent=(0, 45, 0, 45))
    cb = plt.colorbar(h, ax=a0, fraction=0.046); cb.set_label('counts', fontsize=7); cb.ax.tick_params(labelsize=7)
    g = (np.arange(90) + 0.5) * 0.5
    a0.contour(g, g, roi_mask, [0.5], colors='cyan', linewidths=1.2)
    a0.contour(g, g, afm_mask, [0.5], colors='lime', linewidths=1.2, linestyles='--')
    a0.set_title('PL_brightness_raw.txt (90x90 px, 0.5 um/px)', fontsize=9)
    a0.set_xlabel('raw col x 0.5 (um)', fontsize=7); a0.set_ylabel('raw row x 0.5 (um)', fontsize=7); a0.tick_params(labelsize=7)
    a0.legend(handles=[Line2D([], [], color='cyan', label="organiser ROI (rot[30:52,25:65])"),
                       Line2D([], [], color='lime', ls='--', label='AFM field, our registration')], fontsize=7, loc='lower left')
    show(a1, pl_roi, 'PL_brightness_ROI.npy (22x40 px = organiser frame:\nraw[::-1] rotated 95 deg, cropped)', 'inferno',
         extent=(0, 20, 0, 11), cbl='counts')
    a1.set_xlabel('x (um, 0.5 um/px)', fontsize=7); a1.set_ylabel('y (um)', fontsize=7)
    lt = pd.read_csv(os.path.join(PRED, 'trpl_lifetimes.csv'))
    cols = {'A': '#c0392b', 'B': '#e67e22', 'C': '#d4ac0d', 'D': '#2471a3', 'E': '#17a589', 'F': '#7d3c98'}
    for lab, typ, i in [('A', 'peak', 1), ('B', 'peak', 2), ('C', 'peak', 3), ('D', 'valley', 1), ('E', 'valley', 2), ('F', 'valley', 3)]:
        d = np.loadtxt(D + f'{typ}{i}_640nm_histogram_data.txt')
        t = d[:, 0] / 1000.0; hh = d[:, 1]; k0 = int(np.argmax(hh))
        a2.semilogy(t[k0:k0 + 4000] - t[k0], ndimage.uniform_filter1d(hh[k0:k0 + 4000].astype(float), 3), color=cols[lab],
                    lw=0.6, alpha=0.6, label=f'{lab} ({typ}{i}_640nm, <tau>={lt.set_index("label").tau_avg_ns[lab]:.1f} ns)')
        # same stretched-exponential fit as main.py (refit here; tau/beta checked against trpl_lifetimes.csv)
        sl = slice(k0, k0 + int(800 / (t[1] - t[0]))); t_, h_ = t[sl] - t[k0], hh[sl]
        pf_, _ = curve_fit(lambda x, a, tau, b_, c: a * np.exp(-(x / tau) ** b_) + c, t_, h_, p0=(h_[0], 50, 0.6, h_[-50:].mean()),
                           bounds=((0, 1, 0.1, 0), (np.inf, 2000, 1, np.inf)), maxfev=20000)
        assert abs(pf_[1] - lt.set_index('label').tau_stretch_ns[lab]) < 0.05, (lab, pf_[1])
        a2.semilogy(t_, pf_[0] * np.exp(-(t_ / pf_[1]) ** pf_[2]) + pf_[3], color=cols[lab], lw=1.4, ls='-' if typ == 'peak' else '--')
    a2.axvspan(0, 800, color='#eeeeee', zorder=0)
    a2.text(790, 30, 'shaded: fit window 0-800 ns', ha='right', fontsize=7, color='gray')
    a2.add_artist(a2.legend(fontsize=6.3, loc='upper center'))
    a2.legend(handles=[Line2D([], [], color='k', lw=0.6, alpha=0.6, label='data'), Line2D([], [], color='k', lw=1.4, label='stretched-exp fit (peak: solid, valley: dashed)')],
              fontsize=6.3, loc='lower left')
    a2.set_xlim(0, 850); a2.set_xlabel('time after peak (ns; file time column, 256 ps bins)', fontsize=7)
    a2.set_ylabel('counts per bin (3-bin running mean)', fontsize=7); a2.tick_params(labelsize=7)
    a2.set_title('TRPL histograms at 6 spots (peak*/valley*_640nm_histogram_data.txt)', fontsize=9)
    plt.tight_layout(); save(fig, 'source_pl_optical.png')

    # ---------------------------------------------------------------- source: tr-EFM curves (memmap; single pixels only)
    m = np.load(D + 'instfreq.npy', mmap_mode='r')
    tr = np.load(os.path.join(OUT, 'cache', 'trefm.npz'))
    qs = [5, 50, 95]
    sel = []
    for q in qs:
        v = np.percentile(shift_raw, q); dist = np.abs(shift_raw - v)
        inner = np.full(dist.shape, np.inf); inner[5:-5, 5:-5] = dist[5:-5, 5:-5]      # >= 5 px from every edge
        k = int(np.argmin(inner.ravel())); sel.append((k // NX, k % NX, q))
    tt = (np.arange(40000) - 4000) / 10.0       # us after trigger
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1, 1.6, 1.1]))
    x0_ = np.asarray(m[50, 50], dtype=np.float64)
    ax[0].plot(tt / 1000, x0_, lw=0.5, color='k')
    ax[0].set_xlabel('time after trigger (ms)', fontsize=7); ax[0].set_ylabel('instfreq (Hz)', fontsize=7)
    ax[0].set_title('instfreq.npy[50, 50, :], full 4 ms\n(edges: filter artefacts, -2.7e5 Hz, off scale)', fontsize=9)
    ax[0].set_ylim(-15, 8); ax[0].tick_params(labelsize=7)
    ax[0].axvspan((3900 - 4000) / 1e4, (19900 - 4000) / 1e4, color='orange', alpha=0.2, label='window used (3900-19900)')
    ax[0].legend(fontsize=7)
    ccol = ['#2471a3', '#555555', '#c0392b']
    for (r, c, q), cc in zip(sel, ccol):
        x = np.asarray(m[r, c, 3500:20000], dtype=np.float64); x = x - np.asarray(m[r, c, 2000:3900]).mean()
        ax[1].plot(tt[3500:20000], x, lw=0.4, color=cc, alpha=0.35)
        ax[1].plot(tt[3500:20000].reshape(-1, 100).mean(1), x.reshape(-1, 100).mean(1), lw=1.6, color=cc,
                   label=f'pixel (row {r}, col {c}): shift = {shift_raw[r, c]:.0f} Hz ({q}th pct), tFP = {tfp_raw[r, c]:.1f} us')
    ax[1].plot(tr['time_us'] + 5, tr['mean_trace'], 'k--', lw=1.2, label='mean over all 8192 pixels (10 us bins)')
    ax[1].axvline(0, color='k', lw=0.5)
    ax[1].set_xlabel('time after trigger (us)', fontsize=7); ax[1].set_ylabel('instfreq - pre-trigger mean (Hz)', fontsize=7)
    ax[1].set_title('tr-EFM transients (thin: 10 MHz samples, bold: 10 us bins)\npixels at 5/50/95th pct of shift.npy, >= 5 px from edges', fontsize=9)
    ax[1].legend(fontsize=6.5, loc='lower right'); ax[1].tick_params(labelsize=7); ax[1].set_xlim(-50, 1650)
    for i, cc in zip(range(3), ['k', '#2471a3', '#c0392b']):
        ax[2].plot(tr['time_us'] + 5, tr['comps'][i] * tr['sv'][i] / np.sqrt(8192), color=cc,
                   label=f'PC{i + 1} x sv/sqrt(N)' + (' (dropped: r=-0.998 with shift)' if i == 0 else ' (used)' if i == 1 else ''))
    ax[2].axhline(0, color='gray', lw=0.5)
    ax[2].set_xlabel('time after trigger (us)', fontsize=7); ax[2].set_ylabel('Hz', fontsize=7); ax[2].tick_params(labelsize=7)
    ax[2].set_title('PCA components of the binned transients\n(from cache/trefm.npz)', fontsize=9)
    ax[2].legend(fontsize=6.5)
    plt.tight_layout(); save(fig, 'source_trefm_curves.png')

    # ---------------------------------------------------------------- source: provenance instfreq.npy vs HDF5
    f5 = h5py.File(D + 'wrinkle705_00.h5', 'r')
    B0 = 'FF_Group/FF_Avg-SVD_000/Rebuilt_Data_000/Rebuilt_Data-Fast_Free_000/'
    B1 = 'FF_Group/FF_Avg-SVD_000/Rebuilt_Data_001/Rebuilt_Data-Fast_Free_000/'
    IF0 = f5[B0 + 'Inst_Freq']; IF1 = f5[B1 + 'Inst_Freq']; RAW = f5['FF_Group/FF_Avg']
    h5tfp = f5[B0 + 'tfp'][:] * 1e6; h5shift = f5[B0 + 'shift'][:]
    # pixel ordering: Position_Indices are (Y, X), row-major; FF shift map vs shift.npy confirms it
    ord_r = float(np.corrcoef(h5shift.ravel(), shift_raw.ravel())[0, 1])
    pr, pc = 50, 50; kk = pr * NX + pc
    rawd = RAW[kk].astype(np.float64); i0 = IF0[kk].astype(np.float64); i1 = IF1[kk].astype(np.float64)
    nf = np.asarray(m[pr, pc], dtype=np.float64)


    def prep(x):
        x = x.astype(np.float64); x = x - x[2000:3900].mean(); return x[3900:19900].reshape(160, 100).mean(1)


    rng = np.random.default_rng(0); ks = np.sort(rng.choice(NY * NX, 150, replace=False))
    H = np.array([prep(IF0[k]) for k in ks]); Nn = np.array([prep(m[k // NX, k % NX]) for k in ks])
    r_full = np.array([np.corrcoef(H[i], Nn[i])[0, 1] for i in range(len(ks))])
    Hr, Nr = H - H.mean(0), Nn - Nn.mean(0)
    r_res_same = np.array([np.corrcoef(Hr[i], Nr[i])[0, 1] for i in range(len(ks))])
    r_res_oth = np.array([np.corrcoef(Hr[i], Nr[(i + 37) % len(ks)])[0, 1] for i in range(len(ks))])
    dipH, dipN = H.min(1), Nn.min(1)
    r_dip = float(np.corrcoef(dipH, dipN)[0, 1])
    r_tfp = float(np.corrcoef(h5tfp.ravel(), tfp_raw.ravel())[0, 1])
    same01 = bool(np.array_equal(i0, i1))
    prov = dict(pixel_order_check_r_rowmajor=ord_r, n_pixels_sampled=len(ks), full_trace_r_median=float(np.median(r_full)),
                full_trace_r_p5_p95=[float(v) for v in np.percentile(r_full, [5, 95])],
                residual_r_same_pixel_median=float(np.median(r_res_same)), residual_r_other_pixel_median=float(np.median(r_res_oth)),
                dip_depth_r=r_dip, dip_ratio_npy_over_h5=float(np.median(dipN / dipH)), tfp_npy_vs_h5_r=r_tfp,
                tfp_npy_median_us=float(np.median(tfp_raw)), tfp_h5_median_us=float(np.median(h5tfp)),
                shift_npy_vs_h5_r=ord_r, edge_value_offset_Hz=float(nf[0] - i0[0]), inst_freq_000_equals_001=same01)
    json.dump(prov, open(os.path.join(OUT, 'results', 'source_trefm_provenance.json'), 'w'), indent=2)
    print(prov)

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    env_hi = ndimage.maximum_filter1d(rawd, 200); env_lo = ndimage.minimum_filter1d(rawd, 200)
    amp_ = 0.5 * (env_hi - env_lo)
    ax[0, 0].plot(tt[100:-100:20] / 1000, 1e3 * amp_[100:-100:20], color='k', lw=0.6)
    ax[0, 0].axvline(0, color='r', lw=0.8)
    ax[0, 0].set_ylabel('oscillation amplitude (mV, 20 us max-min / 2)', fontsize=7)
    ax[0, 0].set_title(f'HDF5 FF_Group/FF_Avg row {kk} = pixel ({pr},{pc}): raw averaged\ndeflection, oscillation envelope over 4 ms (red: trigger)', fontsize=9)
    ax[0, 0].set_xlabel('time after trigger (ms)', fontsize=7)
    s = slice(4000 - 200, 4000 + 400)
    ax[0, 1].plot(tt[s], rawd[s], lw=0.8, color='k')
    ax[0, 1].axvline(0, color='r', lw=0.8, label='trigger (attr trigger = 0.4 ms)')
    ax[0, 1].set_title('zoom: cantilever oscillation (drive 272.3 kHz)', fontsize=9)
    ax[0, 1].set_xlabel('time after trigger (us)', fontsize=7); ax[0, 1].legend(fontsize=7)
    w = slice(3500, 20000)
    ax[0, 2].plot(tt[w], i0[w] - i0[2000:3900].mean(), lw=0.4, color='#c0392b', alpha=0.8,
                  label='HDF5 .../Rebuilt_Data_000/.../Inst_Freq' + (' (= _001)' if same01 else ''))
    ax[0, 2].plot(tt[w], nf[w] - nf[2000:3900].mean(), lw=0.4, color='#2471a3', alpha=0.9, label='instfreq.npy[50, 50]')
    ax[0, 2].set_title('same pixel, baseline-subtracted, both in Hz', fontsize=9)
    ax[0, 2].set_xlabel('time after trigger (us)', fontsize=7); ax[0, 2].set_ylabel('Hz', fontsize=7)
    lg = ax[0, 2].legend(fontsize=7, loc='lower right')
    for l_ in lg.get_lines(): l_.set_linewidth(2)
    tb = tr['time_us'] + 5
    hp, np_ = prep(i0), prep(nf)
    ax[1, 0].plot(tb, hp / -hp.min(), color='#c0392b', label='HDF5 Inst_Freq')
    ax[1, 0].plot(tb, np_ / -np_.min(), color='#2471a3', label='instfreq.npy')
    ax[1, 0].set_title(f'same pixel, 10 us bins, each scaled to its dip depth\n(dip depth ratio npy/HDF5 = {np_.min() / hp.min():.2f})', fontsize=9)
    ax[1, 0].set_xlabel('time after trigger (us)', fontsize=7); ax[1, 0].set_ylabel('normalised', fontsize=7); ax[1, 0].legend(fontsize=7)
    ax[1, 1].scatter(dipH, dipN, s=8, color='k')
    ax[1, 1].set_xlabel('HDF5 Inst_Freq dip depth (Hz)', fontsize=7); ax[1, 1].set_ylabel('instfreq.npy dip depth (Hz)', fontsize=7)
    ax[1, 1].set_title(f'{len(ks)} random pixels: dip depth r = {r_dip:.3f}\n'
                       f'whole binned trace r = {np.median(r_full):.2f} (median), but after removing\n'
                       f'the mean transient: same pixel r = {np.median(r_res_same):.2f}, other pixel r = {np.median(r_res_oth):.2f}',
                       fontsize=8)
    ax[1, 2].scatter(h5tfp.ravel(), tfp_raw.ravel(), s=2, color='k', alpha=0.3)
    ax[1, 2].set_xlabel('HDF5 .../Fast_Free_000/tfp (us)', fontsize=7); ax[1, 2].set_ylabel('tfp.npy (us)', fontsize=7)
    ax[1, 2].set_title(f'all 8192 pixels: tFP maps disagree, r = {r_tfp:.3f}\n'
                       f'(medians {np.median(h5tfp):.0f} vs {np.median(tfp_raw):.0f} us); shift maps agree, r = {ord_r:.3f}', fontsize=8)
    for a_ in ax.ravel(): a_.tick_params(labelsize=7)
    fig.suptitle('Provenance: instfreq.npy is NOT the HDF5 Inst_Freq. Pixel order checked: HDF5 rows are row-major (y slow), '
                 f'its shift map matches shift.npy at r = {ord_r:.3f}', fontsize=10)
    plt.tight_layout(); save(fig, 'source_trefm_provenance.png')
    f5.close()
z = np.load(os.path.join(PRED, 'afm_registered_channels.npz'))
tr = np.load(os.path.join(OUT, 'cache', 'trefm.npz'))
lt = pd.read_csv(os.path.join(PRED, 'trpl_lifetimes.csv'))
cols = {'A': '#c0392b', 'B': '#e67e22', 'C': '#d4ac0d', 'D': '#2471a3', 'E': '#17a589', 'F': '#7d3c98'}

# ======================================================================= model figures
# ---------------------------------------------------------------- schematic
fig, ax = plt.subplots(figsize=(15, 6.3)); ax.set_xlim(0, 15); ax.set_ylim(0.75, 6.3); ax.axis('off')


def box(x, y, w, h, txt, fc, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec='k', lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs)


def arr(x0, y0, x1, y1, txt=''):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', lw=1.1))
    if txt: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, txt, ha='center', fontsize=7)


C_IN, C_M, C_F, C_E = '#dbe9f6', '#fde2c8', '#e3f1dc', '#eeeeee'
box(0.1, 4.5, 2.6, 1.5, 'AFM inputs (64x128, 156 nm px)\ntopo.npy (line-flattened)\n-> topo, |grad| (Gauss 2 px),\n-LoG (sigma 3 px)\neach z-scored', C_IN)
box(0.1, 2.5, 2.6, 1.6, 'other channels (ablations only)\ntFP, shift, tr-EFM PC2, t_recover\n(instfreq.npy, 10 us bins)\nSKPM potential, phase, amplitude\n(KPFM registered: NCC 0.979)', C_E)
box(3.3, 4.2, 3.0, 2.0, 'pixel-wise MLP ensemble\n3 -> 8 -> 8 -> 1, GELU\n(1x1 grouped convs)\n8 members (CV) / 16 (final),\nPoisson-bootstrap weights\nAdamW lr 3e-3, wd 1e-2,\n300 steps, cosine schedule', C_M)
box(6.9, 4.5, 2.4, 1.5, 'high-res PL map f(X)\n64x128 on AFM grid\n(ensemble mean + std)', C_F)
box(9.9, 4.3, 2.6, 1.9, 'forward operator A\n(668 x 8192, sparse)\nGaussian PSF sigma = %.2f um\n(+ 0.5 um pixel box)\nsampled at registered\nraw PL pixel centres' % SIG, C_M)
box(13.0, 4.5, 1.9, 1.5, 'predicted\nPL pixels\nA f(X)', C_F)
arr(2.7, 5.25, 3.3, 5.25); arr(6.3, 5.25, 6.9, 5.25); arr(9.3, 5.25, 9.9, 5.25); arr(12.5, 5.25, 13.0, 5.25)
arr(2.7, 3.3, 3.3, 4.4)
ax.text(2.75, 3.45, 'all-channel variants', fontsize=7, ha='left', va='top')
box(9.9, 1.4, 2.6, 2.3, 'PL registration\nraw 90x90 -> organiser frame\n(flip, rotate 95 deg) -> similarity\ntheta = %+.2f deg, %.3f um/px,\nx0 = %.2f, y0 = %.2f um, PSF sigma\nfit: R2(PL ~ blur(topo) + plane)\n= %.2f, Nelder-Mead' % (REG[0], REG[1], REG[2], REG[3], REGd['R2_topography_plus_plane']), C_IN)
box(13.0, 1.9, 1.9, 1.7, 'measured PL\nPL_brightness_\nraw.txt\n(668 px > 0.6 um\ninside AFM field)', C_IN)
arr(11.2, 3.7, 11.2, 4.3)
ax.text(11.3, 3.95, 'defines A', fontsize=7)
arr(13.95, 3.6, 13.95, 4.5)
ax.text(13.95, 4.05, '  loss ||A f(X) - PL||^2\n  on training pixels', fontsize=7, va='center')
box(3.3, 0.9, 6.0, 2.3, 'evaluation: 5-fold spatial CV\n20 um field cut into 5 stripes of 4 um along x\n'
    'test = PL pixels centred in the stripe\ntrain = PL pixels > 1.5 um from the stripe (~2.5 PSF sigma)\n'
    'scores at PL resolution on held-out pixels (pooled n = 668):\nR2, RMSE, R2_c (stripe means removed)\n'
    'baselines (a)-(d), ridge, all-channel MLP / 3x3 CNN', '#f7f2d0')
ax.set_title('Pipeline: models are trained THROUGH the PSF forward model; there is no sub-diffraction ground truth', fontsize=10)
save(fig, 'model_schematic.png')

# ---------------------------------------------------------------- registered channels (was fig1)
FN = [str(s) for s in z['names']]
PL_on = np.load(os.path.join(PRED, 'PL_registered_on_AFM_grid.npy'))
chan = {'topo': z['raw_topo'], 'tfp': ndimage.median_filter(z['raw_tfp'], 3), 'shift': z['raw_shift'],
        'skpm_potential': z['raw_potential'], 'phase': z['raw_phase'], 'amplitude': z['raw_amplitude']}
ts = ndimage.gaussian_filter(z['raw_topo'], 2); gy, gx = np.gradient(ts, PX)
chan['topo_grad'] = np.hypot(gx, gy); chan['topo_lap'] = -ndimage.gaussian_laplace(z['raw_topo'], 3)
chan['trEFM_pc2'] = tr['pc2']; chan['trEFM_trecover'] = ndimage.median_filter(tr['t_recover'], 3)
fig, ax = plt.subplots(4, 3, figsize=(16, 11.5))
for a_, n in zip(ax.ravel(), FN):
    show(a_, chan[n], NICE[n], 'afmhot' if 'topo' in n else 'viridis')
show(ax.ravel()[10], PL_on, 'measured PL resampled to AFM grid (counts, still diffraction-limited)', 'inferno')
a_ = ax.ravel()[11]
a_.imshow(zscore(z['raw_topo']), origin='lower', cmap='gray', extent=EXT)
cs = a_.contour(np.linspace(0, 20, NX), np.linspace(0, 10, NY), ndimage.gaussian_filter(PL_on, 1), 6, cmap='autumn', linewidths=1)
a_.set_title('registration check: PL contours (orange, 6 levels) on topography (grey)', fontsize=9); a_.tick_params(labelsize=7)
for a_ in ax[-1]: a_.set_xlabel('x (um)', fontsize=7)
fig.suptitle('All channels on the tr-EFM grid (20 x 10 um) after registration; the 10 model inputs plus registered PL', fontsize=10)
plt.tight_layout(); save(fig, 'model_registered_channels.png')

# ---------------------------------------------------------------- prediction maps (was fig2) + line profile
EX = {}                                           # extra numbers quoted in REPORT.md -> figures/model_extra_numbers.json
hr_mean = np.load(os.path.join(PRED, 'PL_pred_highres_mean.npy')).astype(float)
hr_std = np.load(os.path.join(PRED, 'PL_pred_highres_std.npy')).astype(float)
hr_ridge = np.load(os.path.join(PRED, 'PL_pred_highres_ridge.npy')).astype(float)
bl = blur(hr_mean, SIG)
EX['std_highres_pred_over_std_measured_PL_on_grid'] = float(hr_mean.std() / PL_on.std())
EX['std_blurred_pred_over_std_measured_PL_on_grid'] = float(bl.std() / PL_on.std())
fig = plt.figure(figsize=(17, 10.5))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05])
axs = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
ROW = 32
VR = tuple(np.nanpercentile(np.r_[PL_on.ravel(), hr_mean.ravel()], [1, 99]))   # shared colour range
def showv(a_, im_, t):
    h_ = a_.imshow(im_, origin='lower', cmap='inferno', vmin=VR[0], vmax=VR[1], extent=EXT); a_.set_title(t, fontsize=9)
    cb_ = plt.colorbar(h_, ax=a_, fraction=0.025, pad=0.02); cb_.ax.tick_params(labelsize=7); a_.tick_params(labelsize=7)
showv(axs[0], PL_on, 'measured PL (diffraction-limited, registered), counts')
showv(axs[1], hr_mean, 'predicted sub-diffraction PL, MLP ensemble on topography')
show(axs[2], hr_std, 'ensemble std (epistemic, counts)', 'magma')
showv(axs[3], bl, 'forward model: PSF-blurred prediction')
show(axs[4], hr_ridge, 'ridge on all 10 channels, high-res (alternative; own colour range)', 'inferno')
show(axs[5], PL_on - bl, 'residual: measured - blurred prediction (IN-SAMPLE, final fit)', 'RdBu_r', sym=True)
for a_ in axs:
    a_.axhline((ROW + 0.5) * PX, color='cyan', lw=0.6, ls=':'); a_.set_xlabel('x (um)', fontsize=7)
fig.text(0.01, 0.995, f'Measured, predicted and blurred maps share one colour range. Std of the high-res prediction is '
         f'{EX["std_highres_pred_over_std_measured_PL_on_grid"]:.1f}x that of the measured PL; the extra sub-PSF amplitude is set by the assumed topography shape and is not validated.',
         fontsize=9, va='top')
ap = fig.add_subplot(gs[2, :])
xx_ = (np.arange(NX) + 0.5) * PX
ap.plot(xx_, hr_mean[ROW], color='#c0392b', lw=1.5, label='predicted high-res PL (not validated below the PSF)')
ap.fill_between(xx_, hr_mean[ROW] - hr_std[ROW], hr_mean[ROW] + hr_std[ROW], color='#c0392b', alpha=0.2, label='+/- ensemble std')
ap.plot(xx_, bl[ROW], color='k', lw=1.5, label='blurred prediction (what the CV scores)')
ap.plot(xx_, PL_on[ROW], color='#2471a3', lw=1.5, label='measured PL (registered)')
ap.set_ylabel('PL (counts)', fontsize=8); ap.set_xlabel('x (um)', fontsize=8)
ap2 = ap.twinx(); ap2.plot(xx_, z['raw_topo'][ROW], color='gray', lw=0.8, ls='--', label='topography (right axis)')
ap2.set_ylabel('topography (nm)', fontsize=8, color='gray')
h1, l1 = ap.get_legend_handles_labels(); h2, l2 = ap2.get_legend_handles_labels()
ap.legend(h1 + h2, l1 + l2, fontsize=7, ncol=3, loc='upper left')
ap.set_title(f'line profile at y = {(ROW + 0.5) * PX:.2f} um (dotted line above): the sub-PSF structure of the prediction is the topography shape', fontsize=9)
ap.set_xlim(0, 20)
plt.tight_layout(rect=(0, 0, 1, 0.98)); save(fig, 'model_prediction_maps.png')

# ---------------------------------------------------------------- CV comparison (was fig3)
res = R['results']; meths = list(res)
fig = plt.figure(figsize=(18, 8.5))
gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
a0 = fig.add_subplot(gs[:, 0]); a1 = fig.add_subplot(gs[0, 1]); a3 = fig.add_subplot(gs[1, 1])
a2t = fig.add_subplot(gs[0, 2]); a2b = fig.add_subplot(gs[1, 2])
yy = np.arange(len(meths))[::-1]
c_ = ['#c0392b' if mm == PRIMARY else '#7f8c8d' if mm[0] in 'abcd' else '#e67e22' for mm in meths]
a0.barh(yy + 0.2, [res[mm]['R2'] for mm in meths], 0.38, color=c_)
a0.barh(yy - 0.2, [res[mm]['R2_centred_per_stripe'] for mm in meths], 0.38, color=c_, alpha=0.45, hatch='//')
for y_, mm in zip(yy, meths):
    pf = np.array(res[mm]['R2_per_fold']); inr = pf >= -1.6
    a0.scatter(pf[inr], [y_ + 0.2] * inr.sum(), s=12, color='k', zorder=3, marker='|')
    for v_ in pf[~inr]:
        a0.annotate(f'{v_:.1f}', (-1.6, y_ + 0.2), xytext=(-1.38, y_ + 0.2), fontsize=6.5, va='center',
                    arrowprops=dict(arrowstyle='->', lw=0.7))
a0.set_yticks(yy, [MNAME[mm] for mm in meths], fontsize=8)
a0.axvline(0, color='k', lw=0.6); a0.set_xlim(-1.6, 0.8)
a0.set_xlabel('held-out R2 at PL resolution (5-fold spatial CV, n = 668)', fontsize=8)
a0.legend(handles=[Patch(fc='white', ec='k', label='R2 (pooled)'), Patch(fc='white', ec='k', hatch='//', label='R2_c (pattern only)'),
                   Line2D([], [], color='k', marker='|', ls='', label='R2 per fold (5 stripes)'),
                   Patch(fc='#7f8c8d', label='required baselines'), Patch(fc='#c0392b', label='primary'),
                   Patch(fc='#e67e22', label='other models')], fontsize=7, loc='upper center', bbox_to_anchor=(0.45, -0.07), ncol=3)
a0.set_title('model vs baselines (bars: pooled; ticks: per fold)', fontsize=9)
d = pd.read_csv(os.path.join(PRED, 'pl_pixels_oof_predictions.csv'))
Y = d.PL_measured.values; P = d['oof_' + PRIMARY].values
fcol = plt.cm.viridis(np.linspace(0, 0.9, 5))
for k in range(5):
    s_ = d.fold == k
    a1.scatter(Y[s_], P[s_], s=7, color=fcol[k], label=f'stripe {k + 1}: x {4 * k}-{4 * k + 4} um, R2 = {res[PRIMARY]["R2_per_fold"][k]:.2f}')
lo_, hi_ = Y.min(), Y.max(); a1.plot([lo_, hi_], [lo_, hi_], 'k--', lw=0.8)
a1.set_xlabel('measured PL (counts)', fontsize=8); a1.set_ylabel('held-out prediction (counts)', fontsize=8)
a1.set_title(f'primary model, all 668 held-out PL pixels (R2 = {res[PRIMARY]["R2"]:.3f})', fontsize=9)
a1.legend(fontsize=6.5, loc='upper left')
# per-fold paired differences
pr_ = np.array(res[PRIMARY]['R2_per_fold'])
for j, (mm, cc, lab) in enumerate([('ridge_topography_group', '#e67e22', 'primary - ridge (3 topo features)'),
                                   ('b_linear_topography', '#7f8c8d', 'primary - (b) linear topography')]):
    dd = pr_ - np.array(res[mm]['R2_per_fold'])
    a3.bar(np.arange(5) + (j - 0.5) * 0.38, dd, 0.38, color=cc, label=f'{lab}: wins {int((dd > 0).sum())}/5 folds')
    EX['perfold_diff_' + mm] = [float(v) for v in dd]
a3.axhline(0, color='k', lw=0.6); a3.set_xticks(range(5), [f'stripe {k + 1}' for k in range(5)], fontsize=7)
a3.set_ylabel('delta R2 (per fold)', fontsize=8); a3.legend(fontsize=6.5)
a3.set_title(f'paired per-fold differences; on R2_c ridge-topo {res["ridge_topography_group"]["R2_centred_per_stripe"]:.3f} '
             f'> primary {res[PRIMARY]["R2_centred_per_stripe"]:.3f}', fontsize=9)
imp = R['feature_importance_groups']; gk = list(imp); xg_ = np.arange(len(gk)); wd = 0.38
a2t.bar(xg_ - wd / 2, [imp[g]['mlp_R2_only_group'] for g in gk], wd, color='#2471a3', label='MLP ensemble (4 members)')
a2t.bar(xg_ + wd / 2, [imp[g]['ridge_R2_only_group'] for g in gk], wd, color='#2471a3', alpha=0.45, label='ridge')
a2t.set_title('CV R2 using ONLY this channel group', fontsize=9)
a2b.bar(xg_ - wd / 2, [imp[g]['mlp_deltaR2_when_dropped'] for g in gk], wd, color='#e67e22',
        label=f'MLP: reference all-channel R2 = {res["mlp_ensemble_all_channels"]["R2"]:.3f}')
a2b.bar(xg_ + wd / 2, [imp[g]['ridge_deltaR2_when_dropped'] for g in gk], wd, color='#e67e22', alpha=0.45,
        label=f'ridge: reference all-channel R2 = {res["c2_ridge_all_channels"]["R2"]:.3f}')
a2b.set_title('R2 loss when the group is DROPPED from all channels\n(negative = dropping it helps)', fontsize=9)
for a_ in (a2t, a2b):
    a_.set_xticks(xg_, [GNAME[g] for g in gk], fontsize=8); a_.axhline(0, color='k', lw=0.6); a_.legend(fontsize=6.5)
for a_ in (a0, a1, a3, a2t, a2b): a_.tick_params(labelsize=7)
plt.tight_layout(); save(fig, 'model_cv_comparison.png')

# ---------------------------------------------------------------- held-out signed errors
fig, ax = plt.subplots(2, 3, figsize=(17, 7.5), gridspec_kw=dict(height_ratios=[1, 1]))
ax = ax.ravel()
v0, v1 = np.percentile(Y, [1, 99])
def pts(a_, val, title, cmap, vmin, vmax, cbl):
    h_ = a_.scatter(d.x_um, d.y_um, c=val, s=34, marker='s', cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0)
    for e in range(1, 5): a_.axvline(4 * e, color='k', lw=0.6, ls=':')
    a_.set_xlim(0, 20); a_.set_ylim(0, 10); a_.set_aspect('equal'); a_.set_title(title, fontsize=9)
    cb_ = plt.colorbar(h_, ax=a_, fraction=0.025, pad=0.02); cb_.set_label(cbl, fontsize=7); cb_.ax.tick_params(labelsize=7)
    a_.tick_params(labelsize=7); a_.set_xlabel('x (um)', fontsize=7)
pts(ax[0], Y, 'measured PL at the 668 evaluated raw PL pixels', 'inferno', v0, v1, 'counts')
pts(ax[1], P, 'held-out prediction, primary (each stripe predicted by a model not trained on it)', 'inferno', v0, v1, 'counts')
E = P - Y; em = np.percentile(np.abs(E), 98)
pts(ax[2], E, 'signed error: prediction - measured (primary)', 'RdBu_r', -em, em, 'counts')
Eb = d.oof_b_linear_topography.values - Y; Ec = d.oof_mlp_ensemble_all_channels.values - Y
pts(ax[3], Ec - E, 'all-channel MLP error minus primary error\n(red: tr-EFM/SKPM/phase push predictions up)', 'RdBu_r', -em, em, 'counts')
xb = np.linspace(0, 20, 21); xc_ = 0.5 * (xb[1:] + xb[:-1])
for nm, e_, cc in [('primary (MLP, topo)', E, '#c0392b'), ('(b) linear topo', Eb, '#7f8c8d'), ('MLP all channels', Ec, '#e67e22'),
                   ('(d) interpolated PL', d.oof_d_interpolated_measured_PL.values - Y, '#2471a3')]:
    mb = stats.binned_statistic(d.x_um, e_, 'mean', xb)[0]
    ax[4].plot(xc_, mb, '-o', ms=3, color=cc, label=nm)
ax[4].axhline(0, color='k', lw=0.6)
for e in range(1, 5): ax[4].axvline(4 * e, color='k', lw=0.6, ls=':')
ax[4].set_xlabel('x (um), 1 um bins', fontsize=7); ax[4].set_ylabel('mean signed error (counts)', fontsize=7)
ax[4].set_title('bias along x (prediction - measured)', fontsize=9)
ax[4].legend(fontsize=7); ax[4].tick_params(labelsize=7)
SH = {'b_linear_topography': '(b) linear, topo', 'ridge_topography_group': 'ridge, 3 topo',
      PRIMARY: 'primary MLP, topo', 'c_linear_all_channels': '(c) OLS, all ch.', 'c2_ridge_all_channels': "(c') ridge, all ch.",
      'mlp_ensemble_all_channels': 'MLP, all ch.', 'cnn3x3_ensemble_all_channels': '3x3 CNN, all ch.'}
stripe_bias = {SH[mm]: [float(np.mean(d['oof_' + mm].values[d.fold == k] - Y[d.fold == k])) for k in range(5)] for mm in SH}
EX['stripe_bias'] = stripe_bias
ax[5].axis('off')
txt = 'mean signed error per stripe (counts)\n' + ' ' * 19 + ''.join(f'{"S" + str(k + 1):>6s}' for k in range(5)) + '\n'
for j, (nm, v) in enumerate(stripe_bias.items()):
    if j == 3: txt += '-' * 49 + '\n'
    txt += f'{nm:19s}' + ''.join(f'{x_:+6.0f}' for x_ in v) + '\n'
txt += (f'\nresidual (measured - primary held-out) vs x: r = {np.corrcoef(Y - P, d.x_um)[0, 1]:.2f}\n'
        '(attributed to illumination; not modelled)')
ax[5].text(0, 0.95, txt, family='monospace', fontsize=8, va='top', transform=ax[5].transAxes)
plt.tight_layout(); save(fig, 'model_heldout_errors.png')

# ---------------------------------------------------------------- limitations: uncertainty + tr-EFM edge excursion
cal = R['uncertainty_calibration_heldout']
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
nom = [50, 68, 90, 95]; emp = [cal[f'coverage_{q}'] * 100 for q in nom]
sd_ = d.oof_primary_ens_std.values
_exact = 'oof_primary_noise_term' in d
tot_ap = np.sqrt(sd_ ** 2 + (d.oof_primary_noise_term.values if _exact else cal['mean_noise_counts']) ** 2)
EX['coverage_per_stripe_uses_fold_noise_term'] = bool(_exact)
ax[0].plot([40, 100], [40, 100], 'k--', lw=0.8, label='ideal')
ax[0].plot(nom, emp, 'o-', color='k', lw=2, label='pooled, exact (results.json)')
EX['coverage_per_stripe_approx'] = {}
for k in range(5):
    s_ = (d.fold == k).values
    cv_ = [100 * np.mean(np.abs(E[s_]) / tot_ap[s_] < stats.norm.ppf(0.5 + q / 200)) for q in nom]
    EX['coverage_per_stripe_approx'][f'stripe{k + 1}'] = [float(c) for c in cv_]
    ax[0].plot(nom, cv_, 'o-', ms=3, lw=1, color=fcol[k], label=f'stripe {k + 1}' + ('' if _exact else ' (approx.)'))
EX['coverage_pooled_approx'] = [float(100 * np.mean(np.abs(E) / tot_ap < stats.norm.ppf(0.5 + q / 200))) for q in nom]
ax[0].set_xlabel('nominal Gaussian interval (%)', fontsize=8); ax[0].set_ylabel('held-out coverage (%)', fontsize=8)
ax[0].set_title('interval calibration: pooled slightly over-confident,\nmiscalibration concentrated in stripe 1', fontsize=9)
ax[0].legend(fontsize=6.5)
ax[1].scatter(sd_, np.abs(E), s=6, color='k', alpha=0.5)
ax[1].set_xlabel('ensemble std at the PL pixel (counts)', fontsize=8); ax[1].set_ylabel('|held-out error| (counts)', fontsize=8)
ax[1].set_title(f'ensemble std does not rank errors (Spearman {stats.spearmanr(sd_, np.abs(E))[0]:.2f});\n'
                f'mean std {cal["mean_ens_std_counts"]:.0f} vs residual-noise term {cal["mean_noise_counts"]:.0f} counts', fontsize=9)
xs = (np.arange(NX) + 0.5) * PX; XG = np.tile(xs, (NY, 1)); cut = XG < 17.5
EX['r_with_x'] = {}
for n, cc in [('shift', '#2471a3'), ('trEFM_pc2', '#17a589'), ('tfp', '#7d3c98'), ('topo', '#999999')]:
    im_ = z['stack'][FN.index(n)]
    ra, rc = np.corrcoef(im_.ravel(), XG.ravel())[0, 1], np.corrcoef(im_[cut], XG[cut])[0, 1]
    EX['r_with_x'][n] = [float(ra), float(rc)]
    lab = (f'{NICE[n].split(" (")[0]}: r with x {ra:+.2f} (all) / {rc:+.2f} (x<17.5)' if n != 'topo'
           else 'topography (r with x = 0 by line flattening)')
    ax[2].plot(xs, im_.mean(0), color=cc, lw=1.2, label=lab)
ax[2].axvspan(17.5, 20, color='#f5b7b1', alpha=0.35, zorder=0)
for e in range(1, 5): ax[2].axvline(4 * e, color='k', lw=0.6, ls=':')
ax[2].set_xlabel('x (um)', fontsize=8); ax[2].set_ylabel('column mean of z-scored map', fontsize=8)
ax2r = ax[2].twinx()
rb = stats.binned_statistic(d.x_um, Y - P, 'mean', xb)[0]
r_res = float(np.corrcoef(Y - P, d.x_um)[0, 1]); EX['r_residual_vs_x'] = r_res
EX['r_PL_vs_x_heldout'] = [float(np.corrcoef(Y, d.x_um)[0, 1]), float(np.corrcoef(Y[d.fold > 0], d.x_um[d.fold > 0])[0, 1])]
ax2r.plot(xc_, rb, 'o-', color='#c0392b', lw=2, ms=3, label=f'held-out residual, measured - primary (right axis; r with x = {r_res:.2f})')
ax2r.set_ylabel('mean residual (counts, 1 um bins)', fontsize=8, color='#c0392b'); ax2r.tick_params(labelsize=7)
h1, l1 = ax[2].get_legend_handles_labels(); h2, l2 = ax2r.get_legend_handles_labels()
ax[2].legend(h1 + h2, l1 + l2, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=1)
ax[2].set_title('tr-EFM features: right-edge excursion at x > 17.5 um (shaded);\nresidual gradient along x', fontsize=9)
for a_ in ax: a_.tick_params(labelsize=7)
plt.tight_layout(); save(fig, 'model_limitations.png')

# ---------------------------------------------------------------- lifetime (was fig4)
desc = [('A', 11, 12), ('B', 11, 24), ('C', 14, 32), ('D', 14, 14), ('E', 4, 17), ('F', 8, 31)]   # description.txt (row, col)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
show(ax[0], PL_on, 'registered measured PL (counts) with TRPL spots', 'inferno')
for _, r in lt.iterrows():
    ax[0].plot(r.x_um, r.y_um, '^' if r.type == 'peak' else 'v', color=cols[r.label], mec='w', ms=10)
    ax[0].text(r.x_um + .3, r.y_um + .3, r.label, color='w', fontsize=9, weight='bold')
for lab, rr_, cc_ in desc:
    xd, yd = rotframe_to_afm(np.array([25.0 + cc_]), np.array([30.0 + rr_]), REG)
    ax[0].plot(xd, yd, 'o', mfc='none', mec='w', mew=3, ms=9); ax[0].plot(xd, yd, 'o', mfc='none', mec=cols[lab], mew=1.5, ms=9)
    ax[0].text(xd[0] + .3, yd[0] - .6, lab, color='cyan', fontsize=8)
    ax[0].plot([xd[0], lt.set_index('label').x_um[lab]], [yd[0], lt.set_index('label').y_um[lab]], color='w', lw=0.6, ls=':')
ax[0].legend(handles=[Line2D([], [], marker='^', ls='', color='k', label='spot, support-repo CSV (used)'),
                      Line2D([], [], marker='o', ls='', mfc='none', mec='k', label='spot, description.txt')], fontsize=6.5, loc='lower left')
ax[0].set_xlabel('x (um)', fontsize=7)
lc = R['lifetime_correlations']
noE = lt[lt.label != 'E']
EX['tfp_pearson_without_E'] = float(np.corrcoef(noE.tfp_psfavg, noE.tau_avg_ns)[0, 1])
EX['shift_pearson_without_E'] = float(np.corrcoef(noE.shift_psfavg, noE.tau_avg_ns)[0, 1])
EX['PL_pearson_without_E'] = float(np.corrcoef(noE.PL_measured_interp, noE.tau_avg_ns)[0, 1])
EX['tfp_span_us'] = [float(lt.tfp_psfavg.min()), float(lt.tfp_psfavg.max())]
for a_, (col, xl) in zip(ax[1:], [('tfp_psfavg', 'PSF-averaged tFP (us)'), ('PL_measured_interp', 'measured PL at the spot (counts)')]):
    for _, r in lt.iterrows():
        a_.plot(r[col], r.tau_avg_ns, '^' if r.type == 'peak' else 'v', color=cols[r.label], ms=9)
        a_.annotate(r.label, (r[col], r.tau_avg_ns), textcoords='offset points', xytext=(5, 3), fontsize=8)
    a_.set_xlabel(xl, fontsize=8); a_.set_ylabel('<tau> stretched exp. (ns)', fontsize=8); a_.tick_params(labelsize=7)
ax[1].set_title(f'n = 6: Pearson {lc["tfp_psfavg"]["pearson"]:.2f}, {EX["tfp_pearson_without_E"]:.2f} without E;\n'
                f'Spearman {lc["tfp_psfavg"]["spearman"]:.2f}. Spots span only {np.ptp(lt.tfp_psfavg):.1f} us in tFP', fontsize=9)
ax[2].set_title(f'n = 6: Spearman {lc["PL_measured_interp"]["spearman"]:.2f} (p = {lc["PL_measured_interp"]["spearman_p"]:.2f});\n'
                '"valley" E is the brightest spot', fontsize=9)
ax[1].legend(handles=[Line2D([], [], marker='^', ls='', color='k', label='"peak" spots'),
                      Line2D([], [], marker='v', ls='', color='k', label='"valley" spots')], fontsize=7)
plt.tight_layout(); save(fig, 'model_lifetime.png')
json.dump(EX, open(os.path.join(OUT, 'results', 'model_extra_numbers.json'), 'w'), indent=1)
print(json.dumps(EX, indent=1))
print('done')
