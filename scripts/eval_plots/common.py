"""Shared helpers for eval plots reading from eval_cut.h5."""
from pathlib import Path
import h5py, numpy as np

EVAL = Path("/pscratch/sd/b/binus/Playground/AI_nu2flow/nu2flows/nuflows/fig4a_v2_fp32_cuts/outputs/eval_cut.h5")
OUT  = EVAL.parent.parent / "plots"


def load():
    with h5py.File(EVAL, "r") as f:
        lep  = f["delphes/leptons"][:]
        nu   = f["delphes/neutrinos"][:]
        met  = f["delphes/MET"][:]
        jets = f["delphes/jets"][:]
        ji   = f["delphes/jets_indices"][:]
        nu_s  = f["predictions/neutrino"][:, 0, :]       # idx 0 sample
        anu_s = f["predictions/antineutrino"][:, 0, :]
    return lep, nu, met, jets, ji, nu_s, anu_s


def order_lep(lep):
    """Return lep arrays ordered by charge: idx 0 = ℓ-, idx 1 = ℓ+."""
    o = np.argsort(np.stack([lep["charge"][:,0], lep["charge"][:,1]], -1), -1)
    return (np.take_along_axis(lep["pt"], o, -1),
            np.take_along_axis(lep["eta"], o, -1),
            np.take_along_axis(lep["phi"], o, -1),
            np.take_along_axis(lep["energy"], o, -1))


def order_nu(nu):
    """Return nu arrays ordered by PDGID desc: idx 0 = ν, idx 1 = ν̄."""
    o = np.argsort(-nu["PDGID"], -1)
    return (np.take_along_axis(nu["pt"], o, -1),
            np.take_along_axis(nu["eta"], o, -1),
            np.take_along_axis(nu["phi"], o, -1))


def truth_nu_cartesian(nu):
    pt, et, ph = order_nu(nu)
    px = pt*np.cos(ph); py = pt*np.sin(ph); pz = pt*np.sinh(et)
    E  = np.sqrt(px**2 + py**2 + pz**2)
    return pt, et, ph, px, py, pz, E


def p_to_kine(p3):
    """Predicted (N,3) px,py,pz → (pt, eta, phi, E)."""
    px, py, pz = p3[..., 0], p3[..., 1], p3[..., 2]
    pt = np.sqrt(px**2 + py**2)
    eta = np.arcsinh(pz / np.maximum(pt, 1e-8))
    phi = np.arctan2(py, px)
    E = np.sqrt(px**2 + py**2 + pz**2)
    return pt, eta, phi, E


def bjet_4vec(jets, ji):
    """Return (b_top_4vec, b_anti_4vec) where side: jets_indices==0 = top, ==1 = anti.
    4-vec = (px, py, pz, E), shape (N, 4)."""
    N = ji.shape[0]
    b_top = np.zeros((N, 4))
    b_ant = np.zeros((N, 4))
    for side, out in [(0, b_top), (1, b_ant)]:
        mask = (ji == side)
        # find first jet per event with this idx (should be exactly one)
        # Use argmax (first True). For rows with no match, mask.any(1) = False.
        has = mask.any(axis=1)
        first = np.argmax(mask, axis=1)
        pt  = jets["pt"][np.arange(N), first]
        eta = jets["eta"][np.arange(N), first]
        phi = jets["phi"][np.arange(N), first]
        E   = jets["energy"][np.arange(N), first]
        px = pt*np.cos(phi); py = pt*np.sin(phi); pz = pt*np.sinh(eta)
        out[has, 0] = px[has]; out[has, 1] = py[has]; out[has, 2] = pz[has]; out[has, 3] = E[has]
    return b_top, b_ant


def mass4(E, px, py, pz):
    return np.sqrt(np.maximum(E**2 - (px**2 + py**2 + pz**2), 0.0))


def panel_hist(axes, title, tval, pval, bins, xlabel, ylog=True):
    """axes: 2-row tuple (top, ratio). Draw truth fill + pred step + ratio."""
    ax, axr = axes
    h_t, _ = np.histogram(tval, bins=bins)
    h_p, _ = np.histogram(pval, bins=bins)
    ctr = 0.5*(bins[:-1] + bins[1:])
    ax.stairs(h_t, bins, color="0.5", fill=True, alpha=0.45, label=r"$\nu$-Truth")
    ax.stairs(h_p, bins, color="C0", linewidth=1.6, label=r"$\nu^2$-Flows")
    if ylog:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(h_t > 0, h_p / h_t, np.nan)
        e = np.where(h_t > 0, np.sqrt(h_p) / h_t, np.nan)
    axr.axhline(1.0, color="0.5")
    axr.errorbar(ctr, r, yerr=e, fmt="o", color="C0", markersize=3)
    axr.set_ylim(0, 2)
    axr.set_xlabel(xlabel)
    axr.set_ylabel("Ratio")
    return h_t, h_p
