"""Fig 4: (a) mW, (b) mt, (c) pT(top), (d) mtt — truth vs ν²-Flows idx 0.
Crossed pairing: W+ = ℓ+ + ν, W- = ℓ- + ν̄. Top side: b(jets_indices==0) + W+.
Antitop side: b(jets_indices==1) + W-.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from common import load, order_lep, order_nu, p_to_kine, bjet_4vec, mass4, OUT


def make_4vec(pt, eta, phi, E=None):
    px = pt*np.cos(phi); py = pt*np.sin(phi); pz = pt*np.sinh(eta)
    if E is None:
        E = np.sqrt(px**2 + py**2 + pz**2)
    return np.stack([px, py, pz, E], -1)


def main():
    lep, nu, met, jets, ji, nu_s, anu_s = load()
    b_top, b_ant = bjet_4vec(jets, ji)          # (N, 4) each

    lpt, let, lph, lE = order_lep(lep)
    lep_p = make_4vec(lpt, let, lph, lE)        # (N, 2, 4) via broadcast below
    lp4 = np.stack([
        lpt*np.cos(lph), lpt*np.sin(lph), lpt*np.sinh(let), lE
    ], -1)                                       # (N, 2, 4)
    # lp4[:,0] = ℓ-, lp4[:,1] = ℓ+

    # Truth neutrinos
    npt, net, nph = order_nu(nu)
    t_npx = npt*np.cos(nph); t_npy = npt*np.sin(nph); t_npz = npt*np.sinh(net)
    t_nE  = np.sqrt(t_npx**2 + t_npy**2 + t_npz**2)
    t_n4  = np.stack([t_npx, t_npy, t_npz, t_nE], -1)     # (N, 2, 4); [:,0]=ν  [:,1]=ν̄

    # Pred neutrinos (idx 0)
    p_nu_pt, p_nu_eta, p_nu_phi, p_nu_E = p_to_kine(nu_s)
    p_nb_pt, p_nb_eta, p_nb_phi, p_nb_E = p_to_kine(anu_s)
    p_n4  = np.stack([nu_s[:,0], nu_s[:,1], nu_s[:,2], p_nu_E], -1)   # ν
    p_nb4 = np.stack([anu_s[:,0], anu_s[:,1], anu_s[:,2], p_nb_E], -1) # ν̄

    # W+  = ℓ+ (lp4[:,1]) + ν (n4[:,0] for truth, p_n4 for pred)
    # W-  = ℓ- (lp4[:,0]) + ν̄ (n4[:,1] / p_nb4)
    def sum4(a, b):
        return a + b

    Wp_t = sum4(lp4[:,1], t_n4[:,0])
    Wm_t = sum4(lp4[:,0], t_n4[:,1])
    Wp_p = sum4(lp4[:,1], p_n4)
    Wm_p = sum4(lp4[:,0], p_nb4)

    # Top (t+): b_top + W+  ; antitop (t-): b_ant + W-
    t_t = b_top + Wp_t
    tbar_t = b_ant + Wm_t
    t_p  = b_top + Wp_p
    tbar_p = b_ant + Wm_p

    # mass(4vec)
    def m(v):
        return mass4(v[...,3], v[...,0], v[...,1], v[...,2])

    mW_t  = np.concatenate([m(Wp_t),  m(Wm_t)])
    mW_p  = np.concatenate([m(Wp_p),  m(Wm_p)])
    mt_t  = np.concatenate([m(t_t),   m(tbar_t)])
    mt_p  = np.concatenate([m(t_p),   m(tbar_p)])
    pTt_t = np.concatenate([np.hypot(t_t[...,0],    t_t[...,1]),
                             np.hypot(tbar_t[...,0], tbar_t[...,1])])
    pTt_p = np.concatenate([np.hypot(t_p[...,0],    t_p[...,1]),
                             np.hypot(tbar_p[...,0], tbar_p[...,1])])
    mtt_t = m(t_t + tbar_t)
    mtt_p = m(t_p + tbar_p)

    print(f"mW truth/pred   medians: {np.median(mW_t):.2f} / {np.median(mW_p):.2f}")
    print(f"mt truth/pred   medians: {np.median(mt_t):.2f} / {np.median(mt_p):.2f}")
    print(f"pT(t) tr/pr medians: {np.median(pTt_t):.2f} / {np.median(pTt_p):.2f}")
    print(f"mtt tr/pr medians: {np.median(mtt_t):.2f} / {np.median(mtt_p):.2f}")

    specs = [
        ("(a) $m_W$ [GeV]",       mW_t,  mW_p,  np.linspace(50, 110, 30),  True),
        ("(b) $m_t$ [GeV]",       mt_t,  mt_p,  np.linspace(100, 240, 36), False),
        ("(c) $p_T(t)$ [GeV]",    pTt_t, pTt_p, np.linspace(0, 600, 31),   True),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 6),
                             gridspec_kw={"height_ratios":[3,1], "hspace":0.07, "wspace":0.24})
    for col, (xl, t, p, bins, ylog) in enumerate(specs):
        ax, axr = axes[0, col], axes[1, col]
        h_t, _ = np.histogram(t, bins=bins)
        h_p, _ = np.histogram(p, bins=bins)
        ctr = 0.5*(bins[:-1]+bins[1:])
        ax.stairs(h_t, bins, color="0.5", fill=True, alpha=0.45, label=r"$\nu$-Truth")
        ax.stairs(h_p, bins, color="C0", linewidth=1.6, label=r"$\nu^2$-Flows (idx 0)")
        if ylog: ax.set_yscale("log")
        if col == 0: ax.set_ylim(1e-1, 1e7)   # (a) mW  log range
        if col == 1: ax.set_ylim(top=40000)   # (b) mt  linear cap
        ax.set_title(xl)
        if col == 0: ax.legend(frameon=False, fontsize=9)
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = np.where(h_t>0, h_p/h_t, np.nan)
            ee = np.where(h_t>0, np.sqrt(h_p)/h_t, np.nan)
        axr.axhline(1.0, color="0.5")
        axr.errorbar(ctr, rr, yerr=ee, fmt="o", color="C0", markersize=3)
        axr.set_ylim(0, 2); axr.set_xlabel(xl); axr.set_ylabel("Ratio" if col == 0 else "")

    fig.suptitle(r"Fig 4 — $m_W$, $m_t$, $p_T(t)$ (crossed pairing, idx 0)", y=0.99)
    out = OUT / "eval_fig4.png"
    fig.savefig(out, bbox_inches="tight", dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
