"""Fig 2: neutrino kinematics (pT, η, E) pooled over ν + ν̄ — truth vs idx 0."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from common import load, order_nu, p_to_kine, OUT


def main():
    lep, nu, met, jets, ji, nu_s, anu_s = load()
    N = len(nu)
    print(f"Events: {N:,}")

    # Truth (pool ν and ν̄)
    pt_t, eta_t, _ = order_nu(nu)
    t_pt  = np.concatenate([pt_t[:,0], pt_t[:,1]])
    t_eta = np.concatenate([eta_t[:,0], eta_t[:,1]])
    t_E   = t_pt * np.cosh(t_eta)

    # Pred
    p_nu_pt, p_nu_eta, _, p_nu_E = p_to_kine(nu_s)
    p_nb_pt, p_nb_eta, _, p_nb_E = p_to_kine(anu_s)
    p_pt  = np.concatenate([p_nu_pt, p_nb_pt])
    p_eta = np.concatenate([p_nu_eta, p_nb_eta])
    p_E   = np.concatenate([p_nu_E, p_nb_E])

    specs = [
        (r"$p_T$ [GeV]", t_pt,  p_pt,  np.linspace(0, 300, 31), True),
        (r"$\eta$",      t_eta, p_eta, np.linspace(-6, 6, 31),  False),
        (r"$E$ [GeV]",   t_E,   p_E,   np.linspace(0, 600, 31), True),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 6),
                             gridspec_kw={"height_ratios":[3,1], "hspace":0.06, "wspace":0.22})
    for col, (xl, t, p, bins, ylog) in enumerate(specs):
        ax, axr = axes[0, col], axes[1, col]
        h_t, _ = np.histogram(t, bins=bins)
        h_p, _ = np.histogram(p, bins=bins)
        ctr = 0.5*(bins[:-1]+bins[1:])
        ax.stairs(h_t, bins, color="0.5", fill=True, alpha=0.45, label=r"$\nu$-Truth")
        ax.stairs(h_p, bins, color="C0", linewidth=1.6, label=r"$\nu^2$-Flows (idx 0)")
        if ylog: ax.set_yscale("log")
        ax.set_title(xl)
        if col == 0: ax.legend(frameon=False, fontsize=9)
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = np.where(h_t>0, h_p/h_t, np.nan)
            ee = np.where(h_t>0, np.sqrt(h_p)/h_t, np.nan)
        axr.axhline(1.0, color="0.5")
        axr.errorbar(ctr, rr, yerr=ee, fmt="o", color="C0", markersize=3)
        axr.set_ylim(0, 2); axr.set_xlabel(xl); axr.set_ylabel("Ratio" if col == 0 else "")

    fig.suptitle(r"Fig 2 — Neutrino kinematics, pooled $\nu + \bar\nu$ (idx 0)", y=0.99)
    out = OUT / "eval_fig2.png"
    fig.savefig(out, bbox_inches="tight", dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
