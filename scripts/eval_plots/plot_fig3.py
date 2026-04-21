"""Fig 3: |Δη|, |Δφ| (unwrapped), ΔR (unwrapped) between ν and ν̄
— truth vs ν²-Flows idx 0.

Unwrapped: Δφ = |φ1 − φ2| (no (mod 2π) wrap). Range [0, 2π].
ΔR = sqrt(Δη² + Δφ_unwrap²).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from common import load, order_nu, p_to_kine, OUT


def main():
    lep, nu, met, jets, ji, nu_s, anu_s = load()

    # Truth
    pt_t, eta_t, phi_t = order_nu(nu)
    t_deta = np.abs(eta_t[:,0] - eta_t[:,1])
    t_dphi = np.abs(phi_t[:,0] - phi_t[:,1])
    t_dR   = np.sqrt(t_deta**2 + t_dphi**2)

    # Pred
    _, p_nu_eta, p_nu_phi, _ = p_to_kine(nu_s)
    _, p_nb_eta, p_nb_phi, _ = p_to_kine(anu_s)
    p_deta = np.abs(p_nu_eta - p_nb_eta)
    p_dphi = np.abs(p_nu_phi - p_nb_phi)
    p_dR   = np.sqrt(p_deta**2 + p_dphi**2)

    specs = [
        (r"$|\Delta\eta(\nu,\bar\nu)|$", t_deta, p_deta, np.linspace(0, 8, 33)),
        (r"$|\Delta\phi(\nu,\bar\nu)|$ (unwrapped)", t_dphi, p_dphi, np.linspace(0, 2*np.pi, 33)),
        (r"$\Delta R(\nu,\bar\nu)$ (unwrapped $\Delta\phi$)", t_dR, p_dR, np.linspace(0, 10, 41)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 6),
                             gridspec_kw={"height_ratios":[3,1], "hspace":0.06, "wspace":0.22})
    for col, (xl, t, p, bins) in enumerate(specs):
        ax, axr = axes[0, col], axes[1, col]
        h_t, _ = np.histogram(t, bins=bins)
        h_p, _ = np.histogram(p, bins=bins)
        ctr = 0.5*(bins[:-1]+bins[1:])
        ax.stairs(h_t, bins, color="0.5", fill=True, alpha=0.45, label=r"$\nu$-Truth")
        ax.stairs(h_p, bins, color="C0", linewidth=1.6, label=r"$\nu^2$-Flows (idx 0)")
        ax.set_yscale("log")
        ax.set_title(xl)
        if col == 0: ax.legend(frameon=False, fontsize=9)
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = np.where(h_t>0, h_p/h_t, np.nan)
            ee = np.where(h_t>0, np.sqrt(h_p)/h_t, np.nan)
        axr.axhline(1.0, color="0.5")
        axr.errorbar(ctr, rr, yerr=ee, fmt="o", color="C0", markersize=3)
        axr.set_ylim(0, 2); axr.set_xlabel(xl); axr.set_ylabel("Ratio" if col == 0 else "")

    fig.suptitle(r"Fig 3 — Angular separation between $\nu$ and $\bar\nu$ (unwrapped $\Delta\phi$)", y=0.99)
    out = OUT / "eval_fig3.png"
    fig.savefig(out, bbox_inches="tight", dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
