"""Fig 5: tt-system — (a) mtt, (b) pT(tt), (c) y(tt) — truth vs ν²-Flows idx 0."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from common import load, order_lep, order_nu, p_to_kine, bjet_4vec, mass4, OUT


def rapidity(E, pz):
    return 0.5 * np.log(np.maximum((E + pz) / np.maximum(E - pz, 1e-9), 1e-9))


def main():
    lep, nu, met, jets, ji, nu_s, anu_s = load()
    b_top, b_ant = bjet_4vec(jets, ji)

    lpt, let, lph, lE = order_lep(lep)
    lp4 = np.stack([lpt*np.cos(lph), lpt*np.sin(lph), lpt*np.sinh(let), lE], -1)

    npt, net, nph = order_nu(nu)
    t_npx = npt*np.cos(nph); t_npy = npt*np.sin(nph); t_npz = npt*np.sinh(net)
    t_nE  = np.sqrt(t_npx**2 + t_npy**2 + t_npz**2)
    t_n4  = np.stack([t_npx, t_npy, t_npz, t_nE], -1)

    _, _, _, p_nu_E = p_to_kine(nu_s)
    _, _, _, p_nb_E = p_to_kine(anu_s)
    p_n4  = np.stack([nu_s[:,0], nu_s[:,1], nu_s[:,2], p_nu_E], -1)
    p_nb4 = np.stack([anu_s[:,0], anu_s[:,1], anu_s[:,2], p_nb_E], -1)

    t_sys_t = b_top + lp4[:,1] + t_n4[:,0] + b_ant + lp4[:,0] + t_n4[:,1]
    t_sys_p = b_top + lp4[:,1] + p_n4       + b_ant + lp4[:,0] + p_nb4

    def m(v):  return mass4(v[...,3], v[...,0], v[...,1], v[...,2])
    def pt(v): return np.hypot(v[...,0], v[...,1])

    mtt_t = m(t_sys_t);  mtt_p = m(t_sys_p)
    ptt_t = pt(t_sys_t); ptt_p = pt(t_sys_p)
    ytt_t = rapidity(t_sys_t[...,3], t_sys_t[...,2])
    ytt_p = rapidity(t_sys_p[...,3], t_sys_p[...,2])

    print(f"mtt  med tr/pr: {np.median(mtt_t):.2f}/{np.median(mtt_p):.2f}")
    print(f"pTtt med tr/pr: {np.median(ptt_t):.2f}/{np.median(ptt_p):.2f}")
    print(f"ytt  med tr/pr: {np.median(ytt_t):.3f}/{np.median(ytt_p):.3f}")

    specs = [
        ("(a) $m_{tt}$ [GeV]",     mtt_t, mtt_p, np.linspace(300, 1000, 51), True),
        ("(b) $p_T(tt)$ [GeV]",    ptt_t, ptt_p, np.linspace(0, 600, 31),    True),
        ("(c) $y(tt)$",            ytt_t, ytt_p, np.linspace(-3, 3, 31),     False),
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

    fig.suptitle(r"Fig 5 — $t\bar t$ system: $m_{tt}$, $p_T(tt)$, $y(tt)$ (idx 0)", y=0.99)
    out = OUT / "eval_fig5.png"
    fig.savefig(out, bbox_inches="tight", dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
