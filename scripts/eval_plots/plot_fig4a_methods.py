"""Fig 4a: standalone matplotlib plot, truth + 6 prediction methods.
No paper overlay — just clean step histograms with ratio panel.

Methods:
  1. truth                 — MC-level ν + ν̄
  2. idx 0 (sample)        — single random draw from flow
  3. MAP (mode)            — argmax log_p per event
  4. idx all (smoothed)    — mean of 256 per-idx histograms
  5. idx bootstrap         — mean of 256 p-weighted draws (softmax log_p)
  6. FF (mean of 4-vecs)   — per-event mean of 256 neutrino 3-vectors
  7. FF weighted           — per-event softmax-weighted mean of 256 neutrino 3-vectors

Input: outputs/eval_cut.h5.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import h5py, numpy as np
import matplotlib.pyplot as plt
from common import order_lep, order_nu, EVAL, OUT as PLOTS

N_BOOTSTRAP = 256
SEED = 0


def mW_4vec(lpt, let, lph, npx, npy, npz):
    lpx = lpt*np.cos(lph); lpy = lpt*np.sin(lph); lpz = lpt*np.sinh(let)
    lE = np.sqrt(lpx**2 + lpy**2 + lpz**2)
    nE = np.sqrt(npx**2 + npy**2 + npz**2)
    E  = lE + nE; px = lpx + npx; py = lpy + npy; pz = lpz + npz
    return np.sqrt(np.maximum(E**2 - (px**2 + py**2 + pz**2), 0.0))


def softmax(lp, T=1.0):
    y = lp / T - (lp / T).max(axis=1, keepdims=True)
    w = np.exp(y); w /= w.sum(axis=1, keepdims=True)
    return w


def clip_hist(mWp, mWn, in_rng, bins):
    pred = np.concatenate([mWp, mWn])[in_rng]
    below = int((pred < 50).sum())
    above = int((pred > 110).sum())
    h, _ = np.histogram(np.clip(pred, 50, 110), bins=bins)
    return h, below, above


def main():
    with h5py.File(EVAL, "r") as f:
        lep   = f["delphes/leptons"][:]
        nu    = f["delphes/neutrinos"][:]
        p_nu  = f["predictions/neutrino"][:]
        p_anu = f["predictions/antineutrino"][:]
        lp    = f["predictions/log_probs"][:]
    print(f"Events: {len(nu):,}")

    lpt, let, lph, _ = order_lep(lep)
    npt, net, nph    = order_nu(nu)

    t_npx = npt*np.cos(nph); t_npy = npt*np.sin(nph); t_npz = npt*np.sinh(net)
    mWp_t = mW_4vec(lpt[:,1], let[:,1], lph[:,1], t_npx[:,0], t_npy[:,0], t_npz[:,0])
    mWn_t = mW_4vec(lpt[:,0], let[:,0], lph[:,0], t_npx[:,1], t_npy[:,1], t_npz[:,1])

    N, S, _ = p_nu.shape
    mWp_all = mW_4vec(lpt[:,1][:,None], let[:,1][:,None], lph[:,1][:,None],
                      p_nu[..., 0], p_nu[..., 1], p_nu[..., 2])
    mWn_all = mW_4vec(lpt[:,0][:,None], let[:,0][:,None], lph[:,0][:,None],
                      p_anu[..., 0], p_anu[..., 1], p_anu[..., 2])

    truth  = np.concatenate([mWp_t, mWn_t])
    in_rng = (truth >= 50) & (truth <= 110)
    trcut  = truth[in_rng]
    bins   = np.linspace(50, 110, 30)
    h_t, _ = np.histogram(trcut, bins=bins)

    results = {}
    # idx 0
    h, *_ = clip_hist(mWp_all[:,0], mWn_all[:,0], in_rng, bins)
    results["idx0 (sample)"] = h
    # MAP
    sel = np.argmax(lp, axis=1); ar = np.arange(N)
    h, *_ = clip_hist(mWp_all[ar, sel], mWn_all[ar, sel], in_rng, bins)
    results["MAP (mode)"] = h
    # idx all smoothed
    hs = [clip_hist(mWp_all[:,k], mWn_all[:,k], in_rng, bins)[0] for k in range(S)]
    results["idx all (smoothed)"] = np.mean(hs, axis=0)
    # idx bootstrap
    w = softmax(lp, T=1.0); cum = np.cumsum(w, axis=1)
    rng = np.random.default_rng(SEED)
    hs_b = []
    for _ in range(N_BOOTSTRAP):
        u = rng.random(N)
        idx = np.minimum((cum < u[:, None]).sum(axis=1), S - 1)
        h, *_ = clip_hist(mWp_all[ar, idx], mWn_all[ar, idx], in_rng, bins)
        hs_b.append(h)
    results["idx bootstrap (p-weighted)"] = np.mean(hs_b, axis=0)
    # FF
    p_nu_ff  = p_nu.mean(axis=1)
    p_anu_ff = p_anu.mean(axis=1)
    mWp_ff = mW_4vec(lpt[:,1], let[:,1], lph[:,1], p_nu_ff[:,0], p_nu_ff[:,1], p_nu_ff[:,2])
    mWn_ff = mW_4vec(lpt[:,0], let[:,0], lph[:,0], p_anu_ff[:,0], p_anu_ff[:,1], p_anu_ff[:,2])
    h, *_ = clip_hist(mWp_ff, mWn_ff, in_rng, bins)
    results["FF (mean of 4-vecs)"] = h
    # FF weighted
    p_nu_ffw  = np.einsum('nk,nkd->nd', w, p_nu)
    p_anu_ffw = np.einsum('nk,nkd->nd', w, p_anu)
    mWp_ffw = mW_4vec(lpt[:,1], let[:,1], lph[:,1],
                      p_nu_ffw[:,0], p_nu_ffw[:,1], p_nu_ffw[:,2])
    mWn_ffw = mW_4vec(lpt[:,0], let[:,0], lph[:,0],
                      p_anu_ffw[:,0], p_anu_ffw[:,1], p_anu_ffw[:,2])
    h, *_ = clip_hist(mWp_ffw, mWn_ffw, in_rng, bins)
    results["FF weighted"] = h

    colors = {
        "idx0 (sample)":               "C0",
        "MAP (mode)":                  "C2",
        "idx all (smoothed)":          "C4",
        "idx bootstrap (p-weighted)":  "C9",
        "FF (mean of 4-vecs)":         "C6",
        "FF weighted":                 "C1",
    }

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )
    ctr = 0.5 * (bins[:-1] + bins[1:])
    ax.stairs(h_t, bins, color="0.4", fill=True, alpha=0.4,
              label=f"truth  (peak {h_t.max():,})")
    for name, h in results.items():
        ax.stairs(h, bins, color=colors[name], linewidth=1.8,
                  label=f"{name}  (peak {h.max():,.0f})")

    ax.set_yscale("log")
    ax.set_ylim(1e-1, 1e7)
    ax.set_ylabel("Entries")
    ax.set_title(r"$m_W$ reconstruction — truth vs prediction reductions (eval_cut.h5)")
    ax.legend(loc="upper right", fontsize=9, frameon=False)

    axr.axhline(1.0, color="0.5")
    for name, h in results.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(h_t > 0, h / h_t, np.nan)
        axr.plot(ctr, r, "o-", color=colors[name], markersize=3, linewidth=1)
    axr.set_ylim(0, 2)
    axr.set_xlabel(r"$m_W$ [GeV]")
    axr.set_ylabel("Pred / truth")

    out = PLOTS / "fig4a_methods.png"
    fig.savefig(out, bbox_inches="tight", dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
