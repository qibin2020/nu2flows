"""Build a self-contained evaluation file combining:
  - conditioning inputs (raw delphes/* from test.h5, cut subset)
  - flow predictions (neutrino, antineutrino, log_probs from outputs/test.h5)
  - cut metadata (mask, original indices)

Selection: match==3 & nbjets>=2  (paper cuts, ~27,737 events from 75,496).
All datasets gzip-4 compressed.
"""
from pathlib import Path

import h5py
import numpy as np


RUN  = Path("/pscratch/sd/b/binus/Playground/AI_nu2flow/nu2flows/nuflows/fig4a_v2_fp32_cuts")
DATA = Path("/pscratch/sd/b/binus/Playground/AI_nu2flow/data/test.h5")
PRED = RUN / "outputs" / "test.h5"
OUT  = RUN / "outputs" / "eval_cut.h5"


def write_compressed(grp: h5py.Group, name: str, arr: np.ndarray, chunks=None):
    grp.create_dataset(
        name, data=arr,
        compression="gzip", compression_opts=4, shuffle=True,
        chunks=chunks,
    )


def main():
    print(f"Reading delphes from {DATA}")
    with h5py.File(DATA, "r") as f:
        d = f["delphes"]
        match = d["matchability"][:]
        nbj   = d["nbjets"][:]
        mask  = (match == 3) & (nbj >= 2)
        keys = list(d.keys())
        delphes_arrays = {}
        skipped = []
        for k in keys:
            arr = d[k][:]
            if arr.shape[0] == len(mask):
                delphes_arrays[k] = arr[mask]
            else:
                skipped.append((k, arr.shape))
        if skipped:
            print(f"  Skipped non-event-aligned keys: {skipped}")
    N = int(mask.sum())
    print(f"Cut: match==3 & nbj>=2  →  {N:,} events (of {len(mask):,})")

    print(f"Reading predictions from {PRED}")
    with h5py.File(PRED, "r") as f:
        nu_s  = f["neutrino"][:][mask]
        anu_s = f["antineutrino"][:][mask]
        lp    = f["log_probs"][:][mask]
    print(f"  neutrino      shape={nu_s.shape}  dtype={nu_s.dtype}")
    print(f"  antineutrino  shape={anu_s.shape}  dtype={anu_s.dtype}")
    print(f"  log_probs     shape={lp.shape}  dtype={lp.dtype}")

    orig_idx = np.nonzero(mask)[0].astype(np.int32)

    print(f"Writing {OUT}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(OUT, "w") as f:
        f.attrs["source_data"]    = str(DATA)
        f.attrs["source_pred"]    = str(PRED)
        f.attrs["cut"]            = "matchability==3 & nbjets>=2"
        f.attrs["n_events"]       = N
        f.attrs["n_samples_per"]  = int(nu_s.shape[1])

        g_d = f.create_group("delphes")
        for k, arr in delphes_arrays.items():
            chunks = None
            if arr.ndim >= 2 and arr.shape[0] > 1024:
                chunks = (min(1024, arr.shape[0]),) + arr.shape[1:]
            elif arr.ndim == 1 and arr.shape[0] > 8192:
                chunks = (min(8192, arr.shape[0]),)
            write_compressed(g_d, k, arr, chunks=chunks)
            print(f"  delphes/{k:20s} shape={arr.shape}  dtype={arr.dtype}")

        g_p = f.create_group("predictions")
        write_compressed(g_p, "neutrino",     nu_s,  chunks=(min(256, N), nu_s.shape[1], 3))
        write_compressed(g_p, "antineutrino", anu_s, chunks=(min(256, N), anu_s.shape[1], 3))
        write_compressed(g_p, "log_probs",    lp,    chunks=(min(1024, N), lp.shape[1]))

        g_m = f.create_group("meta")
        write_compressed(g_m, "cut_mask", mask)
        write_compressed(g_m, "orig_idx", orig_idx)

    size_mb = OUT.stat().st_size / (1024**2)
    print(f"\nWrote {OUT}  ({size_mb:,.1f} MB)")
    print(f"  root attrs: {dict(h5py.File(OUT, 'r').attrs.items())}")


if __name__ == "__main__":
    main()
