"""Load the pseudobulk cache -> normalized (donor x celltype x gene) tensor + mask + metadata.

CPM-log per group, top-K highly-variable genes, z-score per gene across observed slabs. Donors
restricted to those with >= MIN_CT cell types present so the multicellular coupling is estimable.
"""
import numpy as np
import pandas as pd
from core import config as C

MIN_CELLS = 20          # a (donor,celltype) group needs >= this many cells to be trusted
MIN_CT = 4              # a donor needs >= this many cell types present
HVG = 1500


def load_tensor(hvg=HVG, min_cells=MIN_CELLS, min_ct=MIN_CT, prefix="lupus"):
    npz = np.load(C.CACHE / f"{prefix}_pseudobulk.npz")
    counts = npz["counts"].astype(np.float64)
    ncells = npz["n_cells"]
    genes = np.array((C.CACHE / f"{prefix}_genes.txt").read_text().splitlines())
    gdf = pd.read_csv(C.CACHE / f"{prefix}_groups.csv")

    # CPM-log per group
    lib = counts.sum(1, keepdims=True); lib[lib == 0] = 1
    logcpm = np.log1p(counts / lib * 1e6)
    gdf = gdf.reset_index(drop=True)
    ok = (gdf["n_cells"].to_numpy() >= min_cells)

    donors = pd.Index(sorted(gdf["donor"].unique()))
    celltypes = pd.Index(sorted(gdf["celltype"].unique()))
    di = {d: i for i, d in enumerate(donors)}
    ci = {c: i for i, c in enumerate(celltypes)}
    nD, nC, nG = len(donors), len(celltypes), len(genes)

    T = np.zeros((nD, nC, nG)); M = np.zeros((nD, nC))
    for r in range(len(gdf)):
        if not ok[r]:
            continue
        i, j = di[gdf.at[r, "donor"]], ci[gdf.at[r, "celltype"]]
        T[i, j] = logcpm[r]; M[i, j] = 1
    # keep donors with enough cell types
    keepD = M.sum(1) >= min_ct
    T, M, donors = T[keepD], M[keepD], donors[keepD]

    # HVG by variance across observed slabs
    flat = T.reshape(-1, nG); fm = (M.reshape(-1) > 0)
    var = flat[fm].var(0)
    sel = np.argsort(var)[::-1][:hvg]
    T, genes = T[:, :, sel], genes[sel]

    # scITD-style: center+scale each gene WITHIN each cell type across donors, so the tensor
    # carries inter-individual variation (not cell-type baseline). mu,sd shape (celltype, gene).
    obs = (M[:, :, None] > 0)                               # (D, C, 1)
    cnt = obs.sum(0); cnt[cnt == 0] = 1                     # (C, 1)
    mu = (T * obs).sum(0) / cnt                             # (C, G)
    sd = np.sqrt(((T - mu[None]) ** 2 * obs).sum(0) / cnt) + 1e-6
    T = (T - mu[None]) / sd[None] * obs
    T = np.clip(np.nan_to_num(T, nan=0.0, posinf=0.0, neginf=0.0), -10, 10) * obs

    out = dict(T=T, M=M, donors=np.array(donors), celltypes=np.array(celltypes), genes=genes)
    if "disease" in gdf.columns:                            # lupus carries disease in groups.csv
        dis = gdf.drop_duplicates("donor").set_index("donor")["disease"]
        out["disease"] = dis.reindex(donors).to_numpy().astype(str)
    return out


def sle_label(disease):
    """1 = SLE/lupus, 0 = control/normal. Robust to label spelling."""
    s = np.char.lower(disease.astype(str))
    is_sle = np.array(["lupus" in x or "sle" in x or "systemic" in x for x in s])
    return is_sle.astype(int)
