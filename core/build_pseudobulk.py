"""Stream the lupus .h5ad raw counts -> donor x celltype x gene pseudobulk tensor.

Reads the CSR matrix in cell-row chunks (never loads it whole), summing counts into a dense
(n_donor*n_celltype) x n_gene accumulator keyed by (donor, celltype). Writes:
  cache/lupus_pseudobulk.npz   counts [n_groups x n_gene] (float32) + n_cells per group
  cache/lupus_groups.csv       group, donor, celltype, n_cells, disease
  cache/lupus_genes.txt        gene symbols
so centralized.py / federated.py build the tensor from a small cache, not the 12 GB file.

obs column names are resolved against candidate lists (CELLxGENE / Perez schema vary); run
inspect_h5ad.py first and adjust DONOR/CELLTYPE/DISEASE candidates if resolution fails.
"""
import h5py
import numpy as np
import pandas as pd
from core import config as C

DONOR_CANDS = ["ind_cov", "donor_id", "individual", "individual_id", "donor", "patient"]
CELLTYPE_CANDS = ["cell_type", "cg_cov", "ct_cov", "author_cell_type", "louvain", "cell_type_broad"]
DISEASE_CANDS = ["disease", "SLE_status", "disease_state", "Status", "status", "Processing_Cohort"]
CHUNK = 50_000


def read_obs_col(obs, key):
    node = obs[key]
    if isinstance(node, h5py.Group):
        cats = node["categories"][:]
        cats = np.array([c.decode() if isinstance(c, bytes) else c for c in cats])
        codes = node["codes"][:]
        return np.where(codes >= 0, cats[codes.clip(min=0)], "NA")
    arr = node[:]
    return np.array([x.decode() for x in arr]) if arr.dtype.kind == "S" else arr


def resolve(obs, cands, what):
    for c in cands:
        if c in obs:
            return c
    raise KeyError(f"no {what} column among {cands}; obs has {list(obs.keys())}")


def gene_names(var):
    for gk in ("feature_name", "_index", "feature_id"):
        if gk in var:
            node = var[gk]
            if isinstance(node, h5py.Group):
                cats = node["categories"][:]; codes = node["codes"][:]
                cats = np.array([c.decode() if isinstance(c, bytes) else c for c in cats])
                return cats[codes]
            arr = node[:]
            return np.array([x.decode() for x in arr]) if arr.dtype.kind == "S" else arr
    raise KeyError("no gene-name column in var")


def main():
    if (C.CACHE / "lupus_pseudobulk.npz").exists():
        print("[cache] lupus_pseudobulk.npz present; skipping the atlas rebuild")
        return
    with h5py.File(C.H5AD, "r") as f:
        obs, var = f["obs"], f["var"]
        dcol = resolve(obs, DONOR_CANDS, "donor")
        ccol = resolve(obs, CELLTYPE_CANDS, "celltype")
        scol = resolve(obs, DISEASE_CANDS, "disease")
        print(f"resolved: donor={dcol}  celltype={ccol}  disease={scol}")
        donor = read_obs_col(obs, dcol).astype(str)
        ctype = read_obs_col(obs, ccol).astype(str)
        disease = read_obs_col(obs, scol).astype(str)
        genes = gene_names(var).astype(str)
        n_cells, n_gene = len(donor), len(genes)
        print(f"cells={n_cells:,}  genes={n_gene:,}  donors={len(set(donor))}  "
              f"celltypes={sorted(set(ctype))}")

        # group index per cell
        groups = pd.Index(sorted({f"{d}|{c}" for d, c in zip(donor, ctype)}))
        gmap = {g: i for i, g in enumerate(groups)}
        cell_grp = np.array([gmap[f"{d}|{c}"] for d, c in zip(donor, ctype)], dtype=np.int64)
        n_g = len(groups)
        PB = np.zeros((n_g, n_gene), dtype=np.float64)
        n_cells_grp = np.zeros(n_g, dtype=np.int64)
        np.add.at(n_cells_grp, cell_grp, 1)

        # locate raw counts CSR
        Xpath = "raw/X" if "raw" in f and "X" in f["raw"] else "X"
        X = f[Xpath]
        if isinstance(X, h5py.Group):                         # sparse
            data, indices, indptr = X["data"], X["indices"], X["indptr"]
            assert indptr.shape[0] - 1 == n_cells, "CSR rows != n_cells (matrix may be CSC)"
            print(f"streaming sparse {Xpath} in {CHUNK}-cell chunks ...")
            for i0 in range(0, n_cells, CHUNK):
                i1 = min(i0 + CHUNK, n_cells)
                p0, p1 = int(indptr[i0]), int(indptr[i1])
                dat = data[p0:p1].astype(np.float64)
                idx = indices[p0:p1]
                rowlen = np.diff(indptr[i0:i1 + 1])
                rows = np.repeat(np.arange(i0, i1), rowlen)
                np.add.at(PB, (cell_grp[rows], idx), dat)
                print(f"  {i1:,}/{n_cells:,}", end="\r")
            print()
        else:
            raise RuntimeError(f"{Xpath} is dense; add a dense path if needed")

    np.savez_compressed(C.CACHE / "lupus_pseudobulk.npz",
                        counts=PB.astype(np.float32), n_cells=n_cells_grp.astype(float))
    (C.CACHE / "lupus_genes.txt").write_text("\n".join(genes))
    gdf = pd.DataFrame({"group": groups})
    gdf[["donor", "celltype"]] = gdf["group"].str.split("|", expand=True)
    gdf["n_cells"] = n_cells_grp
    d2dis = dict(zip(donor, disease))
    gdf["disease"] = gdf["donor"].map(d2dis)
    gdf.to_csv(C.CACHE / "lupus_groups.csv", index=False)
    print(f"wrote pseudobulk: {n_g} groups x {n_gene} genes")
    print(gdf.groupby(["celltype"]).size().to_string())
    print("disease split (donors):")
    print(gdf.drop_duplicates("donor")["disease"].value_counts().to_string())


if __name__ == "__main__":
    main()
