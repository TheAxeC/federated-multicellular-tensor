"""Stream a CELLxGENE .h5ad -> donor x celltype x gene pseudobulk cache (parameterised prefix).

Reuses build_pseudobulk.py's chunked-CSR streaming (memory-safe; never loads X whole), resolving the
CELLxGENE-standard obs columns (donor_id / cell_type / disease) and var feature_name. Writes
  cache/{prefix}_pseudobulk.npz   counts [n_groups x n_gene] + n_cells per group
  cache/{prefix}_groups.csv       group, donor, celltype, n_cells, disease
  cache/{prefix}_genes.txt        gene symbols

Usage:  python3 build_generic.py <prefix> <h5ad_filename_in_config.H5AD_KEYS>
        python3 build_generic.py kidney kidney.h5ad
"""
import sys
import h5py
import numpy as np
import pandas as pd
from core import config as C
from core.build_pseudobulk import read_obs_col, resolve, gene_names, DONOR_CANDS, CELLTYPE_CANDS, DISEASE_CANDS, CHUNK


def main(prefix, fname):
    path = C.h5ad(fname)
    with h5py.File(path, "r") as f:
        obs, var = f["obs"], f["var"]
        dcol = resolve(obs, DONOR_CANDS, "donor")
        ccol = resolve(obs, CELLTYPE_CANDS, "celltype")
        scol = resolve(obs, DISEASE_CANDS, "disease")
        print(f"[{prefix}] resolved: donor={dcol}  celltype={ccol}  disease={scol}")
        donor = read_obs_col(obs, dcol).astype(str)
        ctype = read_obs_col(obs, ccol).astype(str)
        disease = read_obs_col(obs, scol).astype(str)
        genes = gene_names(var).astype(str)
        n_cells, n_gene = len(donor), len(genes)
        print(f"[{prefix}] cells={n_cells:,} genes={n_gene:,} donors={len(set(donor))} "
              f"celltypes={len(set(ctype))}")

        groups = pd.Index(sorted({f"{d}|{c}" for d, c in zip(donor, ctype)}))
        gmap = {g: i for i, g in enumerate(groups)}
        cell_grp = np.array([gmap[f"{d}|{c}"] for d, c in zip(donor, ctype)], dtype=np.int64)
        n_g = len(groups)
        PB = np.zeros((n_g, n_gene), dtype=np.float64)
        n_cells_grp = np.zeros(n_g, dtype=np.int64)
        np.add.at(n_cells_grp, cell_grp, 1)

        Xpath = "raw/X" if "raw" in f and "X" in f["raw"] else "X"
        X = f[Xpath]
        if not isinstance(X, h5py.Group):
            raise RuntimeError(f"{Xpath} is dense; not handled")
        data, indices, indptr = X["data"], X["indices"], X["indptr"]
        assert indptr.shape[0] - 1 == n_cells, "CSR rows != n_cells (matrix may be CSC)"
        print(f"[{prefix}] streaming sparse {Xpath} in {CHUNK}-cell chunks ...")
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

    np.savez_compressed(C.CACHE / f"{prefix}_pseudobulk.npz",
                        counts=PB.astype(np.float32), n_cells=n_cells_grp.astype(float))
    (C.CACHE / f"{prefix}_genes.txt").write_text("\n".join(genes))
    gdf = pd.DataFrame({"group": groups})
    gdf[["donor", "celltype"]] = gdf["group"].str.split("|", expand=True)
    gdf["n_cells"] = n_cells_grp
    gdf["disease"] = gdf["donor"].map(dict(zip(donor, disease)))
    gdf.to_csv(C.CACHE / f"{prefix}_groups.csv", index=False)
    print(f"[{prefix}] wrote {n_g} groups x {n_gene} genes")
    print(gdf.drop_duplicates("donor")["disease"].value_counts().to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
