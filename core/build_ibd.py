"""Stream IBDverse .h5ad -> sample x compartment x gene pseudobulk (GUT tissue only).

Unit = sample_id (731 gut samples), compartment = author_cell_type_category (9: epithelial subsets +
Mesenchymal stromal + B/T-ILC/Myeloid/Plasma immune). Blood excluded (avoids PBMC monocyte dominance;
keeps the multi-compartment GUT context where epithelial/stromal/immune coordination matters).
Carries disease (Crohn vs normal) + inflammation (inflamed vs uninflamed) + donor per sample.
"""
import h5py
import numpy as np
import pandas as pd
from core import config as C
from core.build_pseudobulk import read_obs_col, gene_names

CHUNK = 50_000


def main():
    if (C.CACHE / "ibd_pseudobulk.npz").exists():
        print("[cache] ibd_pseudobulk.npz present; skipping the atlas rebuild")
        return
    with h5py.File(C.DATA / "ibd.h5ad", "r") as f:
        obs, var = f["obs"], f["var"]
        sample = read_obs_col(obs, "sample_id").astype(str)
        comp = read_obs_col(obs, "author_cell_type_category").astype(str)
        tissue = read_obs_col(obs, "tissue").astype(str)
        disease = read_obs_col(obs, "disease").astype(str)
        inflam = read_obs_col(obs, "author_inflammation_status").astype(str)
        donor = read_obs_col(obs, "donor_id").astype(str)
        genes = gene_names(var).astype(str)
        n_cells, n_gene = len(sample), len(genes)

        keep = np.isin(tissue, ["ileum", "rectum"]) & (comp != "nan") & (sample != "nan")
        print(f"cells={n_cells:,} genes={n_gene:,} | gut cells kept: {keep.sum():,} | "
              f"samples={len(set(sample[keep]))} compartments={sorted(set(comp[keep]))}")

        groups = pd.Index(sorted({f"{s}|{c}" for s, c in zip(sample[keep], comp[keep])}))
        gmap = {g: i for i, g in enumerate(groups)}
        cell_grp = np.full(n_cells, -1, dtype=np.int64)
        for i in np.where(keep)[0]:
            cell_grp[i] = gmap[f"{sample[i]}|{comp[i]}"]
        n_g = len(groups)
        PB = np.zeros((n_g, n_gene)); ncg = np.zeros(n_g, dtype=np.int64)
        np.add.at(ncg, cell_grp[cell_grp >= 0], 1)

        Xpath = "raw/X" if "raw" in f and "X" in f["raw"] else "X"
        X = f[Xpath]; data, indices, indptr = X["data"], X["indices"], X["indptr"]
        assert indptr.shape[0] - 1 == n_cells, "CSR rows != n_cells"
        print(f"streaming {Xpath} ({n_cells:,} cells) ...")
        for i0 in range(0, n_cells, CHUNK):
            i1 = min(i0 + CHUNK, n_cells)
            p0, p1 = int(indptr[i0]), int(indptr[i1])
            dat = data[p0:p1].astype(np.float64); idx = indices[p0:p1]
            rows = np.repeat(np.arange(i0, i1), np.diff(indptr[i0:i1 + 1]))
            g = cell_grp[rows]; m = g >= 0
            if m.any():
                np.add.at(PB, (g[m], idx[m]), dat[m])
            if i0 % (CHUNK * 10) == 0:
                print(f"  {i1:,}/{n_cells:,}", end="\r")
        print()

    np.savez_compressed(C.CACHE / "ibd_pseudobulk.npz",
                        counts=PB.astype(np.float32), n_cells=ncg.astype(float))
    (C.CACHE / "ibd_genes.txt").write_text("\n".join(genes))
    gdf = pd.DataFrame({"group": groups})
    gdf[["donor", "celltype"]] = gdf["group"].str.split("|", expand=True)   # "donor" col = sample_id
    gdf["n_cells"] = ncg
    gdf.to_csv(C.CACHE / "ibd_groups.csv", index=False)

    md = pd.DataFrame({"sample": sample, "disease": disease, "inflam": inflam, "donor": donor})[keep]
    dm = md.drop_duplicates("sample").reset_index(drop=True)
    dm.to_csv(C.CACHE / "ibd_sample_meta.csv", index=False)
    print(f"wrote ibd cache: {n_g} groups x {n_gene} genes, {dm.shape[0]} gut samples, "
          f"{dm['donor'].nunique()} donors")
    print("disease (per sample):", dm["disease"].value_counts().to_dict())
    print("inflammation (per sample):", dm["inflam"].value_counts().to_dict())


if __name__ == "__main__":
    main()
