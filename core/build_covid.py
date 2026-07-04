"""Stream the Stephenson COVID .h5ad -> donor x celltype x gene pseudobulk (mirrors build_pseudobulk).

donor = donor_id (120), celltype = initial_clustering (18 broad types), restricted to Resample=Initial
(one sample/donor; no longitudinal mixing). Writes covid_pseudobulk.npz / covid_genes.txt /
covid_groups.csv, plus covid_donor_meta.csv (severity + Site for the federation split). Severity =
Worst_Clinical_Status (donor-level, graded).
"""
import h5py
import numpy as np
import pandas as pd
from core import config as C
from core.build_pseudobulk import read_obs_col, gene_names

CHUNK = 50_000
SEV_ORD = {"Healthy": 0, "Asymptomatic": 1, "Mild": 2, "Moderate": 3, "Severe": 4,
           "Critical": 5, "Death": 6}              # 'Critical ' trailing-space handled by strip


def main():
    if (C.CACHE / "covid_pseudobulk.npz").exists():
        print("[cache] covid_pseudobulk.npz present; skipping the atlas rebuild")
        return
    with h5py.File(C.DATA / "covid.h5ad", "r") as f:
        obs, var = f["obs"], f["var"]
        donor = read_obs_col(obs, "donor_id").astype(str)
        ctype = read_obs_col(obs, "initial_clustering").astype(str)
        resample = read_obs_col(obs, "Resample").astype(str)
        worst = np.char.strip(read_obs_col(obs, "Worst_Clinical_Status").astype(str))
        site = read_obs_col(obs, "Site").astype(str)
        sex = read_obs_col(obs, "sex").astype(str)
        genes = gene_names(var).astype(str)
        n_cells, n_gene = len(donor), len(genes)

        keep = (resample == "Initial") & (ctype != "nan") & (donor != "nan")
        print(f"cells={n_cells:,} genes={n_gene:,} | initial cells kept: {keep.sum():,} | "
              f"donors={len(set(donor[keep]))} celltypes={len(set(ctype[keep]))}")

        groups = pd.Index(sorted({f"{d}|{c}" for d, c in zip(donor[keep], ctype[keep])}))
        gmap = {g: i for i, g in enumerate(groups)}
        cell_grp = np.full(n_cells, -1, dtype=np.int64)
        for i in np.where(keep)[0]:
            cell_grp[i] = gmap[f"{donor[i]}|{ctype[i]}"]
        n_g = len(groups)
        PB = np.zeros((n_g, n_gene)); ncg = np.zeros(n_g, dtype=np.int64)
        np.add.at(ncg, cell_grp[cell_grp >= 0], 1)

        Xpath = "raw/X" if "raw" in f and "X" in f["raw"] else "X"
        X = f[Xpath]; data, indices, indptr = X["data"], X["indices"], X["indptr"]
        assert indptr.shape[0] - 1 == n_cells, "CSR rows != n_cells"
        print(f"streaming {Xpath} ...")
        for i0 in range(0, n_cells, CHUNK):
            i1 = min(i0 + CHUNK, n_cells)
            p0, p1 = int(indptr[i0]), int(indptr[i1])
            dat = data[p0:p1].astype(np.float64); idx = indices[p0:p1]
            rows = np.repeat(np.arange(i0, i1), np.diff(indptr[i0:i1 + 1]))
            g = cell_grp[rows]; m = g >= 0
            if m.any():
                np.add.at(PB, (g[m], idx[m]), dat[m])
            print(f"  {i1:,}/{n_cells:,}", end="\r")
        print()

    np.savez_compressed(C.CACHE / "covid_pseudobulk.npz",
                        counts=PB.astype(np.float32), n_cells=ncg.astype(float))
    (C.CACHE / "covid_genes.txt").write_text("\n".join(genes))
    gdf = pd.DataFrame({"group": groups})
    gdf[["donor", "celltype"]] = gdf["group"].str.split("|", expand=True)
    gdf["n_cells"] = ncg
    gdf.to_csv(C.CACHE / "covid_groups.csv", index=False)

    md = pd.DataFrame({"donor": donor, "worst": worst, "site": site, "sex": sex})[keep]
    dm = md.drop_duplicates("donor").reset_index(drop=True)
    dm["sev_ord"] = dm["worst"].map(SEV_ORD)
    dm.to_csv(C.CACHE / "covid_donor_meta.csv", index=False)
    print(f"wrote covid cache: {n_g} groups x {n_gene} genes, {dm.shape[0]} donors")
    print("severity (Worst_Clinical_Status) per donor:")
    print(dm["worst"].value_counts().to_string())
    print("site per donor:", dm["site"].value_counts().to_dict())


if __name__ == "__main__":
    main()
