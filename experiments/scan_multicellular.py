"""Hunt for a genuinely MULTICELLULAR program: where the coordinated multi-celltype factor predicts
a phenotype better than ANY single cell type (cross-celltype complementarity). That is the regime
where the tensor method and cell-type-incomplete federation actually matter.

For each phenotype: best single-celltype top-factor AUC vs multicellular (donor-unfolding) top-factor
AUC. gap = multi - best_single. Also reports how multicellular the winning factor is (celltype
loading spread). A large positive gap on a well-powered, ideally disease-relevant phenotype is the
target for the incomplete-celltype + COVERT-coupled experiments.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from core import config as C
from core import tensor_build as TB

TOPK = 6


def best_factor_auc(M, ylab, k=TOPK):
    """Top-k PCA factors of donor x feature matrix M; return best |AUC| and the factor index."""
    M = M - M.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    aucs = [max(roc_auc_score(ylab, U[:, r]), 1 - roc_auc_score(ylab, U[:, r])) for r in range(min(k, U.shape[1]))]
    return float(np.max(aucs)), int(np.argmax(aucs))


def main():
    d = TB.load_tensor()
    T = d["T"]; nD, nC, nG = T.shape
    dm = pd.read_csv(C.CACHE / "donor_meta.csv").set_index("donor").reindex(d["donors"])
    age = dm["age"].str.extract(r"(\d+)").astype(float)[0].to_numpy()

    phenos = {}
    sle = TB.sle_label(d["disease"])
    phenos["SLE vs control"] = (sle, np.ones(nD, bool))
    s = dm["sex"].to_numpy()
    phenos["sex (M vs F)"] = ((s == "male").astype(int), np.isin(s, ["male", "female"]))
    anc = dm["ancestry"].to_numpy()
    m = np.isin(anc, ["Asian", "European American"])
    phenos["ancestry (Asian vs Euro)"] = ((anc == "Asian").astype(int), m)
    phenos["age (>median)"] = ((age > np.nanmedian(age)).astype(int), np.isfinite(age))
    # within-SLE activity (underpowered but disease-relevant)
    ds = dm["disease_state"].to_numpy()
    mflare = np.isin(ds, ["flare", "managed", "treated"])
    phenos["SLE activity (flare vs managed/treated)"] = ((ds == "flare").astype(int), mflare)

    rows = []
    for name, (ylab, mask) in phenos.items():
        idx = np.where(mask)[0]
        if len(np.unique(ylab[idx])) < 2 or ylab[idx].sum() < 5 or (1 - ylab[idx]).sum() < 5:
            print(f"{name:42s} skipped (n+={int(ylab[idx].sum())}, n-={int((1-ylab[idx]).sum())})")
            continue
        singles = {}
        for c in range(nC):
            singles[c], _ = best_factor_auc(T[idx][:, c, :], ylab[idx])
        bestc = max(singles, key=singles.get)
        multi, mf = best_factor_auc(T[idx].reshape(len(idx), nC * nG), ylab[idx])
        gap = multi - singles[bestc]
        # multicellularity of the winning multicellular factor
        Mc = T[idx].reshape(len(idx), nC * nG); Mc = Mc - Mc.mean(0)
        _, _, Vt = np.linalg.svd(Mc, full_matrices=False)
        load = Vt[mf].reshape(nC, nG); ctmass = np.linalg.norm(load, axis=1); ctmass /= ctmass.sum()
        n_eff_ct = float(1 / np.sum(ctmass ** 2))            # effective # cell types (participation ratio)
        rows.append(dict(pheno=name, n=len(idx), npos=int(ylab[idx].sum()), multi=multi,
                         best_single=singles[bestc], best_ct=d["celltypes"][bestc], gap=gap,
                         n_eff_ct=n_eff_ct))
        print(f"{name:42s} n={len(idx):3d} | multi={multi:.3f}  best-single={singles[bestc]:.3f} "
              f"({d['celltypes'][bestc][:18]})  GAP={gap:+.3f}  eff#CT={n_eff_ct:.1f}")

    df = pd.DataFrame(rows).sort_values("gap", ascending=False)
    df.to_csv(C.RESULTS / "scan_multicellular.csv", index=False)
    print("\nbest multicellular-advantage phenotype:", df.iloc[0]["pheno"] if len(df) else "none")
    print("wrote results/scan_multicellular.csv")


if __name__ == "__main__":
    main()
