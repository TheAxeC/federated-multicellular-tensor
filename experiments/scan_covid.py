"""COVID complementarity scan - the make-or-break for (B).

Does the coordinated multicellular factor beat the best single cell type for COVID SEVERITY (where
cell types carry mechanistically distinct signal: myeloid emergency-myelopoiesis || T lymphopenia/
exhaustion || B/plasmablast)? If multi >> best-single here (unlike lupus), this is the dataset/
phenotype for incomplete-celltype federation + COVERT-coupled.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from core import config as C
from core import tensor_build as TB
from experiments.scan_multicellular import best_factor_auc

TOPK = 6


def best_factor_corr(M, yord, k=TOPK):
    M = M - M.mean(0, keepdims=True)
    U, _, _ = np.linalg.svd(M, full_matrices=False)
    cs = [abs(spearmanr(U[:, r], yord).correlation) for r in range(min(k, U.shape[1]))]
    return float(np.nanmax(cs))


def main():
    d = TB.load_tensor(prefix="covid")
    T = d["T"]; nD, nC, nG = T.shape
    dm = pd.read_csv(C.CACHE / "covid_donor_meta.csv").set_index("donor").reindex(d["donors"])
    worst = dm["worst"].to_numpy().astype(str)
    sev = dm["sev_ord"].to_numpy()
    print(f"COVID tensor {T.shape} | {nC} cell types: {list(d['celltypes'])}")

    # binary phenotypes
    severe = np.isin(worst, ["Severe", "Critical", "Death"])
    nonsev = np.isin(worst, ["Asymptomatic", "Mild", "Moderate"])
    phenos = {
        "severity: severe/critical/death vs asym/mild/mod": (severe.astype(int), severe | nonsev),
        "COVID vs Healthy": (np.isin(worst, ["Asymptomatic", "Mild", "Moderate", "Severe", "Critical", "Death"]).astype(int),
                              np.isin(worst, ["Asymptomatic", "Mild", "Moderate", "Severe", "Critical", "Death", "Healthy"])),
        "sex (M vs F)": ((dm["sex"].to_numpy() == "male").astype(int), np.isin(dm["sex"].to_numpy(), ["male", "female"])),
    }
    rows = []
    for name, (ylab, mask) in phenos.items():
        idx = np.where(mask)[0]
        if ylab[idx].sum() < 5 or (1 - ylab[idx]).sum() < 5:
            print(f"{name:50s} skipped (n+={int(ylab[idx].sum())})"); continue
        singles = {c: best_factor_auc(T[idx][:, c, :], ylab[idx])[0] for c in range(nC)}
        bestc = max(singles, key=singles.get)
        multi, _ = best_factor_auc(T[idx].reshape(len(idx), nC * nG), ylab[idx])
        gap = multi - singles[bestc]
        rows.append((name, len(idx), multi, singles[bestc], d["celltypes"][bestc], gap))
        print(f"{name:50s} n={len(idx):3d} | multi={multi:.3f} best-single={singles[bestc]:.3f} "
              f"({d['celltypes'][bestc][:14]}) GAP={gap:+.3f}")

    # ordinal severity (Healthy..Death), Spearman
    om = np.isfinite(sev)
    idx = np.where(om)[0]
    singles = {c: best_factor_corr(T[idx][:, c, :], sev[idx]) for c in range(nC)}
    bestc = max(singles, key=singles.get)
    multi = best_factor_corr(T[idx].reshape(len(idx), nC * nG), sev[idx])
    print(f"\nseverity ORDINAL (Spearman) n={len(idx)}: multi |r|={multi:.3f}  "
          f"best-single |r|={singles[bestc]:.3f} ({d['celltypes'][bestc][:14]})  GAP={multi-singles[bestc]:+.3f}")

    with open(C.RESULTS / "scan_covid.md", "w") as fh:
        fh.write("# COVID multicellular complementarity scan (Stephenson atlas)\n\n")
        fh.write("| phenotype | n | multicellular | best single cell type | gap |\n|---|---|---|---|---|\n")
        for name, n, multi, bs, bc, gap in rows:
            fh.write(f"| {name} | {n} | {multi:.3f} | {bs:.3f} ({bc}) | **{gap:+.3f}** |\n")
        fh.write(f"| severity ordinal (Spearman |r|) | {len(idx)} | {multi:.3f} | "
                 f"{singles[bestc]:.3f} ({d['celltypes'][bestc]}) | - |\n\n")
        best_gap = max((r[5] for r in rows), default=-1)
        fh.write("## Verdict\n")
        fh.write(("- **Multicellular complementarity PRESENT** - the coordinated factor beats the best "
                  "single cell type for COVID severity. Proceed to incomplete-celltype federation + "
                  "COVERT-coupled here.\n") if best_gap > 0.04 else
                 ("- Complementarity weak/absent here too (max gap %.3f). COVID severity is also "
                  "single-celltype-saturated; do not force the multicellular claim.\n" % best_gap))
    print("wrote results/scan_covid.md")


if __name__ == "__main__":
    main()
