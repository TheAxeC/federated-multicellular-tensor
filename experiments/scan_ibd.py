"""IBDverse complementarity scan - the decisive go/no-go for the strong paper.

Does the coordinated multicellular (compartment) program beat the BEST single compartment for Crohn's
inflammation? Gut inflammation engages epithelium + stroma + immune jointly, so unlike blood PBMC
(monocyte-dominated) this is where multicellularity SHOULD win. A clear positive gap here means the
working cell-type-incomplete federated recovery has real payoff = strong contribution.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from core import config as C
from core import tensor_build as TB
from experiments.scan_multicellular import best_factor_auc


def main():
    d = TB.load_tensor(prefix="ibd")
    T = d["T"]; nD, nC, nG = T.shape
    dm = pd.read_csv(C.CACHE / "ibd_sample_meta.csv").set_index("sample").reindex(d["donors"])
    disease = dm["disease"].to_numpy().astype(str)
    inflam = dm["inflam"].to_numpy().astype(str)
    print(f"IBD tensor {T.shape} | {nC} compartments: {list(d['celltypes'])}")
    print(f"samples retained: {nD} | disease {pd.Series(disease).value_counts().to_dict()} | "
          f"inflam {pd.Series(inflam).value_counts().to_dict()}")

    phenos = {
        "inflammation (inflamed vs uninflamed)": ((inflam == "inflamed").astype(int),
                                                  np.isin(inflam, ["inflamed", "uninflamed"])),
        "Crohn vs normal": ((np.char.lower(disease) != "normal").astype(int),
                             np.array([x != "nan" for x in disease])),
    }
    rows = []
    for name, (y, mask) in phenos.items():
        idx = np.where(mask)[0]
        if y[idx].sum() < 5 or (1 - y[idx]).sum() < 5:
            print(f"{name:42s} skipped (n+={int(y[idx].sum())})"); continue
        singles = {c: best_factor_auc(T[idx][:, c, :], y[idx])[0] for c in range(nC)}
        bestc = max(singles, key=singles.get)
        multi, _ = best_factor_auc(T[idx].reshape(len(idx), nC * nG), y[idx])
        gap = multi - singles[bestc]
        rows.append((name, len(idx), int(y[idx].sum()), multi, singles[bestc], d["celltypes"][bestc], gap))
        print(f"{name:42s} n={len(idx):3d} | multi={multi:.3f}  best-single={singles[bestc]:.3f} "
              f"({d['celltypes'][bestc]})  GAP={gap:+.3f}")
        # show top-3 single compartments to see how distributed the signal is
        top = sorted(singles.items(), key=lambda kv: -kv[1])[:3]
        print("     top compartments:", [(d['celltypes'][c], round(a, 3)) for c, a in top])

    with open(C.RESULTS / "scan_ibd.md", "w") as fh:
        fh.write("# IBDverse multicellular complementarity scan (Crohn's gut)\n\n")
        fh.write("| phenotype | n | n+ | multicellular | best single compartment | gap |\n|---|---|---|---|---|---|\n")
        for name, n, npos, multi, bs, bc, gap in rows:
            fh.write(f"| {name} | {n} | {npos} | {multi:.3f} | {bs:.3f} ({bc}) | **{gap:+.3f}** |\n")
        best_gap = max((r[6] for r in rows), default=-1)
        fh.write("\n## Verdict\n")
        fh.write(("- **Multicellular complementarity PRESENT** (gap > 0.04): the coordinated program "
                  "beats the best single compartment in Crohn's gut. The working incomplete-celltype "
                  "federated recovery now has real payoff -> proceed to the strong contribution.\n")
                 if best_gap > 0.04 else
                 ("- Complementarity weak/absent here too (max gap %.3f). If even multi-compartment gut "
                  "inflammation is single-compartment-saturated, the multicellular thesis is not "
                  "supported by available data; bank the modest result.\n" % best_gap))
    print(f"\nbest gap = {max((r[6] for r in rows), default=float('nan')):+.3f} -> wrote results/scan_ibd.md")


if __name__ == "__main__":
    main()
