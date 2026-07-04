"""Ablations for the manuscript: recovery vs rank K, vs number of sites S, + communication cost."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from core import config as C
from core import tensor_build as TB
from core.decompose import subspace_corr
from experiments.centralized import isg_enrichment


def fed_subspace(Xc, site, K):
    summ = []
    for s in np.unique(site):
        _, S, Vt = np.linalg.svd(Xc[site == s], full_matrices=False)
        summ.append(S[:K, None] * Vt[:K])
    _, _, Vf = np.linalg.svd(np.vstack(summ), full_matrices=False)
    return Vf[:K].T


def auc(y, s):
    a = roc_auc_score(y, s); return max(a, 1 - a)


def main():
    d = TB.load_tensor(prefix="lupus"); T = d["T"]; nD, nC, nG = T.shape; P = nC * nG
    X = T.reshape(nD, P); y = TB.sle_label(d["disease"]); gm = X.mean(0, keepdims=True); Xc = X - gm
    genes = d["genes"]

    def prog_auc(V, K):
        isg = [isg_enrichment(V[:, r].reshape(nC, nG), genes)[0] for r in range(V.shape[1])]
        p = int(np.nanargmax(isg)); return auc(y, Xc @ V[:, p]), float(np.nanmax(isg))

    # rank K ablation (IID 4 sites)
    site4 = np.zeros(nD, int)
    rng = np.random.default_rng(0)
    for lbl in (0, 1):
        idx = np.where(y == lbl)[0]; rng.shuffle(idx); site4[idx] = np.arange(len(idx)) % 4
    rowsK = []
    for K in (2, 5, 8, 10, 15, 20):
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False); Vc = Vt[:K].T
        Vf = fed_subspace(Xc, site4, K)
        a_c, _ = prog_auc(Vc, K); a_f, isg_f = prog_auc(Vf, K)
        rowsK.append(dict(K=K, sub=float(subspace_corr(Vc, Vf)), cen_auc=a_c, fed_auc=a_f, isg=isg_f))
        print(f"K={K:2d}: subcorr={rowsK[-1]['sub']:.3f} cen_auc={a_c:.3f} fed_auc={a_f:.3f} ISG={isg_f:.3f}")

    # number-of-sites ablation (K=10)
    K = 10; _, _, Vt = np.linalg.svd(Xc, full_matrices=False); Vc = Vt[:K].T
    rowsS = []
    for Ssites in (2, 4, 8, 16, 32):
        site = np.zeros(nD, int)
        for lbl in (0, 1):
            idx = np.where(y == lbl)[0]; rng.shuffle(idx); site[idx] = np.arange(len(idx)) % Ssites
        Vf = fed_subspace(Xc, site, K)
        a_f, _ = prog_auc(Vf, K)
        rowsS.append(dict(S=Ssites, sub=float(subspace_corr(Vc, Vf)), fed_auc=a_f,
                          min_per_site=int(np.min(np.bincount(site)))))
        print(f"S={Ssites:2d}: subcorr={rowsS[-1]['sub']:.3f} fed_auc={a_f:.3f} min/site={rowsS[-1]['min_per_site']}")

    # communication cost
    comm = {p: dict(floats_per_round=K * c * 1500, cells="~1e6")
            for p, c in [("lupus", 11), ("covid", 18), ("ibd", 9)]}
    with open(C.RESULTS / "ablation.md", "w") as fh:
        fh.write("# Ablations\n\n## Recovery vs rank K (lupus, IID 4 sites)\n\n")
        fh.write("| K | subspace corr | central AUC | federated AUC | ISG |\n|---|---|---|---|---|\n")
        for r in rowsK:
            fh.write(f"| {r['K']} | {r['sub']:.3f} | {r['cen_auc']:.3f} | {r['fed_auc']:.3f} | {r['isg']:.3f} |\n")
        fh.write("\n## Recovery vs number of sites S (lupus, K=10)\n\n| S | min donors/site | subspace corr | federated AUC |\n|---|---|---|---|\n")
        for r in rowsS:
            fh.write(f"| {r['S']} | {r['min_per_site']} | {r['sub']:.3f} | {r['fed_auc']:.3f} |\n")
        fh.write(f"\n## Communication per round (K={K})\n- lupus: {K}x11x1500 = {K*11*1500:,} floats/site/round\n")
        fh.write(f"- COVID: {K}x18x1500 = {K*18*1500:,}; IBD: {K}x9x1500 = {K*9*1500:,}\n")
        fh.write("- vs pooling: ~10^6 cells x genes per site (orders of magnitude larger).\n")
    print(json.dumps(dict(K=rowsK, S=rowsS), indent=0, default=float))
    print("wrote results/ablation.md")


if __name__ == "__main__":
    main()
