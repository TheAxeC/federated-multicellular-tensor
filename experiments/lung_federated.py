"""Complete the lung case study: on the ILD lung atlas (where multicellularity WINS, see
multicellular_gonogo), show the paper's core method works -- (a) federated recovery is faithful, and
(b) the cell-type-incomplete donor-gram coupling recovers the multicellular program that the naive
per-site-PCA fusion baseline LOSES. The exactness advantage should be LARGER here than on lupus,
because the program is genuinely distributed across cell types (the #1+#2 link).
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from experiments.multicellular_gonogo import build_tensor
from core.decompose import subspace_corr

K = 10


def best_auc(y, S):
    return max(max(roc_auc_score(y, S[:, r]), 1 - roc_auc_score(y, S[:, r])) for r in range(S.shape[1]))


def main():
    T, cts, genes, y, dis = build_tensor("lung")
    nD, nC, nG = T.shape; P = nC * nG
    X = T.reshape(nD, P); Xc = X - X.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False); Vcen = Vt[:K].T
    cen_auc = best_auc(y, Xc @ Vcen)
    print(f"=== lung ILD (D={nD}, C={nC}): centralized multicellular AUC {cen_auc:.3f} ===")

    # (a) complete-panel federation across 4 donor-disjoint sites, global-mean stacked SVD
    rng = np.random.default_rng(0); site = np.zeros(nD, int)
    for v in (0, 1):
        idx = np.where(y == v)[0]; rng.shuffle(idx); site[idx] = np.arange(len(idx)) % 4
    summ = []
    for s in np.unique(site):
        _, S, Vts = np.linalg.svd(Xc[site == s], full_matrices=False)
        summ.append(S[:K, None] * Vts[:K])
    _, _, Vtf = np.linalg.svd(np.vstack(summ), full_matrices=False); Vfed = Vtf[:K].T
    print(f"  (a) federated (4 sites): AUC {best_auc(y, Xc @ Vfed):.3f}, subspace corr {subspace_corr(Vcen, Vfed):.3f}")

    # (b) cell-type-incomplete: disjoint panels over the 33 cell types; donor-gram vs FUSE
    perm = np.random.default_rng(0).permutation(nC)
    panels = [list(np.sort(perm[s::4])) for s in range(4)]
    site_cols = [np.concatenate([np.arange(c * nG, (c + 1) * nG) for c in p]) if p else np.array([], int)
                 for p in panels]
    # OURS: donor-gram
    G = np.zeros((nD, nD))
    for cols in site_cols:
        G += Xc[:, cols] @ Xc[:, cols].T
    w, U = np.linalg.eigh(G); U = U[:, ::-1][:, :K]
    Vg = np.zeros((P, K))
    for cols in site_cols:
        Vg[cols] = Xc[:, cols].T @ U
    # FUSE: per-site PCA -> fuse over donors
    Us = []
    for cols in site_cols:
        u, s, vt = np.linalg.svd(Xc[:, cols], full_matrices=False); Us.append(u[:, :K] * s[:K])
    stk = np.hstack(Us); uf, sf, vtf = np.linalg.svd(stk - stk.mean(0), full_matrices=False); Uf = uf[:, :K]
    Vf = np.zeros((P, K))
    for cols in site_cols:
        Vf[cols] = Xc[:, cols].T @ Uf
    print(f"  (b) incomplete-panel (disjoint {max(len(p) for p in panels)}/{nC} CT per site):")
    print(f"      OURS donor-gram : subspace corr {subspace_corr(Vcen, Vg):.3f}, multicellular AUC {best_auc(y, Xc @ Vg):.3f}")
    print(f"      FUSE  per-site  : subspace corr {subspace_corr(Vcen, Vf):.3f}, multicellular AUC {best_auc(y, Xc @ Vf):.3f}")


if __name__ == "__main__":
    main()
