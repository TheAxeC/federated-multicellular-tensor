"""#1 head-to-head: cell-type-incomplete federation. Show the donor-gram coupling RECOVERS the full
multicellular program where the baselines a practitioner would actually try do NOT.

Setting: disjoint cell-type panels across sites (no site sees all cell types; no shared cell types =>
no feature-space overlap to align on). Methods, all reporting (phenotype AUC, subspace-corr to the
centralized full program):
  ORACLE        centralized PCA on all cell types pooled (upper bound; not federatable)
  OURS          donor-gram coupling: U = eig(sum_s G_s), V_s = X_s^T U  (exact by construction)
  FUSE          per-site PCA + donor-score fusion: each site PCAs its OWN panel -> local scores U_s;
                stack [U_0..U_{S-1}] over the shared donors, PCA -> fused scores; reconstruct loadings.
                This is the natural "align via shared samples" baseline. It can still CLASSIFY (disease
                is pan-cell-type) but does NOT recover the centralized program (subspace corr drops).
  INTERSECT     PCA on cell types common to ALL sites -> undefined under disjoint panels (the motivation)
  SINGLE        best single site from its own panel (lower bound)

Claim under test: OURS matches the ORACLE program (subspace corr ~1) while FUSE/SINGLE do not -- the
capability gap is shown, not asserted.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from core import config as C
from core import tensor_build as TB
from core.decompose import subspace_corr
from experiments.centralized import isg_enrichment

K = 10


def disjoint_panels(nC, n_sites, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(nC)
    return [list(np.sort(perm[s::n_sites])) for s in range(n_sites)]


def best_auc(y, li, scores):
    return max(max(roc_auc_score(y[li], scores[li, r]), 1 - roc_auc_score(y[li], scores[li, r]))
               for r in range(scores.shape[1]))


def cols_for(panel, nG):
    return np.concatenate([np.arange(c * nG, (c + 1) * nG) for c in panel]) if panel else np.array([], int)


def run(prefix, label_fn, n_sites=4):
    d = TB.load_tensor(prefix=prefix)
    T = d["T"]; nD, nC, nG = T.shape; P = nC * nG
    X = T.reshape(nD, P); gmean = X.mean(0, keepdims=True); Xc = X - gmean
    y, li = label_fn(d)

    # ORACLE centralized program
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False); Vcen = Vt[:K].T
    oracle_auc = best_auc(y, li, Xc @ Vcen)

    panels = disjoint_panels(nC, n_sites)
    site_cols = [cols_for(p, nG) for p in panels]
    maxp = max(len(p) for p in panels)

    # OURS: donor-gram coupling
    G = np.zeros((nD, nD))
    for cols in site_cols:
        Xs = Xc[:, cols]; G += Xs @ Xs.T
    w, U = np.linalg.eigh(G); U = U[:, ::-1][:, :K]
    Vg = np.zeros((P, K))
    for cols in site_cols:
        Vg[cols] = Xc[:, cols].T @ U
    ours_auc = best_auc(y, li, Xc @ Vg); ours_sub = subspace_corr(Vcen, Vg)

    # FUSE: per-site PCA -> local scores -> fuse over shared donors -> reconstruct full loadings
    Us = []
    for cols in site_cols:
        u, s, vt = np.linalg.svd(Xc[:, cols], full_matrices=False)
        Us.append(u[:, :K] * s[:K])                       # site's donor scores (scaled)
    stack = np.hstack(Us)                                 # n x (K*S), aligned by shared donors
    uf, sf, vtf = np.linalg.svd(stack - stack.mean(0), full_matrices=False)
    Uf = uf[:, :K]
    Vf = np.zeros((P, K))
    for cols in site_cols:
        Vf[cols] = Xc[:, cols].T @ Uf                     # reconstruct loadings from fused scores
    fuse_auc = best_auc(y, li, Xc @ Vf); fuse_sub = subspace_corr(Vcen, Vf)

    # INTERSECT: cell types common to all sites
    common = set(panels[0])
    for p in panels[1:]:
        common &= set(p)
    intersect = "undefined (no shared cell types under disjoint panels)" if not common else "n/a"

    # SINGLE best site
    single = 0.0
    for cols in site_cols:
        _, _, vts = np.linalg.svd(Xc[:, cols], full_matrices=False)
        single = max(single, best_auc(y, li, Xc[:, cols] @ vts[:K].T))

    print(f"\n=== {prefix}: {n_sites} sites, disjoint panels (<= {maxp}/{nC} cell types each) ===")
    print(f"  {'method':<34}{'phenotype AUC':>14}{'subspace-corr':>15}")
    print(f"  {'ORACLE (centralized, all CT)':<34}{oracle_auc:>14.3f}{1.000:>15.3f}")
    print(f"  {'OURS (donor-gram coupling)':<34}{ours_auc:>14.3f}{ours_sub:>15.3f}")
    print(f"  {'FUSE (per-site PCA + score fuse)':<34}{fuse_auc:>14.3f}{fuse_sub:>15.3f}")
    print(f"  {'SINGLE (best single site)':<34}{single:>14.3f}{'--':>15}")
    print(f"  INTERSECT baseline: {intersect}")
    return dict(prefix=prefix, oracle=oracle_auc, ours=(ours_auc, ours_sub),
                fuse=(fuse_auc, fuse_sub), single=single)


def covid_label(d):
    dm = pd.read_csv(C.CACHE / "covid_donor_meta.csv").set_index("donor").reindex(d["donors"])
    w = dm["worst"].to_numpy().astype(str)
    y = np.isin(w, ["Severe", "Critical", "Death"]).astype(int)
    return y, np.where(np.isin(w, ["Severe", "Critical", "Death", "Asymptomatic", "Mild", "Moderate"]))[0]


if __name__ == "__main__":
    run("lupus", lambda d: (TB.sle_label(d["disease"]), np.arange(len(d["donors"]))))
    run("covid", covid_label)
