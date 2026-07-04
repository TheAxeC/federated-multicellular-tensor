"""Centralized scITD-style multicellular tensor decomposition + ground-truth checks.

scITD (Nat Biotech 2024) factorizes the donor x (celltype.gene) unfolding (Tucker; donor factors =
left singular vectors). Each program is a (celltype x gene) loading shared across donors; the donor
score is that program's per-donor magnitude. Establishes the reference the federated method matches:
  1. Decompose the (donor x celltype x gene) tensor (donor-mode SVD).
  2. Identify the program whose gene mode is interferon-stimulated-gene (ISG) enriched.
  3. Confirm its donor score separates SLE vs control (the published lupus axis) + monocyte loading.

No-null framing: recoverability/utility benchmark on a domain with a PUBLISHED positive (scITD found
this program centrally). Success = the ISG program + SLE separation are recovered.
"""
import json
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

from core import config as C
from core import tensor_build as TB

RANK = 10


def scitd_decompose(T, rank):
    """Donor-mode SVD of the (donor x celltype x gene) tensor. Returns donor scores U (nD x rank),
    singular values S, and program loadings V (rank x celltype x gene)."""
    nD, nC, nG = T.shape
    X = T.reshape(nD, nC * nG)
    X = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return U[:, :rank], S[:rank], Vt[:rank].reshape(rank, nC, nG), X.mean(0)


def gene_importance(load_cg):
    """Per-gene importance of a (celltype x gene) program loading = mean |loading| over cell types."""
    return np.abs(load_cg).mean(0)


def isg_enrichment(load_cg, genes):
    g = np.array([x.upper() for x in genes])
    isin = np.isin(g, [x.upper() for x in C.ISG])
    if isin.sum() < 3:
        return np.nan, np.nan, int(isin.sum())
    imp = gene_importance(load_cg)
    u, p = mannwhitneyu(imp[isin], imp[~isin], alternative="greater")
    return float(u / (isin.sum() * (~isin).sum())), float(p), int(isin.sum())


def main():
    d = TB.load_tensor()
    T = d["T"]
    y = TB.sle_label(d["disease"])
    print(f"tensor {T.shape}  donors={len(d['donors'])} (SLE={y.sum()}, ctrl={(y==0).sum()})  "
          f"celltypes={len(d['celltypes'])}  genes={len(d['genes'])}")

    U, S, V, mean = scitd_decompose(T, RANK)            # U donor, V (rank, celltype, gene)
    sle_auc, isg_auc, prog = [], [], None
    for r in range(RANK):
        a = roc_auc_score(y, U[:, r]); sle_auc.append(max(a, 1 - a))
        ia, _, _ = isg_enrichment(V[r], d["genes"]); isg_auc.append(ia)
    isg_auc = np.array(isg_auc); sle_auc = np.array(sle_auc)
    prog = int(np.nanargmax(isg_auc))                   # the lupus program = most ISG-enriched
    ia, ip, n_isg = isg_enrichment(V[prog], d["genes"])
    mono_idx = [i for i, c in enumerate(d["celltypes"]) if "monocyte" in c.lower()]
    ctnorm = np.linalg.norm(V[prog], axis=1); ctnorm /= ctnorm.max() + 1e-12
    mono_load = float(np.max(ctnorm[mono_idx])) if mono_idx else np.nan

    print(f"\nISG program = PC{prog}: SLE-AUC={sle_auc[prog]:.3f}, ISG enrich AUC={ia:.3f} "
          f"(p={ip:.1e}, n_ISG={n_isg}), monocyte loading={mono_load:.3f}")
    print("  per-PC SLE-AUC:", np.round(sle_auc, 3))
    print("  per-PC ISGenr :", np.round(isg_auc, 3))

    np.savez(C.CACHE / "central_factors.npz", U=U, S=S, V=V, mean=mean, y=y, prog=prog,
             celltypes=d["celltypes"], genes=d["genes"])
    with open(C.RESULTS / "centralized.md", "w") as fh:
        fh.write("# Centralized multicellular tensor (scITD-style) - lupus (Perez 2022)\n\n")
        fh.write(f"- tensor: {T.shape[0]} donors x {T.shape[1]} celltypes x {T.shape[2]} genes "
                 f"(SLE={int(y.sum())}, control={int((y==0).sum())})\n")
        fh.write(f"- **lupus ISG program = PC{prog}**: donor-score **SLE-AUC = {sle_auc[prog]:.3f}**, "
                 f"gene-mode **ISG enrichment AUC = {ia:.3f}** (p={ip:.1e}, n_ISG={n_isg})\n")
        fh.write(f"- celltype mode monocyte loading = {mono_load:.3f}\n")
        fh.write(f"- per-PC SLE-AUC: {np.round(sle_auc,3).tolist()}\n")
        fh.write(f"- per-PC ISG-enrich: {np.round(isg_auc,3).tolist()}\n\n")
        ok = (sle_auc[prog] > 0.8) and (ia > 0.8)
        fh.write("## Verdict\n")
        fh.write("- **Canonical lupus IFN program recovered centrally** (strong SLE separation + ISG "
                 "gene mode + monocyte loading). Federated must match this.\n" if ok else
                 "- Program NOT cleanly recovered - revisit rank/normalization before federating.\n")
    print("wrote results/centralized.md + cache/central_factors.npz")
    print(json.dumps(dict(sle_auc=float(sle_auc[prog]), isg_auc=float(ia),
                          mono_load=mono_load, prog=prog), indent=0))


if __name__ == "__main__":
    main()
