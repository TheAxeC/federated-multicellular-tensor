"""#2 GO/NO-GO: does the leading MULTICELLULAR factor beat the BEST SINGLE cell type at predicting the
donor phenotype, with non-overlapping CIs? On blood/gut this is FALSE; we test kidney/lung/heart, where
cross-cell-type coordination is the biology.

Rigour (per the scout's spec): nested donor-stratified 5-fold CV (factor selection on TRAIN only, scored
on held-out donors), pooled out-of-fold AUC, donor-bootstrap 95% CIs on multi-AUC, best-single-AUC, and
the GAP. GO iff gap-CI lower bound > 0. Honest: the best single compartment is selected per fold on train
(a real strategy), not cherry-picked on test.

Usage: python3 multicellular_gonogo.py <prefix>     # kidney | lung | heart
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from core import config as C

HVG = 1500
MIN_CELLS = 20
MIN_CT = 4
K = 10
CONTROL = {"normal", "healthy", "control", "ctrl", "non-failing", "nf"}


def build_tensor(prefix):
    npz = np.load(C.CACHE / f"{prefix}_pseudobulk.npz")
    counts = npz["counts"].astype(np.float64); ncell = npz["n_cells"]
    g = pd.read_csv(C.CACHE / f"{prefix}_groups.csv")
    keep = ncell >= MIN_CELLS
    counts, g = counts[keep], g[keep].reset_index(drop=True)
    genes = np.array((C.CACHE / f"{prefix}_genes.txt").read_text().split("\n"))
    lib = counts.sum(1, keepdims=True); lib[lib == 0] = 1
    logcpm = np.log1p(counts / lib * 1e6)

    donors = sorted(g["donor"].unique()); cts = sorted(g["celltype"].unique())
    di = {d: i for i, d in enumerate(donors)}; ci = {c: i for i, c in enumerate(cts)}
    nD, nC, nGall = len(donors), len(cts), counts.shape[1]
    present = np.zeros((nD, nC), bool)
    for _, r in g.iterrows():
        present[di[r["donor"]], ci[r["celltype"]]] = True
    keepd = present.sum(1) >= MIN_CT
    # HVG by variance across kept group-profiles
    var = logcpm.var(0); hvg = np.argsort(-var)[:HVG]
    T = np.zeros((nD, nC, HVG))
    for gi, r in g.iterrows():
        T[di[r["donor"]], ci[r["celltype"]]] = logcpm[gi, hvg]
    # z-score each gene within each celltype across donors that HAVE that celltype
    for c in range(nC):
        rows = present[:, c]
        if rows.sum() < 3:
            continue
        mu = T[rows, c, :].mean(0); sd = T[rows, c, :].std(0); sd[sd == 0] = 1
        T[:, c, :] = (T[:, c, :] - mu) / sd
        T[~rows, c, :] = 0.0
    T = T[keepd]; donors = list(np.array(donors)[keepd])
    dis = g.drop_duplicates("donor").set_index("donor")["disease"].reindex(donors).astype(str)
    y = (~dis.str.lower().isin(CONTROL)).astype(int).to_numpy()
    return T, np.array(cts), genes[hvg], y, dis.to_numpy()


def best_factor_scores(Mtr, Mte, ytr):
    """PCA on train; pick factor best-associated with ytr (train); return sign-aligned test scores + train AUC."""
    mu = Mtr.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Mtr - mu, full_matrices=False)
    ktop = min(K, Vt.shape[0])
    str_ = (Mtr - mu) @ Vt[:ktop].T
    aucs = [roc_auc_score(ytr, str_[:, r]) for r in range(ktop)]
    r = int(np.argmax([max(a, 1 - a) for a in aucs]))
    sign = 1.0 if aucs[r] >= 0.5 else -1.0
    return sign * ((Mte - mu) @ Vt[r]), max(aucs[r], 1 - aucs[r])


def cv_oof(get_M, y, n_splits=5, seed=0):
    """get_M(train_idx,test_idx)->(Mtr,Mte) for ONE feature block. Returns pooled OOF test scores."""
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(np.zeros(len(y)), y):
        Mtr, Mte = get_M(tr, te)
        oof[te], _ = best_factor_scores(Mtr, Mte, y[tr])
    return oof


def run(prefix):
    T, cts, genes, y, dis = build_tensor(prefix)
    nD, nC, nG = T.shape
    print(f"\n===== {prefix}: D={nD} donors, C={nC} cell types, G={nG} genes; "
          f"cases={int(y.sum())}/{nD} =====")
    print("  disease labels:", pd.Series(dis).value_counts().to_dict())
    if y.sum() < 8 or (nD - y.sum()) < 8:
        print("  too few per class for a reliable test; reporting anyway.")

    M = T.reshape(nD, nC * nG)
    oof_multi = cv_oof(lambda tr, te: (M[tr], M[te]), y)
    # best single compartment: per fold, pick the celltype with best TRAIN auc, score its test donors
    oof_single = np.zeros(nD); chosen = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in skf.split(np.zeros(nD), y):
        best_c, best_a, best_sc = -1, -1, None
        for c in range(nC):
            sc, a = best_factor_scores(T[tr, c, :], T[te, c, :], y[tr])
            if a > best_a:
                best_a, best_c, best_sc = a, c, sc
        oof_single[te] = best_sc; chosen.append(cts[best_c])

    multi_auc = roc_auc_score(y, oof_multi)
    single_auc = roc_auc_score(y, oof_single)
    gap = multi_auc - single_auc

    rng = np.random.default_rng(0); B = 2000
    gm, gs, gg = [], [], []
    for _ in range(B):
        b = rng.integers(0, nD, nD)
        if len(np.unique(y[b])) < 2:
            continue
        am = roc_auc_score(y[b], oof_multi[b]); as_ = roc_auc_score(y[b], oof_single[b])
        gm.append(am); gs.append(as_); gg.append(am - as_)
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))

    # multicellularity of the leading label-associated factor (full data)
    Mc = M - M.mean(0); U, S, Vt = np.linalg.svd(Mc, full_matrices=False)
    sc_all = Mc @ Vt[:K].T
    rstar = int(np.argmax([max(roc_auc_score(y, sc_all[:, r]), 1 - roc_auc_score(y, sc_all[:, r])) for r in range(K)]))
    load = Vt[rstar].reshape(nC, nG); ctmass = np.linalg.norm(load, axis=1); ctmass = ctmass / ctmass.sum()
    n_eff = float(1 / np.sum(ctmass ** 2)); top_cts = cts[np.argsort(-ctmass)[:3]]

    print(f"  MULTICELLULAR  CV-AUC = {multi_auc:.3f}  95% CI {ci(gm)}")
    print(f"  BEST SINGLE CT CV-AUC = {single_auc:.3f}  95% CI {ci(gs)}  (chosen: {pd.Series(chosen).value_counts().to_dict()})")
    print(f"  GAP (multi-single)    = {gap:+.3f}  95% CI {ci(gg)}")
    print(f"  leading factor spans {n_eff:.1f} eff. cell types; top: {list(top_cts)}")
    go = ci(gg)[0] > 0
    print(f"  VERDICT: {'GO -- multicellularity WINS (gap CI excludes 0)' if go else 'NO-GO (gap CI includes 0)'}")

    with open(C.RESULTS / f"multicellular_gonogo_{prefix}.md", "w") as fh:
        fh.write(f"# #2 multicellularity-wins go/no-go: {prefix}\n\n")
        fh.write(f"D={nD} donors, C={nC} cell types, G={nG} HVG; cases={int(y.sum())}/{nD}. "
                 f"Disease: {pd.Series(dis).value_counts().to_dict()}\n\n")
        fh.write(f"- MULTICELLULAR CV-AUC **{multi_auc:.3f}** (95% CI {ci(gm)})\n")
        fh.write(f"- best SINGLE cell type CV-AUC {single_auc:.3f} (95% CI {ci(gs)}); "
                 f"chosen per fold: {pd.Series(chosen).value_counts().to_dict()}\n")
        fh.write(f"- **GAP {gap:+.3f}** (95% CI {ci(gg)}) -> "
                 f"{'**GO: multicellularity wins**' if go else 'NO-GO (CI includes 0)'}\n")
        fh.write(f"- leading factor spans {n_eff:.1f} effective cell types (top: {list(top_cts)})\n")
    return dict(prefix=prefix, multi=multi_auc, single=single_auc, gap=gap, gap_ci=ci(gg), n_eff=n_eff, go=go)


if __name__ == "__main__":
    print(run(sys.argv[1] if len(sys.argv) > 1 else "kidney"))
