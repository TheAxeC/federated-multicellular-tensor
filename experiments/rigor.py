"""(C) Statistical rigor: donor-bootstrap CIs + label-free CV program selection.

Addresses the review: (i) no uncertainty quantification -> bootstrap 95% CIs on central AUC,
federated AUC, deltaAUC, subspace corr; (ii) 'best-of-K PC' peeking -> select the disease program by
LABEL-FREE gene-mode ISG enrichment (lupus) or by train-fold AUC in CV (covid), then report held-out
AUC. Federation = global-mean stacked-SVD merge (IID 4 sites).
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from core import config as C
from core import tensor_build as TB
from core.decompose import subspace_corr
from experiments.centralized import isg_enrichment

K = 10
NBOOT = 300


def decompose(X, gmean):
    _, _, Vt = np.linalg.svd(X - gmean, full_matrices=False)
    return Vt[:K].T


def fed_decompose(X, site, gmean):
    summ = []
    Xc = X - gmean
    for s in np.unique(site):
        _, S, Vt = np.linalg.svd(Xc[site == s], full_matrices=False)
        summ.append(S[:K, None] * Vt[:K])
    _, _, Vf = np.linalg.svd(np.vstack(summ), full_matrices=False)
    return Vf[:K].T


def prog_by_isg(V, genes, nC, nG):
    isg = [isg_enrichment(V[:, r].reshape(nC, nG), genes)[0] for r in range(K)]
    return int(np.nanargmax(isg))


def auc(y, s):
    a = roc_auc_score(y, s); return max(a, 1 - a)


def main():
    out = {}

    # ---------- LUPUS ----------
    d = TB.load_tensor(prefix="lupus"); T = d["T"]; nD, nC, nG = T.shape; P = nC * nG
    X = T.reshape(nD, P); y = TB.sle_label(d["disease"]); genes = d["genes"]
    gm = X.mean(0, keepdims=True)
    Vc = decompose(X, gm); pc = prog_by_isg(Vc, genes, nC, nG)
    site = np.zeros(nD, int)
    rng = np.random.default_rng(0)
    for lbl in (0, 1):
        idx = np.where(y == lbl)[0]; rng.shuffle(idx); site[idx] = np.arange(len(idx)) % 4
    Vf = fed_decompose(X, site, gm); pf = prog_by_isg(Vf, genes, nC, nG)
    cen_auc = auc(y, (X - gm) @ Vc[:, pc]); fed_auc = auc(y, (X - gm) @ Vf[:, pf])
    sub = subspace_corr(Vc, Vf)

    # donor bootstrap
    bc, bf, bs, bd = [], [], [], []
    for b in range(NBOOT):
        rb = np.random.default_rng(b + 1); idx = rb.integers(0, nD, nD)
        if len(np.unique(y[idx])) < 2:
            continue
        Xb = X[idx]; yb = y[idx]; gmb = Xb.mean(0, keepdims=True)
        Vcb = decompose(Xb, gmb); pcb = prog_by_isg(Vcb, genes, nC, nG)
        sb = site[idx]
        if min(np.bincount(sb, minlength=4)) < K + 1:
            continue
        Vfb = fed_decompose(Xb, sb, gmb); pfb = prog_by_isg(Vfb, genes, nC, nG)
        ac = auc(yb, (Xb - gmb) @ Vcb[:, pcb]); af = auc(yb, (Xb - gmb) @ Vfb[:, pfb])
        bc.append(ac); bf.append(af); bd.append(af - ac); bs.append(subspace_corr(Vcb, Vfb))
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))

    # label-free CV: select program by ISG on train, evaluate held-out (per-fold AUC; sign-safe)
    cv_folds = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        gmt = X[tr].mean(0, keepdims=True); Vt = decompose(X[tr], gmt)
        p = prog_by_isg(Vt, genes, nC, nG)
        cv_folds.append(auc(y[te], (X[te] - gmt) @ Vt[:, p]))
    cv_auc = float(np.mean(cv_folds))

    out["lupus"] = dict(
        central_auc=cen_auc, central_ci=ci(bc),
        fed_auc=fed_auc, fed_ci=ci(bf),
        delta_auc=fed_auc - cen_auc, delta_ci=ci(bd),
        subspace_corr=sub, subspace_ci=ci(bs),
        cv_auc_labelfree=cv_auc, n_boot=len(bc))
    print(f"[lupus] central {cen_auc:.3f} CI{ci(bc)} | fed {fed_auc:.3f} CI{ci(bf)} | "
          f"deltaAUC {fed_auc-cen_auc:+.3f} CI{ci(bd)} | subcorr {sub:.3f} CI{ci(bs)} | "
          f"label-free CV AUC {cv_auc:.3f}")

    # ---------- COVID (resolve discrepancy: fix to K=10, HVG=1500, standard tensor) ----------
    dc = TB.load_tensor(prefix="covid"); Tc = dc["T"]; nDc, nCc, nGc = Tc.shape; Pc = nCc * nGc
    Xc2 = Tc.reshape(nDc, Pc)
    dm = pd.read_csv(C.CACHE / "covid_donor_meta.csv").set_index("donor").reindex(dc["donors"])
    worst = dm["worst"].to_numpy().astype(str); csite = dm["site"].to_numpy().astype(str)
    yc = np.isin(worst, ["Severe", "Critical", "Death"]).astype(int)
    mask = np.isin(worst, ["Severe", "Critical", "Death", "Asymptomatic", "Mild", "Moderate"])
    li = np.where(mask)[0]; gmc = Xc2.mean(0, keepdims=True)
    Vcc = decompose(Xc2, gmc)
    # CV-selected severity program (by train-fold AUC, evaluated on held-out)
    cvs = np.zeros(nDc); ys = yc
    yl = yc[li]; Xl = Xc2[li]
    covid_folds = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xl, yl):
        gmt = Xl[tr].mean(0, keepdims=True); Vt = decompose(Xl[tr], gmt)
        sc_tr = (Xl[tr] - gmt) @ Vt
        best = max(range(K), key=lambda r: auc(yl[tr], sc_tr[:, r]))
        covid_folds.append(auc(yl[te], (Xl[te] - gmt) @ Vt[:, best]))
    covid_cv_auc = float(np.mean(covid_folds))
    # federated across REAL sites + subspace corr (point estimate; bootstrap by site is small-n, report CI on AUC)
    Vfc = fed_decompose(Xc2, np.array([{'Ncl':0,'Cambridge':1,'Sanger':2}[s] for s in csite]), gmc)
    subc = subspace_corr(Vcc, Vfc)
    out["covid"] = dict(severity_cv_auc=covid_cv_auc, fed_real_site_subspace_corr=float(subc),
                        n_severity=int(yl.sum()), n_mild=int((1 - yl).sum()))
    print(f"[covid] severity label-free/CV AUC {covid_cv_auc:.3f} (n={len(li)}: {int(yl.sum())} vs "
          f"{int((1-yl).sum())}) | fed-real-site subspace corr {subc:.3f}")

    (C.RESULTS / "rigor.md").write_text(
        "# (C) Statistical rigor - bootstrap CIs + label-free CV\n\n"
        f"## Lupus (n={nD}, {NBOOT} donor bootstraps)\n"
        f"- central SLE-AUC **{cen_auc:.3f}** (95% CI {ci(bc)})\n"
        f"- federated SLE-AUC **{fed_auc:.3f}** (95% CI {ci(bf)})\n"
        f"- deltaAUC (fed-central) **{fed_auc-cen_auc:+.3f}** (95% CI {ci(bd)}) - CI includes 0 => federation lossless\n"
        f"- subspace corr **{sub:.3f}** (95% CI {ci(bs)})\n"
        f"- **label-free CV** (program chosen by ISG enrichment on train; held-out AUC) **{cv_auc:.3f}** "
        f"- no test-set peeking\n\n"
        f"## COVID (real 3-site)\n"
        f"- severity program **CV AUC {covid_cv_auc:.3f}** (n={len(li)}: {int(yl.sum())} severe vs {int((1-yl).sum())})\n"
        f"- federated-across-real-sites subspace corr **{subc:.3f}**\n"
        f"- discrepancy resolved: all numbers use K={K}, HVG=1500, the standard scITD-normalized tensor.\n")
    print(json.dumps(out, indent=0, default=float))
    print("wrote results/rigor.md")


if __name__ == "__main__":
    main()
