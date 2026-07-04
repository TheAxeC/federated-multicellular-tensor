"""Robustness of the #2 go/no-go to the CV split: rerun the full nested-CV multi-vs-best-single gap
across many CV seeds. A real win has gap>0 across (nearly) all seeds, not just seed 0.

Usage: python3 robustness_check.py <prefix>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from experiments.multicellular_gonogo import build_tensor, best_factor_scores, K


def gap_for_seed(T, y, seed):
    nD, nC, nG = T.shape
    M = T.reshape(nD, nC * nG)
    oof_multi = np.zeros(nD); oof_single = np.zeros(nD)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in skf.split(np.zeros(nD), y):
        oof_multi[te], _ = best_factor_scores(M[tr], M[te], y[tr])
        best_a, best_sc = -1, None
        for c in range(nC):
            sc, a = best_factor_scores(T[tr, c, :], T[te, c, :], y[tr])
            if a > best_a:
                best_a, best_sc = a, sc
        oof_single[te] = best_sc
    return roc_auc_score(y, oof_multi), roc_auc_score(y, oof_single)


def main(prefix):
    T, cts, genes, y, dis = build_tensor(prefix)
    gaps, multis, singles = [], [], []
    for s in range(10):
        m, sg = gap_for_seed(T, y, s)
        gaps.append(m - sg); multis.append(m); singles.append(sg)
    gaps = np.array(gaps)
    print(f"\n=== {prefix} robustness over 10 CV seeds (D={T.shape[0]}, cases={int(y.sum())}) ===")
    print(f"  multi  AUC: {np.mean(multis):.3f} +/- {np.std(multis):.3f}")
    print(f"  single AUC: {np.mean(singles):.3f} +/- {np.std(singles):.3f}")
    print(f"  GAP: mean {gaps.mean():+.3f}  min {gaps.min():+.3f}  max {gaps.max():+.3f}  "
          f"| seeds with gap>0: {int((gaps > 0).sum())}/10")
    print(f"  VERDICT: {'ROBUST GO' if (gaps > 0).sum() >= 9 and gaps.mean() > 0.01 else 'FRAGILE / NO-GO'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lung")
