"""Federated DP multicellular tensor decomposition via the NOISY POWER METHOD (Hardt-Price 2014).

The fair DP attempt (vs the earlier strawman Analyze-Gauss). Targets the top-k subspace directly and
tolerates noise through the dominant eigengap - the right tool for strong low-rank signal.

  - Donors clipped to unit norm (per-donor L2 sensitivity = 1; standard DP-PCA).
  - Federated: each iteration the server forms the aggregate G = sum_s X_s^T (X_s Q) over disjoint
    sites (parallel composition: each donor influences one site), adds Gaussian noise once, QR.
  - zCDP accounting (Bun-Steinke): total rho from (eps, delta); split over L iterations; per-iter
    Gaussian mechanism sigma = Delta / sqrt(2 rho/L), Delta = 1. Post-processing (QR) is free.
  - COVERT lineage: the privatized object is the low-rank sufficient statistic of the shared mode,
    with zCDP composition - the coupling-score privatization idea, standard-primitive form.

Identifies the disease program by best phenotype-AUC among the k recovered directions; reports
phenotype-AUC and subspace correlation vs the non-private centralized subspace, swept over epsilon.
Runs lupus (SLE) and COVID (severe vs mild). No-null: a positive = the program survives to a
meaningful epsilon; if not, reported honestly.
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from core import config as C
from core import tensor_build as TB
from core.decompose import subspace_corr

K = 8
L_ITERS = 15
DELTA = 1e-5
EPS = [np.inf, 16.0, 8.0, 4.0, 2.0, 1.0]
HVG = 800            # modest gene set gives DP a fair shot at this n (shareable preprocessing)


def zcdp_rho(eps, delta):
    if np.isinf(eps):
        return np.inf
    t = np.sqrt(np.log(1 / delta))
    return (np.sqrt(t ** 2 + eps) - t) ** 2          # invert eps = rho + 2 sqrt(rho ln(1/delta))


def dp_power(X, site, eps, k=K, L=L_ITERS, seed=0):
    """Federated noisy power method on cov(X). Returns top-k subspace Q (P x k)."""
    rng = np.random.default_rng(seed)
    nD, P = X.shape
    rho = zcdp_rho(eps, DELTA)
    sigma = 0.0 if np.isinf(rho) else 1.0 * np.sqrt(L / (2 * rho))   # Delta=1 (unit-norm donors)
    Q, _ = np.linalg.qr(rng.standard_normal((P, k)))
    for _ in range(L):
        G = np.zeros((P, k))
        for s in np.unique(site):                    # disjoint sites -> sensitivity 1 for the sum
            Xs = X[site == s]
            G += Xs.T @ (Xs @ Q)
        if sigma > 0:
            G = G + rng.standard_normal((P, k)) * sigma
        Q, _ = np.linalg.qr(G)
    return Q


def run(prefix, label_fn, n_sites=4):
    d = TB.load_tensor(prefix=prefix, hvg=HVG)
    T = d["T"]; nD, nC, nG = T.shape; P = nC * nG
    X = T.reshape(nD, P)
    y, lab_mask = label_fn(d)
    # unit-norm per donor (bounded sensitivity)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

    # non-private centralized reference subspace
    _, _, Vt = np.linalg.svd(Xn - Xn.mean(0), full_matrices=False)
    Vk = Vt[:K].T                                    # P x k

    rng = np.random.default_rng(0); site = np.zeros(nD, dtype=int)
    for v in np.unique(y[lab_mask]):
        idx = np.where(lab_mask & (y == v))[0]; rng.shuffle(idx)
        site[idx] = np.arange(len(idx)) % n_sites
    li = np.where(lab_mask)[0]

    rows = []
    for eps in EPS:
        Q = dp_power(Xn, site, eps)
        scores = Xn @ Q
        aucs = [max(roc_auc_score(y[li], scores[li, r]), 1 - roc_auc_score(y[li], scores[li, r]))
                for r in range(K)]
        best = float(np.max(aucs))
        sub = subspace_corr(Vk, Q)
        rows.append(dict(eps=("inf" if np.isinf(eps) else eps), best_auc=best, subspace_corr=float(sub)))
        print(f"  [{prefix}] eps={str(eps):>4}: best phenotype-AUC={best:.3f}  subspace-corr={sub:.3f}")
    return prefix, rows


def main():
    jobs = [
        ("lupus", lambda d: (TB.sle_label(d["disease"]), np.ones(len(d["donors"]), bool))),
        ("covid", covid_label),
    ]
    out = {}
    for prefix, fn in jobs:
        print(f"=== {prefix} (noisy power method, K={K}, L={L_ITERS}, HVG={HVG}) ===")
        name, rows = run(prefix, fn)
        out[name] = rows

    with open(C.RESULTS / "dp_powermethod.md", "w") as fh:
        fh.write("# DP federated multicellular tensor via noisy power method - lupus & COVID\n\n")
        fh.write(f"Unit-norm donor clipping; zCDP, delta={DELTA:g}; K={K}, L={L_ITERS} iters, "
                 f"HVG={HVG}; federated over disjoint sites (parallel composition).\n\n")
        for prefix in out:
            fh.write(f"## {prefix}\n\n| epsilon | best phenotype-AUC | subspace corr vs central |\n|---|---|---|\n")
            for r in out[prefix]:
                fh.write(f"| {r['eps']} | {r['best_auc']:.3f} | {r['subspace_corr']:.3f} |\n")
            np_auc = [r['best_auc'] for r in out[prefix] if r['eps'] == 'inf'][0]
            survive = [r['eps'] for r in out[prefix]
                       if r['eps'] != 'inf' and r['best_auc'] > 0.8 and r['subspace_corr'] > 0.7]
            fh.write(f"\n- non-private (eps=inf) AUC = {np_auc:.3f}; "
                     f"**survives DP (AUC>0.8 & subcorr>0.7) down to eps = "
                     f"{min(survive) if survive else 'NONE of the tested budgets'}**\n\n")
    print("\nwrote results/dp_powermethod.md")
    print(json.dumps(out, indent=0, default=float))


def covid_label(d):
    dm = pd.read_csv(C.CACHE / "covid_donor_meta.csv").set_index("donor").reindex(d["donors"])
    worst = dm["worst"].to_numpy().astype(str)
    y = np.isin(worst, ["Severe", "Critical", "Death"]).astype(int)
    mask = np.isin(worst, ["Severe", "Critical", "Death", "Asymptomatic", "Mild", "Moderate"])
    return y, mask


if __name__ == "__main__":
    main()
