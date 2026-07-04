"""Extra experiments for full-paper heft:
(2b) attribute-inference attack + leakage vs site size; (3) runtime/communication; (4) confounding robustness."""
import json, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score
from core import config as C, tensor_build as TB
from experiments.privacy_attack import mia


def auc(y, s): a = roc_auc_score(y, s); return max(a, 1 - a)


def fed_V(Xc, site, K=10):
    summ = []
    for s in np.unique(site):
        _, S, Vt = np.linalg.svd(Xc[site == s], full_matrices=False); summ.append(S[:K, None] * Vt[:K])
    _, _, Vf = np.linalg.svd(np.vstack(summ), full_matrices=False); return Vf[:K].T


def main():
    d = TB.load_tensor(prefix="lupus"); T = d["T"]; nD, nC, nG = T.shape; P = nC * nG
    X = T.reshape(nD, P); y = TB.sle_label(d["disease"]); gm = X.mean(0, keepdims=True); Xc = X - gm
    dm = pd.read_csv(C.CACHE / "donor_meta.csv").set_index("donor").reindex(d["donors"])
    site = np.zeros(nD, int); rng = np.random.default_rng(0)
    for lbl in (0, 1):
        idx = np.where(y == lbl)[0]; rng.shuffle(idx); site[idx] = np.arange(len(idx)) % 4
    V = fed_V(Xc, site); U = Xc @ V        # released subspace + donor scores (scores NOT released; used by attacker model)

    # (2b) Attribute inference: can the released program predict a sensitive attribute?
    out = {"attribute_inference": {}}
    for attr, pos in [("ancestry(Asian)", dm["ancestry"].to_numpy() == "Asian"),
                      ("sex(male)", dm["sex"].to_numpy() == "male")]:
        ya = pos.astype(int); m = np.isin(dm["ancestry"].to_numpy() if "anc" in attr else dm["sex"].to_numpy(),
                                          ["Asian", "European American"] if "anc" in attr else ["male", "female"])
        idx = np.where(m)[0]
        aucs = cross_val_score(LogisticRegression(max_iter=500), U[idx], ya[idx], cv=5, scoring="roc_auc")
        out["attribute_inference"][attr] = float(max(np.mean(aucs), 1 - np.mean(aucs)))
        print(f"attribute inference {attr}: AUC={out['attribute_inference'][attr]:.3f}")

    # leakage vs site size: per-site subspace MIA as a function of n_s (no secure aggregation)
    out["mia_vs_site_size"] = []
    for ns in (20, 40, 65, 130):
        vals = []
        for sp in range(20):
            r = np.random.default_rng(sp); perm = r.permutation(nD)
            mem = perm[:ns]; non = perm[ns:ns + 130]
            vals.append(mia(X, mem, non, gm))
        out["mia_vs_site_size"].append(dict(n_site=ns, mia=float(np.mean(vals))))
        print(f"per-site MIA at n_site={ns}: {np.mean(vals):.3f}")

    # (3) runtime + communication
    t0 = time.perf_counter(); _ = np.linalg.svd(Xc, full_matrices=False); t_central = time.perf_counter() - t0
    t0 = time.perf_counter(); _ = fed_V(Xc, site); t_fed = time.perf_counter() - t0
    out["runtime"] = dict(central_s=round(t_central, 3), federated_s=round(t_fed, 3),
                          floats_per_site_round=10 * nC * nG)
    print(f"runtime: central {t_central:.3f}s, federated {t_fed:.3f}s; comm {10*nC*nG:,} floats/site/round")

    # (4) confounding robustness: processing-cohort skew, global-mean vs local-mean centering
    coh = dm["cohort"].astype(str).to_numpy(); cmap = {c: i for i, c in enumerate(sorted(set(coh)))}
    csite = np.array([cmap[c] for c in coh])
    Vg = fed_V(X - gm, csite)                                   # global-mean centering
    # local-mean centering (the artifact)
    summ = []
    for s in np.unique(csite):
        Xs = X[csite == s]; _, S, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False); summ.append(S[:10, None] * Vt[:10])
    _, _, Vl = np.linalg.svd(np.vstack(summ), full_matrices=False); Vl = Vl[:10].T
    def best_auc(Vmat, Xcent):
        from experiments.centralized import isg_enrichment
        isg = [isg_enrichment(Vmat[:, r].reshape(nC, nG), d["genes"])[0] for r in range(10)]
        p = int(np.nanargmax(isg)); return auc(y, Xcent @ Vmat[:, p])
    out["confounding"] = dict(global_mean_auc=best_auc(Vg, X - gm),
                              local_mean_auc=best_auc(Vl, X - X.mean(0)),
                              skew="one site 0% cases, one 90%")
    print(f"confounding (cohort skew): global-mean AUC={out['confounding']['global_mean_auc']:.3f}  "
          f"local-mean AUC={out['confounding']['local_mean_auc']:.3f}")

    (C.RESULTS / "extra_experiments.md").write_text(
        "# Extra experiments\n\n## Attribute inference (released program -> sensitive attribute)\n"
        + "".join(f"- {k}: AUC {v:.3f}\n" for k, v in out["attribute_inference"].items())
        + "\n## Per-site MIA vs site size (no secure aggregation)\n"
        + "".join(f"- n_site={r['n_site']}: MIA-AUC {r['mia']:.3f}\n" for r in out["mia_vs_site_size"])
        + f"\n## Runtime & communication\n- central SVD {out['runtime']['central_s']}s; "
        f"federated {out['runtime']['federated_s']}s; {out['runtime']['floats_per_site_round']:,} floats/site/round\n"
        + f"\n## Confounding robustness (processing-cohort skew: {out['confounding']['skew']})\n"
        f"- global-mean centering AUC {out['confounding']['global_mean_auc']:.3f} "
        f"vs local-mean AUC {out['confounding']['local_mean_auc']:.3f}\n")
    print(json.dumps(out, indent=0, default=float)); print("wrote results/extra_experiments.md")


if __name__ == "__main__":
    main()
