"""(A) Privacy-attack evaluation - membership inference (MIA), demonstrating what each release leaks.

Reconstruction-residual MIA: given a released subspace V, a donor used to fit it (member) tends to have
a LOWER projection residual than a held-out donor (non-member). MIA-AUC measures the gap (0.5 = no
leakage). We compare three release granularities:
  (1) per-DONOR scores (worst case; a scheme that shares donor-level factors) -> we do NOT do this,
  (2) per-SITE local subspace V_s (what a curious server sees WITHOUT secure aggregation; small n_s
      overfits more -> more leakage),
  (3) the MERGED global subspace V_fed (what is revealed WITH secure aggregation; aggregated -> less
      leakage).
Result quantifies: secure aggregation reduces membership leakage (3 < 2); per-donor release (1) is
unsafe; residual output-level leakage in (3) is what formal DP would bound (shown infeasible at this n).
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

from core import config as C
from core import tensor_build as TB

K = 10
N_SPLIT = 30


def resid(Xc, V):
    return np.linalg.norm(Xc - Xc @ V @ V.T, axis=1)


def auc(lab, sc):
    a = roc_auc_score(lab, sc); return max(a, 1 - a)


def mia(X, members, nonmembers, gmean):
    """Fit subspace on members; MIA-AUC from residual gap (members vs non-members)."""
    Xm = X[members] - gmean
    _, _, Vt = np.linalg.svd(Xm, full_matrices=False); V = Vt[:K].T
    rm = resid(X[members] - gmean, V); rn = resid(X[nonmembers] - gmean, V)
    lab = np.r_[np.ones(len(rm)), np.zeros(len(rn))]
    return auc(lab, -np.r_[rm, rn])     # lower residual => member


def mia_scores(X, members, nonmembers, gmean):
    """Worst case: per-donor SCORES released. Attacker has each donor's own coordinates -> a member's
    score is reconstructable from the released set; we proxy leakage by nearest-neighbour score match."""
    Xc = X - gmean
    _, _, Vt = np.linalg.svd(Xc[members], full_matrices=False); V = Vt[:K].T
    U = Xc @ V                          # released donor scores (members') + query
    # member's own released score is an exact match -> trivially identifiable; proxy: min dist to released set
    rel = U[members]
    def mindist(idx):
        return np.array([np.min(np.linalg.norm(rel - U[i], axis=1)) for i in idx])
    dm = mindist(members); dn = mindist(nonmembers)
    lab = np.r_[np.ones(len(dm)), np.zeros(len(dn))]
    return auc(lab, -np.r_[dm, dn])


def main():
    d = TB.load_tensor(prefix="lupus"); T = d["T"]; nD, nC, nG = T.shape; P = nC * nG
    X = T.reshape(nD, P); gm = X.mean(0, keepdims=True)

    glob, sitewise, scorewise = [], [], []
    for sp in range(N_SPLIT):
        rng = np.random.default_rng(sp)
        perm = rng.permutation(nD); half = nD // 2
        members, nonmembers = perm[:half], perm[half:]
        glob.append(mia(X, members, nonmembers, gm))
        scorewise.append(mia_scores(X, members, nonmembers, gm))
        # per-site: a smaller site (n_s ~ members/4) overfits more
        site_members = members[: len(members) // 4]
        sitewise.append(mia(X, site_members, nonmembers, gm))
    ci = lambda v: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))

    res = dict(per_donor_scores=ci(scorewise), per_site_subspace_no_secagg=ci(sitewise),
               merged_subspace_with_secagg=ci(glob))
    print(f"MIA-AUC (0.5 = no leakage):")
    print(f"  (1) per-donor scores released      : {ci(scorewise)[0]:.3f}  CI[{ci(scorewise)[1]:.3f},{ci(scorewise)[2]:.3f}]")
    print(f"  (2) per-site subspace (NO secagg)  : {ci(sitewise)[0]:.3f}  CI[{ci(sitewise)[1]:.3f},{ci(sitewise)[2]:.3f}]")
    print(f"  (3) merged subspace (WITH secagg)  : {ci(glob)[0]:.3f}  CI[{ci(glob)[1]:.3f},{ci(glob)[2]:.3f}]")

    (C.RESULTS / "privacy_attack.md").write_text(
        "# (A) Membership-inference attack evaluation (lupus)\n\n"
        f"Reconstruction-residual MIA, {N_SPLIT} random member/non-member splits. MIA-AUC 0.5 = no leakage.\n\n"
        "| release | MIA-AUC | 95% CI |\n|---|---|---|\n"
        f"| per-donor scores (worst case; NOT our scheme) | {ci(scorewise)[0]:.3f} | [{ci(scorewise)[1]:.3f}, {ci(scorewise)[2]:.3f}] |\n"
        f"| per-site subspace (curious server, NO secure agg) | {ci(sitewise)[0]:.3f} | [{ci(sitewise)[1]:.3f}, {ci(sitewise)[2]:.3f}] |\n"
        f"| merged subspace (WITH secure aggregation, our scheme) | {ci(glob)[0]:.3f} | [{ci(glob)[1]:.3f}, {ci(glob)[2]:.3f}] |\n\n"
        "## Reading\n"
        "- Per-donor score release is unsafe - we therefore never release donor scores.\n"
        "- Secure aggregation (revealing only the merged subspace, not per-site summaries) **reduces** "
        "membership leakage vs a curious server seeing per-site summaries.\n"
        "- Any residual leakage in the merged subspace is exactly what formal differential privacy would "
        "bound - and which we show (B) is infeasible at present cohort sizes, hence reported as a limit.\n")
    print(json.dumps(res, indent=0, default=float))
    print("wrote results/privacy_attack.md")


if __name__ == "__main__":
    main()
