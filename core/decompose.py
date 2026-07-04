"""Masked CP-ALS for a 3-way (donor x celltype x gene) tensor, plus factor-alignment utilities.

CP-ALS with EM imputation for missing donor x celltype slabs (not every donor has every cell type).
align_factors() does the gauge fix the federated aggregation needs: permute + sign-flip a site's
factor columns to best match a reference (Hungarian on |correlation|), then they can be averaged.
This is the single-cell instance of the FedAvg-of-factors symmetry alignment from the COVERT line.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def khatri_rao(mats):
    out = mats[0]
    for m in mats[1:]:
        out = (out[:, None, :] * m[None, :, :]).reshape(-1, out.shape[1])
    return out


def unfold(T, mode):
    return np.moveaxis(T, mode, 0).reshape(T.shape[mode], -1)


def cp_to_tensor(factors, shape):
    A, B, C = factors
    return np.einsum("ir,jr,kr->ijk", A, B, C)


def cp_als(T, mask, rank, iters=200, seed=0, tol=1e-7, lam=1e-2):
    """Return factors [A(donor), B(celltype), C(gene)]. Missing slabs (mask=0) zero-imputed; since
    the tensor is donor-centered per (celltype,gene), 0 == donor-mean. Ridge-regularized ALS."""
    rng = np.random.default_rng(seed)
    shape = T.shape
    factors = [rng.standard_normal((s, rank)) * 0.1 for s in shape]
    if mask is not None and mask.ndim < T.ndim:             # per-slab mask -> broadcast over genes
        mask = mask[..., None]
    Tf = np.where(mask > 0, T, 0.0) if mask is not None else T
    I = np.eye(rank)
    prev = np.inf
    for it in range(iters):
        for mode in range(3):
            others = [factors[m] for m in range(3) if m != mode]
            kr = khatri_rao(others[::-1])               # match unfold's column order
            G = np.ones((rank, rank))
            for m in range(3):
                if m != mode:
                    G *= factors[m].T @ factors[m]
            factors[mode] = np.linalg.solve(G + lam * I, (unfold(Tf, mode) @ kr).T).T
            if mode in (1, 2):                          # keep celltype/gene columns unit-scale
                nrm = np.linalg.norm(factors[mode], axis=0) + 1e-12
                factors[mode] /= nrm
        if it % 10 == 0:
            err = np.linalg.norm((Tf - cp_to_tensor(factors, shape)).ravel())
            if abs(prev - err) < tol * max(prev, 1e-9):
                break
            prev = err
    # normalize columns of B,C; push norm into A
    for mode in (1, 2):
        nrm = np.linalg.norm(factors[mode], axis=0) + 1e-12
        factors[mode] = factors[mode] / nrm
        factors[0] = factors[0] * nrm
    return factors


def align_factors(C_ref, C_site):
    """Permutation+sign to align C_site columns to C_ref (both gene x rank). Returns (perm, signs)."""
    r = C_ref.shape[1]
    A = C_ref / (np.linalg.norm(C_ref, axis=0) + 1e-12)
    B = C_site / (np.linalg.norm(C_site, axis=0) + 1e-12)
    corr = A.T @ B                                          # r x r
    row, col = linear_sum_assignment(-np.abs(corr))
    perm = np.zeros(r, dtype=int); perm[row] = col
    signs = np.sign(corr[row, col]); signs[signs == 0] = 1
    return perm, signs


def subspace_corr(C1, C2):
    """Mean canonical correlation between the column spaces of two gene x rank factor matrices."""
    Q1, _ = np.linalg.qr(C1)
    Q2, _ = np.linalg.qr(C2)
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.mean(np.clip(s, 0, 1)))
